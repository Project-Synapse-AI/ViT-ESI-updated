"""Exploratory clean foreground NMM projections from the Kaggle spike library."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from threadpoolctl import threadpool_limits
import torch

from model_training.ablation.overnight_snr import (
    ROOT, SNRS, load_context, load_vit, noisy_sensor_frame, normalized_prediction,
    published_deepsif, sha256, sloreta_operator, verify_sloreta, whole_cortex,
)


def foreground(bank, metadata, row, coords):
    padded = metadata["selected_region"][row, 0]
    regions = padded[padded != 15213].astype(int)
    if regions.size == 0 or np.any(regions < 0) or np.any(regions >= 994):
        raise ValueError(f"Invalid zero-based region IDs in row {row}")
    center = regions[0]
    waveform = bank[:, center]
    if not np.isfinite(waveform).all() or waveform.max() <= 0:
        raise ValueError(f"Invalid spike waveform in row {row}")
    scale = metadata["scale_ratio"][row, 0, 0]
    distance = np.linalg.norm(coords[regions] - coords[center], axis=1)
    decay = np.ones_like(distance) if distance.max() == 0 else np.exp(-np.log(2) * (distance / distance.max()) ** 2)
    target = np.zeros((994, 500), dtype=np.float32)
    target[regions] = decay[:, None] * (waveform / waveform.max() * scale)[None, :]
    return target, int(center)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--deepsif-root", type=Path, required=True)
    p.add_argument("--clip-manifest", type=Path, required=True)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--vite", nargs=2, metavar=("CHECKPOINT", "SHA256"), required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    leadfield = ROOT / "anatomy/leadfield_75_20k.mat"
    ctx = load_context(args.data_root, "test2k_s1", 1, 5, leadfield)
    coords = ctx.spos.numpy()
    gain = ctx.fwd.astype(np.float64)
    torch.set_float32_matmul_precision("highest")
    models = {
        "A4 ViTESI depth 3": load_vit(3, Path(args.vite[0]), args.vite[1]),
        "Pretrained DeepSIF": published_deepsif(args.deepsif_root, leadfield, args.out),
    }
    operator = sloreta_operator(gain)
    verify_sloreta(gain, operator)
    metadata = loadmat(args.metadata)
    cases = json.loads(args.clip_manifest.read_text())
    provenance, rows = [], []
    with threadpool_limits(1), torch.inference_mode():
        for row, relative, path in cases:
            bank = loadmat(path)["data"]
            if bank.shape != (500, 994) or not np.isfinite(bank).all():
                raise ValueError(f"Invalid NMM clip {relative}")
            target, center = foreground(bank, metadata, row, coords)
            clip = metadata["random_samples"][row, 0]
            expected = f"nmm_spikes/a{center}/nmm_{clip}.mat"
            if relative != expected:
                raise ValueError(f"Metadata row {row} requires {expected}, got {relative}")
            clean = torch.from_numpy((gain @ target).astype(np.float32))
            if clean.shape != (75, 500) or not torch.isfinite(clean).all() or clean.norm() == 0:
                raise ValueError(f"Invalid scalp projection in row {row}")
            provenance.append({"row": row, "file": relative, "sha256": sha256(path),
                               "center_region": center, "nmm_idx": int(metadata["nmm_idx"][row, 0])})
            if len(provenance) == 1:
                np.savez_compressed(args.out / "first_labelled_projection.npz",
                                    eeg=clean.numpy(), cortical_activity=target, center_region=center, metadata_row=row)
            for snr in SNRS:
                noisy = noisy_sensor_frame(clean, row, snr)
                realized = 20 * np.log10(float(clean.norm() / (noisy - clean).norm()))
                if not np.isclose(realized, snr, atol=1e-4):
                    raise ValueError(f"NMM row {row}: measured SNR {realized}")
                predictions = {model: normalized_prediction(net, noisy) for model, net in models.items()}
                predictions["sLORETA"] = operator @ noisy.numpy()
                for model, estimate in predictions.items():
                    rows.append({"metric": "whole_cortex", "model": model, "sample_id": row,
                                 "snr_db": snr, "realized_snr_db": realized,
                                 **whole_cortex(target, estimate, coords, 2.)})
    scores = pd.DataFrame(rows)
    scores.to_csv(args.out / "nmm_pilot.csv", index=False)
    (args.out / "nmm_provenance.json").write_text(json.dumps({
        "metadata_sha256": sha256(args.metadata), "leadfield_sha256": sha256(leadfield),
        "cases": provenance, "vite_sha256": args.vite[1],
        "nominal_sample_rate_hz": 500,
        "timebase_evidence": "Inherited generator: 0.5 ms TVB step and 4× downsampling. Public MAT has data only.",
        "simulation": "Single labelled patch, first metadata scale, inherited Gaussian distance decay, white sensor noise",
        "independence_from_published_deepsif_training": "unverified",
    }, indent=2), encoding="utf-8")
    print(scores.groupby(["model", "snr_db"]).LE_mm.mean().unstack().round(2).to_string())


if __name__ == "__main__":
    main()
