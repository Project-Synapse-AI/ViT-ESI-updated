"""Paired SEREEGA noise sweep for frozen and newly trained 75-channel models."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from model_training.ablation.evaluate import build_model, load_context
from model_training.real_data.ictal_evaluator import sha256
from model_training.real_data.run_baselines import (
    PUBLISHED_CODE_BLOB, PUBLISHED_WEIGHTS_SHA256, sloreta_operator, verify_sloreta,
)
from load_data import utl_data
from utils.utl_eval import load_module_weights, rescale_prediction, sample_metrics

ROOT = Path(__file__).resolve().parents[2]
SNRS = (5, 10, 15, 20)
HISTORICAL = {"84d435c", "BrainForge train_5000"}
RELEASE = "03ccfd7525dcd74248af7787e78c5c21f4fbf143"


def published_deepsif(root, leadfield, out):
    weights = root / "model_weights/model_weights.pt"
    if sha256(weights) != PUBLISHED_WEIGHTS_SHA256:
        raise ValueError("Published weights hash mismatch")
    for filename in ("leadfield_75_20k.mat", "fs_cortex_20k_region_mapping.mat"):
        expected = leadfield if filename.startswith("leadfield") else ROOT / "anatomy" / filename
        if sha256(root / "anatomy" / filename) != sha256(expected):
            raise ValueError(f"Published template differs: {filename}")
    readme = subprocess.check_output(["git", "show", f"{RELEASE}:model_weights/README.md"], cwd=root, text=True)
    labels = re.search(r"75 channels \(\`model_weights\.pt\`\):\s*(.*?)(?:\n\s*\n|\Z)", readme, re.S)
    ictal_manifest = json.loads((ROOT / "model_training/real_data/p2_p3_ictal_v1.json").read_text())
    if labels is None or re.split(r",\s*", labels[1].strip()) != ictal_manifest["channel_order"]["labels_by_column"]:
        raise ValueError("Published 75-channel order differs from the audited channel order")
    code = subprocess.check_output(["git", "show", f"{RELEASE}:network.py"], cwd=root)
    blob = subprocess.check_output(["git", "hash-object", "--stdin"], input=code, cwd=root).decode().strip()
    if blob != PUBLISHED_CODE_BLOB:
        raise ValueError("Unexpected DeepSIF network blob")
    path = out / "published_network.py"
    path.write_bytes(code)
    spec = spec_from_file_location("pinned_deepsif_network", path)
    network = module_from_spec(spec)
    spec.loader.exec_module(network)
    model = network.TemporalInverseNet(
        num_sensor=75, num_source=994, rnn_layer=3, temporal_input_size=500,
        spatial_output="value_activation", spatial_activation="ELU", temporal_activation="ELU",
    )
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return model.eval().cuda()


def load_vit(depth, path, digest):
    if sha256(path) != digest:
        raise ValueError(f"Checkpoint hash mismatch: {path}")
    args = SimpleNamespace(vit_embed_dim=256, vit_depth=depth, vit_heads=8, vit_mlp_dim=512, vit_dropout=0.1)
    model = build_model("VIT", args, 75, 994, 500)
    load_module_weights(model, path)
    return model.eval().cuda()


def normalized_prediction(model, noisy):
    signal = (noisy / noisy.abs().max()).float().cuda()
    if type(model).__name__ == "TemporalInverseNet":
        return model(signal.T.contiguous()[None])["last"][0].T.cpu().numpy()
    return model(signal[None])[0].cpu().numpy()


def whole_cortex(target, prediction, coords, sample_ms):
    if prediction.shape != (994, 500) or not np.isfinite(prediction).all() or not np.any(prediction):
        raise ValueError("Expected a finite, nonzero 994 × 500 output")
    truth = int(np.argmax(np.einsum("rt,rt->r", target, target)))
    estimate = int(np.argmax(np.einsum("rt,rt->r", prediction, prediction)))
    truth_peak = int(np.argmax(np.abs(target[truth])))
    predicted_peak = int(np.argmax(np.abs(prediction[estimate])))
    return {
        "LE_mm": 1000 * float(np.linalg.norm(coords[truth] - coords[estimate])),
        "time_err_ms": sample_ms * abs(truth_peak - predicted_peak),
        "truth_region": truth, "predicted_region": estimate,
    }


def noisy_sensor_frame(clean, index, snr):
    # RandomState reproduces the original historical white draw for seed=index.
    return utl_data.add_noise_snr(snr, clean, {"white": 1.0}, white_rng=np.random.RandomState(index))


def score_sereega(ctx, models, operator, out, count):
    ds = ctx.dataset
    coords = ctx.spos.numpy()
    fs = ctx.config["rec_info"]["fs"]
    if fs != 500 or len(ctx.t_vec) != 500:
        raise ValueError("Expected 500 Hz and 500 timepoints")
    sample_ms = 1000 / fs
    if ctx.md_keys[:count] != list(ds.ids[:count]):
        raise ValueError("Metadata order differs from the original evaluator")
    for snr in SNRS:
        rows = []
        for index, key in enumerate(ctx.md_keys[:count]):
            clean = utl_data.load_eeg_data(ds.eeg_dict, ds.general_config_dict, [key], as_tensor=True).squeeze()
            target = utl_data.load_src_extended_data(
                js_src=ds.src_dict, js_md=ds.match_dict, general_config_dict=ds.general_config_dict,
                ids=[key], as_tensor=True,
            ).squeeze()
            noisy = noisy_sensor_frame(clean, index, snr)
            measured = 20 * np.log10(float(clean.norm() / (noisy - clean).norm()))
            if not np.isclose(measured, snr, atol=1e-4):
                raise ValueError(f"Sample {key}: requested {snr}, measured {measured}")
            base = {"sample_id": key, "index": index, "snr_db": snr, "realized_snr_db": measured}
            if operator is not None:
                rows.append({**base, "model": "sLORETA", "metric": "whole_cortex",
                             **whole_cortex(target.numpy(), operator @ noisy.numpy(), coords, sample_ms)})
            for label, model in models.items():
                if label in HISTORICAL:
                    md = ds.md_dict[key]
                    seeds = md["seeds"]
                    if isinstance(seeds, int):
                        seeds = [seeds]
                    patches = [md["act_src"][f"patch_{k+1}"] for k in range(len(seeds))]
                    legacy = utl_data.tensor_range_scaling(noisy, inf=clean.min(), sup=clean.max()).float()
                    scale = legacy.abs().max()
                    estimate = model((legacy / scale).cuda()[None])[0].cpu()
                    if estimate.shape != (994, 500) or not torch.isfinite(estimate).all():
                        raise ValueError(f"{label}: invalid prediction for sample {key}")
                    scaled = rescale_prediction(estimate, legacy, ctx.fwd, "cosine", scale)
                    scored = sample_metrics(target / scale, target, scaled, seeds, patches, ctx.spos,
                                            ctx.neighbors, ctx.t_vec)
                    rows.append({**base, "model": label, "metric": "historical",
                                 "LE_mm": float(scored["le"]) * 1e3, "time_err_ms": float(scored["te"]) * 1e3,
                                 "AUC": float(scored["auc"]), "nMSE": float(scored["nmse"]),
                                 "PSNR": float(scored["psnr"])})
                else:
                    prediction = normalized_prediction(model, noisy)
                    rows.append({**base, "model": label, "metric": "whole_cortex",
                                 **whole_cortex(target.numpy(), prediction, coords, sample_ms)})
            if (index + 1) % 100 == 0:
                print(f"{snr} dB: {index + 1}/{count}", flush=True)
        table = pd.DataFrame(rows)
        if not np.isfinite(table[["LE_mm", "time_err_ms"]]).all().all():
            raise ValueError(f"{snr} dB: nonfinite localization or timing score")
        table.to_csv(out / f"test2k_s1-{snr}db.csv", index=False)
        print(snr, table.groupby(["metric", "model"]).LE_mm.mean().to_dict(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--weights", action="append", nargs=4, metavar=("LABEL", "DEPTH", "CHECKPOINT", "SHA256"))
    parser.add_argument("--deepsif-root", type=Path)
    parser.add_argument("--sloreta", action="store_true")
    parser.add_argument("--count", type=int, default=2000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not 1 <= args.count <= 2000 or not torch.cuda.is_available():
        parser.error("Use 1 to 2000 samples and CUDA")
    torch.set_float32_matmul_precision("highest")
    leadfield = ROOT / "anatomy/leadfield_75_20k.mat"
    ctx = load_context(args.data_root, "test2k_s1", args.count, 5, leadfield)
    models = {label: load_vit(int(depth), Path(path), digest) for label, depth, path, digest in (args.weights or [])}
    if args.deepsif_root:
        models["Pretrained DeepSIF"] = published_deepsif(args.deepsif_root, leadfield, args.out)
    operator = None
    if args.sloreta:
        gain = np.asarray(ctx.fwd, dtype=np.float64)
        operator = sloreta_operator(gain)
        verify_sloreta(gain, operator)
    provenance = {
        "sereega_set": "test2k_s1", "n": args.count, "snr_db": SNRS, "vit_weights": args.weights,
        "deepsif_release_commit": RELEASE if args.deepsif_root else None,
        "deepsif_weights_sha256": PUBLISHED_WEIGHTS_SHA256 if args.deepsif_root else None,
        "leadfield_sha256": sha256(leadfield), "sloreta": args.sloreta,
        "parameters": {label: sum(p.numel() for p in m.parameters()) for label, m in models.items()},
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    }
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    with threadpool_limits(1), torch.inference_mode():
        score_sereega(ctx, models, operator, args.out, args.count)


if __name__ == "__main__":
    main()
