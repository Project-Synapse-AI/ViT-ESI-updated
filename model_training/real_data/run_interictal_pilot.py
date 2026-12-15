"""Run the common interictal scorers on the archived Kaggle development pilot."""
import argparse
from hashlib import sha256 as hash_bytes
from itertools import combinations
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.io import loadmat
from threadpoolctl import threadpool_limits
import torch

from model_training.ablation.evaluate import build_model, load_leadfield_mat, load_module_weights
from model_training.real_data.ictal_evaluator import MANIFEST, sha256
from model_training.real_data.interictal_scoring import (
    DEEPSIF_RELEASE, cortical_adjacency, load_deepsif_scorer, score_prediction,
)
from model_training.real_data.run_baselines import (
    PUBLISHED_WEIGHTS_SHA256, load_published_deepsif, sloreta_operator, verify_sloreta,
)
from model_training.real_data.train_nmm import ForegroundSpikes, SNR_LEVELS

VITESI_HASHES = {
    3: "aa050e470b7acf98dbcd4ed0ff77ce1c134408c29f2190f26927a4a638048ede",
    6: "532cbeee32130b0c6145c42f676177f06aca509e4ecf5eef3ae09ac764997ca6",
}


def load_vitesi(depth, path):
    if sha256(path) != VITESI_HASHES[depth]:
        raise ValueError(f"ViTESI {depth}L checkpoint does not match the A4 export")
    profile = SimpleNamespace(vit_embed_dim=256, vit_depth=depth, vit_heads=8,
                              vit_mlp_dim=512, vit_dropout=0.1)
    model = build_model("VIT", profile, 75, 994, 500)
    load_module_weights(model, path)
    return model.eval().cuda()


def load_pilot(paths, metadata):
    rows = []
    for row, relative, local in json.loads(paths.read_text(encoding="utf-8")):
        center = int(metadata["selected_region"][row, 0, 0])
        clip = int(metadata["random_samples"][row, 0])
        if relative != f"nmm_spikes/a{center}/nmm_{clip}.mat":
            raise ValueError(f"Metadata mismatch for pilot row {row}")
        rows.append({"row": row, "center": center, "clip": relative, "path": local,
                     "sha256": sha256(Path(local))})
    if len(rows) != 12 or len({r["clip"] for r in rows}) != 12:
        raise ValueError("Expected the archived 12-case pilot with distinct clips")
    return rows


def development_cases(dataset, rows, distances, include_dual):
    singles = []
    for i, row in enumerate(rows):
        eeg, _, patch = dataset.load_source(i)
        singles.append(((row["row"],), eeg, [patch]))
    if not include_dual:
        return singles

    # Exercise the complete two-source path with real archived waveform pairs.
    # Farthest disjoint pairs keep the example patches distinct on this atlas.
    candidates = []
    for i, j in combinations(range(len(singles)), 2):
        a, b = singles[i][2][0], singles[j][2][0]
        separation = float(distances[np.ix_(a, b)].min())
        if separation > 0:
            candidates.append((separation, i, j))
    used = set()
    pairs = []
    for _, i, j in sorted(candidates, reverse=True):
        if i in used or j in used:
            continue
        ids_a, eeg_a, patch_a = singles[i]
        ids_b, eeg_b, patch_b = singles[j]
        pairs.append((ids_a + ids_b, eeg_a + eeg_b, patch_a + patch_b))
        used.update((i, j))
    if not pairs:
        raise ValueError("The archive has no spatially distinct pilot source pairs")
    return singles + pairs


def paired_eeg(clean, noise, snr):
    noisy = clean + noise * np.float32(np.linalg.norm(clean) / (np.linalg.norm(noise) * 10 ** (snr / 20)))
    measured = 20 * np.log10(float(np.linalg.norm(clean) / np.linalg.norm(noisy - clean)))
    if not np.isclose(measured, snr, atol=1e-4):
        raise ValueError(f"Requested {snr} dB, measured {measured} dB")
    return (noisy / np.abs(noisy).max()).astype(np.float32), float(measured)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("deepsif-root", "anatomy", "neighbors", "pilot", "metadata", "vit3", "vit6", "out"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    parser.add_argument("--development-min-iou", required=True, type=float)
    parser.add_argument("--include-dual", action="store_true", help="Add disjoint development pairs from archived waveforms")
    args = parser.parse_args()
    if not 0 < args.development_min_iou <= 1 or not torch.cuda.is_available():
        parser.error("Supply a development IoU cutoff in (0, 1] and use CUDA")

    gain_path = args.anatomy / "leadfield_75_20k.mat"
    atlas_path = args.anatomy / "fs_cortex_20k_region_mapping.mat"
    dist_path = args.deepsif_root / "anatomy/dis_matrix_fs_20k.mat"
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for path in (gain_path, atlas_path):
        expected = next(entry["sha256"] for entry in manifest["template_inputs"]["files"]
                        if entry["path"] == f"anatomy/{path.name}")
        if sha256(path) != expected:
            raise ValueError(f"Unexpected anatomy asset {path}")
    dist = loadmat(dist_path)["raw_dis_matrix"]
    if (dist.shape != (994, 994) or not np.isfinite(dist).all() or dist.min() < 0
            or not np.allclose(dist, dist.T) or not np.allclose(np.diag(dist), 0)):
        raise ValueError("Expected the symmetric 994-region distance matrix in mm")
    neighbors = loadmat(args.neighbors)["nbs"] - 1
    atlas_neighbors = loadmat(atlas_path)["nbs"][0]
    for region, row in enumerate(neighbors):
        np.testing.assert_array_equal(row[row >= 0], atlas_neighbors[region].ravel() - 1)
    graph = cortical_adjacency(neighbors)
    upstream, scorer_hash = load_deepsif_scorer(args.deepsif_root)
    gain = load_leadfield_mat(gain_path).astype(np.float64)
    coords = loadmat(args.anatomy / "sources_fsav_994.mat")["positions"]
    metadata = loadmat(args.metadata)
    rows = load_pilot(args.pilot, metadata)
    dataset = ForegroundSpikes(rows, metadata, gain, coords)
    torch.set_float32_matmul_precision("highest")
    vit3, vit6 = load_vitesi(3, args.vit3), load_vitesi(6, args.vit6)
    deepsif = load_published_deepsif(args.deepsif_root, manifest, sha256(atlas_path))
    operator = sloreta_operator(gain)
    verification = verify_sloreta(gain, operator)

    records = []
    with torch.inference_mode(), threadpool_limits(1):
        for metadata_rows, clean, patches in development_cases(dataset, rows, dist, args.include_dual):
            clean = clean.astype(np.float32)
            seed = metadata_rows[0] if len(metadata_rows) == 1 else np.random.SeedSequence(metadata_rows).generate_state(1)[0]
            noise = np.random.RandomState(seed).standard_normal(clean.shape).astype(np.float32)
            for snr in SNR_LEVELS:
                eeg, measured = paired_eeg(clean, noise, snr)
                eeg_hash = hash_bytes(eeg.tobytes()).hexdigest()
                signal = torch.from_numpy(eeg[None]).cuda()
                estimates = {
                    "ViTESI 6L": vit6(signal)[0].cpu().numpy(),
                    "ViTESI 3L": vit3(signal)[0].cpu().numpy(),
                    "DeepSIF 2022": deepsif(signal.transpose(1, 2).contiguous())["last"][0].T.cpu().numpy(),
                    "sLORETA": (operator @ eeg).astype(np.float32),
                }
                for model, estimate in estimates.items():
                    if estimate.shape != (994, 500):
                        raise ValueError(f"{model} returned {estimate.shape}")
                    records.append({"metadata_rows": "|".join(map(str, metadata_rows)),
                                    "snr_db": snr, "realized_snr_db": measured,
                                    "model": model, "eeg_sha256": eeg_hash,
                                    **score_prediction(estimate, patches, dist, graph,
                                                       args.development_min_iou, upstream)})
    frame = pd.DataFrame(records)
    summary = frame.groupby(["n_true_sources", "model", "snr_db"], sort=False).agg(
        n_trials=("all_sources_recovered", "size"),
        all_sources_recovered_rate=("all_sources_recovered", "mean"),
        bidirectional_le_mm=("bidirectional_le_mm", "mean"),
        n_bidirectional_distance=("bidirectional_le_mm", "count"),
        magnitude_empty_rate=("magnitude_empty", "mean"),
        deepsif_2022_le_mm=("deepsif_2022_le_mm", "mean"),
        deepsif_2022_precision=("deepsif_2022_precision", "mean"),
        deepsif_2022_recall=("deepsif_2022_recall", "mean"),
        deepsif_2022_empty_rate=("deepsif_2022_empty", "mean"),
    ).reset_index()
    args.out.mkdir(parents=True, exist_ok=False)
    frame.to_csv(args.out / "per_case.csv", index=False)
    summary.to_csv(args.out / "summary.csv", index=False)
    study = {
        "purpose": "Kaggle foreground development smoke with one or two archived waveforms",
        "dual_development_pairs": args.include_dual,
        "repo_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "scorer_sha256": sha256(Path(__file__).with_name("interictal_scoring.py")),
        "runner_sha256": sha256(Path(__file__)),
        "deepsif_release": DEEPSIF_RELEASE,
        "deepsif_scorer_sha256": scorer_hash,
        "checkpoint_sha256": {"ViTESI 6L": VITESI_HASHES[6], "ViTESI 3L": VITESI_HASHES[3],
                              "DeepSIF 2022": PUBLISHED_WEIGHTS_SHA256},
        "inputs_sha256": {p.name: sha256(p) for p in (args.metadata, args.pilot, atlas_path,
                                                     gain_path, dist_path, args.neighbors)},
        "sloreta_verification": verification,
        "development_min_iou": args.development_min_iou,
        "input_scaling": "per-window max-absolute EEG amplitude applied to all models",
        "empty_score_policy": "Distance and precision undefined, recall and recovered sources zero",
        "cases": rows,
    }
    (args.out / "manifest.json").write_text(json.dumps(study, indent=2) + "\n", encoding="utf-8")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
