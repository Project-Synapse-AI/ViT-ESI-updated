"""Audit paired A3 patch scores and bootstrap peak-range contrasts by sample."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


METRICS = ["LE_mm", "AUC", "nMSE", "time_err_ms"]
DATASETS = ("test2k_s1", "widepeak2k_s2")
PATCH_KEYS = ["index", "patch", "seed_region", "peak_time_ms", "erp_center_ms", "n_patch", "overlap"]


def load_scores(root, dataset, model):
    folder = root / dataset / model
    summary = json.loads((folder / "summary.json").read_text())
    patches = pd.read_csv(folder / "per_patch.csv")
    samples = pd.read_csv(folder / "per_sample.csv")
    if (summary["n_samples"] != 2000 or summary["n_patches"] != len(patches)
            or summary["model"] != model or summary["device"] != "cuda"
            or summary["args"]["simu_name"] != dataset or summary["args"]["loss"] != "cosine"
            or summary["eeg_snr"] != 5 or summary["seed"] != 0 or summary["git_dirty"]
            or (model == "LSTM" and summary["args"]["lstm_hidden_size"] != 295)
            or list(samples["index"]) != list(range(2000))
            or patches.duplicated(["index", "patch"]).any()
            or not np.isfinite(patches[METRICS + ["peak_time_ms", "erp_center_ms"]]).all().all()
            or not np.isfinite(samples[METRICS + ["PSNR"]]).all().all()):
        raise ValueError(f"Invalid or incomplete {dataset}/{model} output")
    np.testing.assert_allclose(patches.groupby("index").LE_mm.mean(), samples.LE_mm, atol=1e-6, rtol=0)
    np.testing.assert_allclose(samples[METRICS + ["PSNR"]].mean(),
                               [summary["sample_means"][m] for m in METRICS + ["PSNR"]],
                               atol=1e-12, rtol=1e-10)
    return summary, patches, samples


def bootstrap_ranges(vit, lstm, inside, draws):
    """Draw sample IDs jointly for both models and both peak groups."""
    count = np.zeros((2000, 2))
    totals = np.zeros((2000, 2, 2, len(METRICS)))
    indices = vit["index"].to_numpy()
    group = (~inside).astype(int)
    np.add.at(count, (indices, group), 1)
    for model_index, patches in enumerate((vit, lstm)):
        np.add.at(totals[:, :, model_index, :], (indices, group), patches[METRICS].to_numpy())

    rng = np.random.default_rng(0)
    replicates = []
    for start in range(0, draws, 100):
        picks = rng.integers(0, 2000, size=(min(100, draws - start), 2000))
        n = count[picks].sum(axis=1)
        replicates.append(totals[picks].sum(axis=1) / np.where(n > 0, n, np.nan)[:, :, None, None])
    n = count.sum(axis=0)
    means = totals.sum(axis=0) / np.where(n > 0, n, np.nan)[:, None, None]
    return n.astype(int), means, np.concatenate(replicates)


def contrasts(values):
    return {
        "VIT outside minus inside": values[..., 1, 0, :] - values[..., 0, 0, :],
        "LSTM outside minus inside": values[..., 1, 1, :] - values[..., 0, 1, :],
        "LSTM minus VIT inside": values[..., 0, 1, :] - values[..., 0, 0, :],
        "LSTM minus VIT outside": values[..., 1, 1, :] - values[..., 1, 0, :],
        "LSTM minus VIT difference in peak-range penalty":
            (values[..., 1, 1, :] - values[..., 0, 1, :]) -
            (values[..., 1, 0, :] - values[..., 0, 0, :]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vit", type=Path, required=True)
    parser.add_argument("--lstm", type=Path, required=True)
    parser.add_argument("--vit-sha", required=True)
    parser.add_argument("--lstm-sha", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records, provenance = [], {}
    for dataset in DATASETS:
        vs, vit, vit_samples = load_scores(args.vit, dataset, "VIT")
        ls, lstm, lstm_samples = load_scores(args.lstm, dataset, "LSTM")
        for field in ("dataset", "torch", "git_commit", "train_peak_range_ms"):
            if vs[field] != ls[field]:
                raise ValueError(f"Unpaired A3 metadata: {dataset}/{field}")
        if (vs["ckpt_sha256"], ls["ckpt_sha256"]) != (args.vit_sha, args.lstm_sha):
            raise ValueError(f"Unverified A3 checkpoints: {dataset}")
        pd.testing.assert_frame_equal(vit[PATCH_KEYS], lstm[PATCH_KEYS])
        sample_keys = ["index", "id", "n_patch", "overlap"]
        pd.testing.assert_frame_equal(vit_samples[sample_keys], lstm_samples[sample_keys])
        low, high = vs["train_peak_range_ms"]
        inside = vit.peak_time_ms.between(low, high).to_numpy()
        counts, means, boot = bootstrap_ranges(vit, lstm, inside, draws=5000)
        provenance[dataset] = {
            "analysis_source": vs["git_commit"], "torch": vs["torch"],
            "train_peak_range_ms": [low, high], "patch_counts": counts.tolist(),
            "sample_means": {"VIT": vs["sample_means"], "LSTM": ls["sample_means"]},
            "ckpt_sha256": {"VIT": vs["ckpt_sha256"], "LSTM": ls["ckpt_sha256"]},
        }
        boot_deltas = contrasts(boot)
        for name, observed in contrasts(means).items():
            for index, metric in enumerate(METRICS):
                value = observed[index]
                valid = boot_deltas[name][:, index]
                valid = valid[np.isfinite(valid)]
                interval = np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else [None, None]
                records.append(dict(dataset=dataset, contrast=name, metric=metric,
                                    estimate=float(value) if np.isfinite(value) else None,
                                    ci_low=interval[0], ci_high=interval[1], used_draws=len(valid)))
    pd.DataFrame(records).to_csv(args.out / "peak_range_contrasts.csv", index=False)
    report = {"method": "5,000 paired sample-cluster bootstrap draws, RNG seed 0",
              "datasets": provenance, "contrasts": records}
    (args.out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
