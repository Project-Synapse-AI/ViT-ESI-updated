"""Summarise nmm_benchmark_score output with the focus as the independent unit. Written before the full run finished.

    python -m model_training.real_data.nmm_benchmark_summary SCORES_DIR
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from model_training.real_data.nmm_benchmark import HERE

METRICS = ["auprc", "map_precision", "map_recall", "map_f1", "map_symmetric_le_mm"]
PROTOCOLS = ("eeg_peak", "eeg_peaks", "event_0.5")
SHOWN = [*METRICS, "active_regions", "target_regions", "map_empty"]
REFERENCE = "Original DeepSIF"
DRAWS, SEED = 10000, 20261226


def cell_values(frame, foci_of):
    """SNRs averaged within each case, then singles averaged within each focus. Pairs stay as pairs."""
    case = frame.groupby(["sample_id", "model"])[SHOWN].mean().reset_index()
    case["unit"] = [tuple(foci_of[s]) for s in case.sample_id]
    return case.groupby(["unit", "model"])[SHOWN].mean()


def interval(values, units, weights):
    """Resample foci. A single has its focus's count; a pair has the product of its two counts."""
    w = np.prod([weights[:, [u[k] for u in units]] for k in range(len(units[0]))], axis=0)
    ok = np.isfinite(values)
    draws = (w[:, ok] @ values[ok]) / w[:, ok].sum(1)
    return np.nanpercentile(draws, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scores", type=Path)
    args = parser.parse_args()
    cases = {c["sample_id"]: c["foci"] for c in json.loads((HERE / "manifest.json").read_bytes())["cases"]}
    foci = sorted({f for c in cases.values() for f in c})
    index = {f: i for i, f in enumerate(foci)}
    foci_of = {s: [index[f] for f in c] for s, c in cases.items()}
    weights = np.random.default_rng(SEED).multinomial(len(foci), np.full(len(foci), 1 / len(foci)), DRAWS)
    frame = pd.read_csv(args.scores / "per_case.csv")
    # The scorer leaves F1 out of eeg_peaks. Its one row per case holds the counts, so F1 is exact here.
    # Average precision needs a single map, so it stays undefined for eeg_peaks.
    union = frame.protocol == "eeg_peaks"
    hits = frame.map_recall * frame.target_regions
    frame.loc[union, "map_f1"] = (2 * hits / (frame.active_regions + frame.target_regions))[union]
    means, contrasts = [], []
    for key, cell in frame.groupby(["condition", "protocol", "background", "labels"]):
        if key[1] not in PROTOCOLS:
            continue
        tag = dict(zip(("condition", "protocol", "background", "labels"), key))
        value = cell_values(cell, foci_of)
        for model, g in value.groupby("model"):
            means.append(tag | dict(model=model, n_units=len(g)) | g[SHOWN].mean().to_dict())
        if key[3] == "shuffled":
            continue
        for model in ("ViTESI 6L", "ViTESI 3L"):
            for metric in METRICS:
                wide = value[metric].unstack("model")
                if wide.isna().all(axis=None):
                    continue
                d = wide[model] - wide[REFERENCE]
                low, high = interval(d.to_numpy(), list(d.index), weights)
                contrasts.append(tag | dict(model=model, metric=metric, n_units=len(d), mean=d.mean(), low=low, high=high,
                                            sd=d.std(ddof=1)))
    # Paired effect of adding background, same spikes and sensor noise.
    effect = []
    actual = frame[(frame.labels == "actual") & (frame.protocol == "eeg_peak")]
    for condition, cell in actual.groupby("condition"):
        value = {b: cell_values(g, foci_of) for b, g in cell.groupby("background")}
        for background in ("bg15", "bg5"):
            for metric in METRICS:
                d = (value[background][metric] - value["none"][metric]).unstack("model")
                for model in d:
                    low, high = interval(d[model].to_numpy(), list(d.index), weights)
                    effect.append(dict(condition=condition, background=background, model=model, metric=metric,
                                       mean=d[model].mean(), low=low, high=high))
                for model in ("ViTESI 6L", "ViTESI 3L"):
                    x = d[model] - d[REFERENCE]
                    low, high = interval(x.to_numpy(), list(x.index), weights)
                    effect.append(dict(condition=condition, background=background, model=f"{model} minus DeepSIF",
                                       metric=metric, mean=x.mean(), low=low, high=high))
    for name, rows in (("means", means), ("contrasts", contrasts), ("background_effect", effect)):
        pd.DataFrame(rows).round(5).to_csv(args.scores / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
