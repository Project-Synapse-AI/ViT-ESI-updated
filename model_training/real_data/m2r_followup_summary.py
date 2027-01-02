"""Tabulate the M2-R size and timing follow-up. Run from the worktree root."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ["ViTESI 6L", "ViTESI 3L", "Original DeepSIF", "sLORETA"]


def interval(per_case):
    draws = np.random.default_rng(42).choice(np.asarray(per_case), (10000, len(per_case))).mean(1)
    return f"{np.mean(per_case):+.3f} [{np.quantile(draws, .025):+.3f}, {np.quantile(draws, .975):+.3f}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("m2r", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)

    cells = {("IDs", "10"): args.m2r / "control", ("IDs", "matched"): args.out / "ids_matched",
             ("anatomical", "10"): args.out / "anatomical10", ("anatomical", "matched"): args.m2r / "growth"}
    frames = []
    for (shape, size), folder in cells.items():
        frame = pd.read_csv(folder / "per_case.csv")
        assert len(frame) == 576 and frame.eeg_sha256.nunique() == 72
        frames.append(frame.assign(shape=shape, size=size))
    size = pd.concat(frames)
    metrics = ["auprc", "map_precision", "map_recall", "map_symmetric_le_mm", "active_regions", "prevalence"]
    table = size.groupby(["n_sources", "labels", "model", "shape", "size"])[metrics].mean()
    table.to_csv(args.out / "size_summary.csv")
    print(table.xs((1, "actual")).round(3).to_string())
    print("shuffled precision/AP\n", table.xs((1, "shuffled"))[["auprc", "map_precision"]].loc[MODELS[:3]].round(3).to_string())
    single = size.query("n_sources == 1 and labels == 'actual'")
    for metric in ("map_precision", "auprc", "map_recall", "map_symmetric_le_mm"):
        case = single.groupby(["model", "sample_id", "shape", "size"])[metric].mean().unstack(["shape", "size"])
        for model in MODELS[:3]:
            c = case.loc[model]
            print(f"{metric:20} {model:17}",
                  "shape@10", interval(c["anatomical", "10"] - c["IDs", "10"]),
                  "| shape@matched", interval(c["anatomical", "matched"] - c["IDs", "matched"]),
                  "| size@IDs", interval(c["IDs", "matched"] - c["IDs", "10"]),
                  "| size@anat", interval(c["anatomical", "matched"] - c["anatomical", "10"]))

    timing = pd.read_csv(args.out / "timing/per_case.csv")
    print("\nSingles alone", timing.query("n_sources == 1 and protocol == 'event_0.5'").groupby(["arm", "model"])[
        ["own_recall", "map_precision", "auprc", "map_symmetric_le_mm"]].mean().round(3).to_string())
    pairs = timing.query("n_sources == 2")
    peak = pairs[pairs.protocol.isin(["eeg_peak", "eeg_peaks"])].groupby(["protocol", "arm", "model"])[
        ["map_recall", "recall_strong", "recall_weak", "map_precision", "map_symmetric_le_mm", "n_maps", "active_regions"]].mean()
    peak.to_csv(args.out / "timing_eeg_summary.csv")
    print(peak.round(3).to_string())
    events = pairs[pairs.protocol.str.startswith("event")]
    event = events.groupby(["protocol", "arm", "model"])[
        ["own_recall", "map_precision", "auprc", "map_symmetric_le_mm", "n_active"]].mean()
    by = events.groupby(["protocol", "arm", "model", "event"]).own_recall.mean().unstack()
    event = event.join(by)
    event.to_csv(args.out / "timing_event_summary.csv")
    print(event.round(3).to_string())

    print("\nViTESI 6L minus Original DeepSIF, descriptive paired intervals over cases")

    def versus(frame, metric, label):
        c = frame.groupby(["model", "sample_id"])[metric].mean()
        print(f"{label:38} {metric:20} n={frame.sample_id.nunique()}", interval(c["ViTESI 6L"] - c["Original DeepSIF"]))

    for n in ("10", "matched"):
        for metric in ("auprc", "map_precision", "map_recall", "map_symmetric_le_mm"):
            versus(single.query("shape == 'anatomical' and size == @n"), metric, f"single, anatomical {n}")
    for arm in ("original", "native_0", "balanced_0"):
        for metric in ("own_recall", "auprc", "map_precision", "map_symmetric_le_mm"):
            versus(events.query("arm == @arm and protocol == 'event_0.5'"), metric, f"pair, {arm}")

    print("\nPredicted regions against true regions over 12 connected single patches")
    grown = single.query("shape == 'anatomical'").assign(true=lambda d: (d.prevalence * 994).round())
    for n, part in grown.groupby("size"):
        c = part.groupby(["model", "sample_id"])[["true", "active_regions"]].mean()
        for model in MODELS[:3]:
            m = c.loc[model]
            print(n, model, "true", round(m.true.mean(), 1), "predicted", round(m.active_regions.mean(), 1),
                  "Spearman", round(m.true.corr(m.active_regions, method="spearman"), 2) if n == "matched" else "")


if __name__ == "__main__":
    main()
