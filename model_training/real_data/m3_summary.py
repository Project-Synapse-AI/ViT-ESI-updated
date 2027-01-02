"""Summarise M3 scores over foci and apply the margins fixed on 23 December 2026. See nmm_benchmark/M3_DRAFT.md.

    python -m model_training.real_data.m3_summary SCORES_DIR CASES_DIR
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

REFERENCE = "Original DeepSIF"
MARGINS = {"auprc": ("above", -0.075), "map_symmetric_le_mm": ("below", 1.5)}
MAIN = dict(condition="single_grown", background="bg15", labels="actual", protocol="eeg_peak")
METRICS = ["auprc", "map_precision", "map_recall", "map_f1", "map_symmetric_le_mm", "active_regions"]
SHOWN = [*METRICS, "target_regions", "map_empty", "n_maps"]
CELL = ["condition", "background", "labels", "protocol"]
PROTOCOLS = ("eeg_peak", "eeg_peaks", "event_0.5")


def complete(frame):
    """Add F1 to the EEG-only union rows and give an empty map the largest distance any model scored in its cell."""
    frame = frame[frame.protocol.isin(PROTOCOLS)].copy()
    union = frame.protocol == "eeg_peaks"
    f1 = 2 * frame.map_recall * frame.target_regions / (frame.active_regions + frame.target_regions)
    frame.loc[union, "map_f1"] = f1[union]
    worst = frame.groupby(CELL).map_symmetric_le_mm.transform("max")
    frame["map_symmetric_le_mm"] = frame.map_symmetric_le_mm.where(frame.map_symmetric_le_mm.notna(), worst)
    return frame


def per_unit(cell, foci_of):
    """SNRs, then windows, then one value per focus (or per pair, and no two M3 pairs share a focus)."""
    case = cell.groupby(["sample_id", "model"])[SHOWN].mean().reset_index()
    case["unit"] = case.sample_id.map(foci_of)
    return case.groupby(["unit", "model"])[SHOWN].mean()


def interval(d):
    d = d.dropna()
    half = t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
    return dict(n=len(d), mean=d.mean(), low=d.mean() - half, high=d.mean() + half, sd=d.std(ddof=1))


def verdict(contrasts):
    """Both margins must hold. 3L counts as a claim only if 6L passes."""
    main = contrasts[(contrasts[list(MAIN)] == pd.Series(MAIN)).all(axis=1)].set_index(["model", "metric"])
    out, allowed = {}, True
    for model in ("ViTESI 6L", "ViTESI 3L"):
        checks = {}
        for metric, (side, margin) in MARGINS.items():
            row = main.loc[(model, metric)]
            checks[metric] = dict(mean=row["mean"], low=row.low, high=row.high, margin=margin,
                                  passes=bool(row.low > margin if side == "above" else row.high < margin))
        both = all(c["passes"] for c in checks.values())
        shown = {m: dict(main.loc[(model, m), ["mean", "low", "high"]]) for m in ("map_precision", "map_recall", "map_f1", "active_regions")}
        out[model] = dict(checks=checks, both_pass=both, claim=both and allowed, report_beside=shown, foci=int(main.loc[(model, "auprc")].n))
        allowed = allowed and both
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scores", type=Path)
    parser.add_argument("cases", type=Path)
    args = parser.parse_args()
    cases = json.loads((args.cases / "manifest.json").read_bytes())["cases"]
    pairs = [f for c in cases if len(c["foci"]) == 2 for f in c["foci"]]
    if len(pairs) != len(set(pairs)):
        raise SystemExit("Pairs share foci, so these intervals would be too narrow")
    foci_of = {c["sample_id"]: "-".join(map(str, c["foci"])) for c in cases}
    frame = complete(pd.read_csv(args.scores / "per_case.csv"))
    means, contrasts = [], []
    for key, cell in frame.groupby(CELL):
        tag, value = dict(zip(CELL, key)), per_unit(cell, foci_of)
        for model, g in value.groupby("model"):
            means.append(tag | dict(model=model, n_units=len(g)) | g[SHOWN].mean().to_dict())
        for model in ("ViTESI 6L", "ViTESI 3L"):
            for metric in METRICS:
                wide = value[metric].unstack("model")
                if not wide.isna().all(axis=None):
                    contrasts.append(tag | dict(model=model, metric=metric) | interval(wide[model] - wide[REFERENCE]))
    contrasts = pd.DataFrame(contrasts)
    result = verdict(contrasts)
    pd.DataFrame(means).round(5).to_csv(args.scores / "means.csv", index=False)
    contrasts.round(5).to_csv(args.scores / "contrasts.csv", index=False)
    (args.scores / "verdict.json").write_text(json.dumps(result, indent=1, default=float) + "\n", encoding="utf-8")
    for model, r in result.items():
        print(model, "minus DeepSIF,", r["foci"], "foci:", "both margins pass" if r["both_pass"] else "margins not both met",
              "" if r["claim"] or not r["both_pass"] else "(no claim, because 6L did not pass)")
        for metric, c in r["checks"].items():
            print(f"  {metric}: {c['mean']:+.3f} [{c['low']:+.3f}, {c['high']:+.3f}], margin {c['margin']:+}: {'pass' if c['passes'] else 'not met'}")
        for metric, c in r["report_beside"].items():
            print(f"  {metric}: {c['mean']:+.3f} [{c['low']:+.3f}, {c['high']:+.3f}]")


if __name__ == "__main__":
    main()
