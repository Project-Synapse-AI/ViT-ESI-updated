"""Errors of ViT-ESI, DeepSIF, 1D-CNN, LSTM and sLORETA on the ccepcoreg runs of one quality level.

Per run: pre-processing (ccepcoreg/preprocessing.py) -> source activity of every method -> region with the highest mean
absolute activity in the window -> distance in mm between the centre of that region and the stimulated point.

    python -m real_data_validation.run_validation --level L2                  # final analysis: window 36-60 ms
    python -m real_data_validation.run_validation --level L1 --window 36 60
    python -m real_data_validation.run_validation --level L2 --limit 5        # smoke test

Writes `<RDV_OUT_DIR>/validation/runs_<level>.csv` (one row per run) and `summary_<level>.csv` (one row per method).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from . import paths
from .ccepcoreg.preprocessing import preprocess
from .core import shuffled_gt_null
from .evaluation import LEVELS, METHODS, Evaluator, FINAL_WINDOW_MS, ground_truth, load_epochs, load_runs, summarise


def run(level: str = "L2", window=FINAL_WINDOW_MS, methods=None, limit: int = 0, n_perm: int = 300, threads: int | None = None):
    runs = load_runs(level, limit)
    ev = Evaluator(methods, threads=threads)
    rows, t0 = [], time.time()
    for i, r in runs.iterrows():
        x, t = preprocess(load_epochs(r))
        mask = ev.mask(t, window)
        gt = ground_truth(r)
        row = dict(subj=r.subj, run=r.run, L2=bool(r.L2_good), L3=bool(r.L3_best), gt_x=gt[0], gt_y=gt[1], gt_z=gt[2])
        for name in ev.names:
            region = ev.peak_region(ev.activity(name, x), mask)
            row[f"{name}|pred"] = region
            row[f"{name}|err"] = ev.error_mm(region, gt)
            row[f"{name}|hemi"] = int((ev.geo.hemi[region] == "L") == (gt[0] < 0))
        rows.append(row)
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{len(runs)} runs ({time.time() - t0:.0f} s)", flush=True)
    res = pd.DataFrame(rows)
    err = res[[f"{n}|err" for n in ev.names]].rename(columns=lambda c: c.split("|")[0])
    summary = summarise(err, res.subj.to_numpy())
    gts = res[["gt_x", "gt_y", "gt_z"]].to_numpy(float)
    summary["hemisphere_ok"] = [res[f"{n}|hemi"].mean() for n in summary.method]
    summary["chance_mm"] = [shuffled_gt_null(ev.centroid[res[f"{n}|pred"].to_numpy(int)], gts, res.subj.to_numpy(), n_perm=n_perm)["null_mean_run"] for n in summary.method]
    return res, summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", choices=list(LEVELS), default="L2", help="quality level of the runs (L1 all, L2 good, L3 best)")
    ap.add_argument("--window", type=float, nargs=2, default=list(FINAL_WINDOW_MS), metavar=("START_MS", "END_MS"), help="scored window after the stimulus")
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=None, help="default: all methods")
    ap.add_argument("--limit", type=int, default=0, help="only the first N runs (smoke test)")
    ap.add_argument("--n-perm", type=int, default=300, help="permutations for the chance level")
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    res, summary = run(a.level, a.window, a.methods, a.limit, a.n_perm, a.threads)
    out = paths.out_dir("validation")
    res.to_csv(out / f"runs_{a.level}.csv", index=False)
    summary.to_csv(out / f"summary_{a.level}.csv", index=False)
    print(f"\n{a.level}: {len(res)} runs, {res.subj.nunique()} patients, window {a.window[0]:g}-{a.window[1]:g} ms")
    print(summary.round(2).to_string(index=False))
    print("written to", out)


if __name__ == "__main__":
    main()
