"""Localisation error for several score windows (which part of the response is scored).

    python -m real_data_validation.window_analysis --level L2
    python -m real_data_validation.window_analysis --level L2 --scan 24 --step 12     # sliding windows of 24 ms

The source activity of every method is computed once per run; every window is then scored on it.
Writes `<RDV_OUT_DIR>/windows/windows_<level>.csv` (one row per method and window).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import paths
from .ccepcoreg.preprocessing import preprocess
from .core import shuffled_gt_null
from .evaluation import LEVELS, METHODS, Evaluator, ground_truth, load_epochs, load_runs

WINDOWS_MS = [(0, 36), (36, 60), (36, 70), (60, 84), (84, 100), (100, 124)]


def run(level: str, windows, methods=None, limit: int = 0, n_perm: int = 300, threads: int | None = None) -> pd.DataFrame:
    runs = load_runs(level, limit)
    ev = Evaluator(methods, threads=threads)
    pred = {(n, w): [] for n in ev.names for w in windows}
    gts = np.array([ground_truth(r) for _, r in runs.iterrows()])
    for i, r in runs.iterrows():
        x, t = preprocess(load_epochs(r))
        for n in ev.names:
            J = ev.activity(n, x)
            for w in windows:
                pred[(n, w)].append(ev.peak_region(J, ev.mask(t, w)))
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{len(runs)} runs", flush=True)
    subj = runs.subj.to_numpy()
    rows = []
    for n in ev.names:
        for w in windows:
            p = np.array(pred[(n, w)])
            e = np.linalg.norm(ev.centroid[p] - gts, axis=1)
            rows.append(dict(method=n, start_ms=w[0], end_ms=w[1], mean_run_mm=e.mean(), median_mm=np.median(e), within20=(e <= 20).mean(),
                             mean_patient_mm=pd.Series(e).groupby(subj).mean().mean(),
                             chance_mm=shuffled_gt_null(ev.centroid[p], gts, subj, n_perm=n_perm)["null_mean_run"]))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", choices=list(LEVELS), default="L2")
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=None)
    ap.add_argument("--scan", type=float, default=0, help="also score sliding windows of this length (ms) from 0 to 150 ms")
    ap.add_argument("--step", type=float, default=12, help="step of the sliding windows (ms)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-perm", type=int, default=300)
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    windows = list(WINDOWS_MS)
    if a.scan:
        windows += [(s, s + a.scan) for s in np.arange(0, 150 - a.scan + 1e-9, a.step)]
    df = run(a.level, windows, a.methods, a.limit, a.n_perm, a.threads)
    out = paths.out_dir("windows") / f"windows_{a.level}.csv"
    df.to_csv(out, index=False)
    print(df.pivot(index=["start_ms", "end_ms"], columns="method", values="mean_run_mm").round(1).to_string())
    print("written to", out)


if __name__ == "__main__":
    main()
