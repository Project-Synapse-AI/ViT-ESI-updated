"""Shift experiment: does the model localise the response, or the position of the response inside its input?

The pre-processed recording is moved later by s ms inside the 500-sample model input (s = 0, 20, 40, 60) and the model-time window
36-60 ms is scored. The data time of the scored window is therefore (36 - s)...(60 - s) ms. If a model only learned "activity at
36-60 ms of the input", its error would stay flat only for the shift where the real response sits in that window.

    python -m real_data_validation.shift_experiment --level L2

Writes `<RDV_OUT_DIR>/shift/shift_<level>.csv`.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import paths
from .ccepcoreg.preprocessing import preprocess
from .core import shuffled_gt_null
from .evaluation import LEVELS, Evaluator, FINAL_WINDOW_MS, ground_truth, load_epochs, load_runs

SHIFTS_MS = (0, 20, 40, 60)
DEFAULT_METHODS = ["sLORETA", "ViT-ESI seed 0", "ViT-ESI seed 12"]


def run(level: str = "L2", shifts=SHIFTS_MS, methods=None, limit: int = 0, n_perm: int = 300, threads: int | None = None) -> pd.DataFrame:
    runs = load_runs(level, limit)
    ev = Evaluator(methods or DEFAULT_METHODS, threads=threads)
    pred = {(n, s): [] for n in ev.names for s in shifts}
    gts = np.array([ground_truth(r) for _, r in runs.iterrows()])
    for i, r in runs.iterrows():
        epochs = load_epochs(r)
        for s in shifts:
            x, t = preprocess(epochs, shift_ms=s)
            mask = ev.mask(t, FINAL_WINDOW_MS)
            assert mask.sum() == 24
            for n in ev.names:
                pred[(n, s)].append(ev.peak_region(ev.activity(n, x), mask))
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(runs)} runs", flush=True)
    subj = runs.subj.to_numpy()
    rows = []
    for n in ev.names:
        for s in shifts:
            p = np.array(pred[(n, s)])
            e = np.linalg.norm(ev.centroid[p] - gts, axis=1)
            rows.append(dict(model=n, shift_ms=s, data_window=f"{FINAL_WINDOW_MS[0] - s:g}..{FINAL_WINDOW_MS[1] - s:g} ms", mean_run_mm=e.mean(),
                             mean_patient_mm=pd.Series(e).groupby(subj).mean().mean(), within20=(e <= 20).mean(),
                             chance_mm=shuffled_gt_null(ev.centroid[p], gts, subj, n_perm=n_perm)["null_mean_run"]))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", choices=list(LEVELS), default="L2")
    ap.add_argument("--shifts", type=int, nargs="+", default=list(SHIFTS_MS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-perm", type=int, default=300)
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    df = run(a.level, a.shifts, None, a.limit, a.n_perm, a.threads)
    out = paths.out_dir("shift") / f"shift_{a.level}.csv"
    df.to_csv(out, index=False)
    print(df.round(2).to_string(index=False))
    print("written to", out)


if __name__ == "__main__":
    main()
