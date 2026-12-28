"""Prepare the M4 test cases with M3's own case builder. Runs no model and computes no metric.

    python -m model_training.real_data.m4_inputs --dest model_training/results/nmm-train --scales FILE --deepsif-root ...
        --work DIR --cache NEW --cases NEW

Refuses to touch an M4 archive until the approval is recorded in nmm_benchmark/TRAINING_PLAN.md and all 98 tasks are verified.
Cases follow M3 with a new seed: up to six windows per focus, one round of pairs, the same conditions, backgrounds and noise.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from model_training.real_data.ictal_evaluator import sha256
from model_training.real_data.m2r_geometry import candidates
from model_training.real_data.m3_inputs import freeze, growth, prepare, scales
from model_training.real_data.nmm_benchmark import ROOT
from model_training.real_data.nmm_training import M3_PLAN, PLAN, allowed_foci

SEED = 20261230  # M3 used 20261227 and the training data 20261229
TRAINING_PLAN = Path(__file__).resolve().parent / "nmm_benchmark/TRAINING_PLAN.md"


def m4_tasks():
    """{task: foci}. No M4 focus may be a training, validation, M3 or development focus."""
    plan, m3 = json.loads(PLAN.read_bytes()), json.loads(M3_PLAN.read_bytes())
    tasks = {i: foci for i, (foci, s) in enumerate(zip(plan["tasks"], plan["splits"], strict=True)) if "m4" in s}
    foci = {f for t in tasks.values() for f in t}
    if any(set(plan["splits"][i]) != {"m4"} for i in tasks) or len(foci) != 120 or \
            foci & (set(allowed_foci()) | {f for t in m3["tasks"] for f in t} | set(m3["excluded"])):
        raise ValueError("The plan does not separate the M4 foci")
    return tasks


def require_approval(path=TRAINING_PLAN):
    title = path.read_text(encoding="utf-8").splitlines()[0]
    if "NOT APPROVED" in title or "APPROVED" not in title:
        raise SystemExit("The training plan is not approved, so M4 stays closed")


def grow(foci, deepsif_root, out, batches=4):
    """DeepSIF's published patch growth. Needs WSL with Octave, and runs from the worktree root."""
    os.chdir(ROOT)
    for i in range(batches):
        folder = out / f"batch-{i}"
        if not (folder / "candidates.mat").exists():
            folder.mkdir(parents=True, exist_ok=True)
            candidates(str(deepsif_root), foci[i::batches], folder)
    return growth(out)


def complete_scales(known, foci):
    """The published file has no scale for focus 993. It gets the median. Only pairs at native amplitude depend on scales."""
    missing = sorted(set(foci) - set(known))
    middle = float(np.median(list(known.values())))
    return known | {f: middle for f in missing}, missing


def build(tasks, dest, pool, scale_file, deepsif_root, work, cache, cases, seed=SEED):
    verified = json.loads((dest / "verified.json").read_text())
    if verified["plan_sha256"] != sha256(PLAN) or not set(map(str, tasks)) <= set(verified["archives"]):
        raise SystemExit("Every task used here must be verified against the committed plan first")
    archives = {(a := verified["archives"][str(t)]) and dest / a["run"] / f"task-{t:03d}/results.tar.gz": a["sha256"] for t in tasks}
    foci = [f for t in tasks.values() for f in t]
    scale, without = complete_scales(scales(scale_file), foci)
    prepared = prepare(archives, pool, scale, work, seed)
    if {p.parent for p in work.glob("*/units.json")} != set(prepared):
        raise SystemExit("The work folder holds other archives")
    freeze(work, foci, deepsif_root, cache, cases, seed,
           provenance=dict(plan_sha256=sha256(PLAN), scales_sha256=sha256(scale_file), foci_with_median_scale=without))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("dest", "scales", "deepsif-root", "work", "cache", "cases"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    require_approval()
    if not json.loads((args.dest / "verified.json").read_text())["complete"]:
        raise SystemExit("All 98 tasks must be verified first")
    for name in vars(args):
        setattr(args, name, getattr(args, name).resolve())
    tasks = m4_tasks()
    pool = grow(sorted(f for t in tasks.values() for f in t), args.deepsif_root, args.work.with_name(args.work.name + "-growth"))
    build(tasks, args.dest, pool, args.scales, args.deepsif_root, args.work, args.cache, args.cases)


if __name__ == "__main__":
    main()
