"""Draw M3 foci. Prints a preview; writes a list only with --out, once the count is approved.

The seed fixes one order that alternates hemispheres. A larger count keeps every earlier focus.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from prepare_batch_pilot import PILOT_REGIONS, sha256

ANATOMY = Path(__file__).resolve().parents[3] / "anatomy"
SELECTION_SEED, MASTER_SEED = 20261225, 809164923
FILES = ("fs_cortex_20k_region_mapping.mat", "fs_cortex_20k.mat")


def hemispheres():
    region_of = loadmat(ANATOMY / FILES[0])["rm"].ravel()
    cortex = loadmat(ANATOMY / FILES[1])
    sides = [set(region_of[cortex[k].ravel().astype(int) - 1].tolist()) for k in ("left_ind", "right_ind")]
    if sides[0] & sides[1] or sides[0] | sides[1] != set(range(994)):
        raise ValueError("Expected every region in exactly one hemisphere")
    return sides


def ordered_foci():
    sides = hemispheres()
    rng = np.random.default_rng(SELECTION_SEED)
    left, right = (rng.permutation(sorted(s - set(PILOT_REGIONS))).tolist() for s in sides)
    return [r for pair in zip(left, right) for r in pair]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True, help="Multiple of --per-task")
    parser.add_argument("--per-task", type=int, default=4)
    parser.add_argument("--out", type=Path, help="New JSON file. Omit for a preview")
    args = parser.parse_args()
    foci = ordered_foci()
    if args.per_task < 1 or not 0 < args.count <= len(foci) or args.count % args.per_task:
        parser.error("Count must be positive, available and a multiple of --per-task")
    foci = foci[:args.count]
    balance = [sum(r in side for r in foci) for side in hemispheres()]
    plan = dict(selection_seed=SELECTION_SEED, master_seed=MASTER_SEED, conditions=[0], count=args.count,
                excluded=PILOT_REGIONS, inputs_sha256={f: sha256(ANATOMY / f) for f in FILES},
                tasks=[foci[i:i + args.per_task] for i in range(0, args.count, args.per_task)])
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(plan, indent=1) + "\n")
    else:
        print("PREVIEW, not frozen")
    print(json.dumps(plan))
    print(f"{args.count} foci, {len(plan['tasks'])} tasks, hemispheres {balance[0]} left / {balance[1]} right, "
          f"{len(set(foci) & set(PILOT_REGIONS))} used before, {args.count - len(set(foci))} repeated")


if __name__ == "__main__":
    main()
