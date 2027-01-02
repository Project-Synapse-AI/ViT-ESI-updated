"""Draw the M4 test, training and validation foci for the proposed training data. Rules: TRAINING_DATA_PROPOSAL.md.

M4 is drawn first, from unused foci within 10 mm of an M3 focus. Training and validation foci are more than 10 mm from
every M3 and M4 focus. If too few pass, the training set shrinks. The rule and the seed do not change.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from m3_foci import ANATOMY, FILES, PILOT_REGIONS, hemispheres, sha256

HERE = Path(__file__).resolve().parent
SELECTION_SEED, MASTER_SEED, LIMIT_MM, PER_TASK = 20261227, 809164924, 10.0, 4
# Stage 1 is the smallest useful version. Stage 2 completes the full one.
STAGES = ({"m4": 80, "train": 100, "validation": 20}, {"m4": 40, "train": 150, "validation": 10})


def alternate(pool, sides, rng):
    """One random order that alternates hemispheres until one side runs out."""
    order = [rng.permutation(sorted(set(pool) & side)).tolist() for side in sides]
    return [r[i] for i in range(max(map(len, order))) for r in order if i < len(r)]


def spread(groups):
    """Mix tasks of each split evenly, so any early stop leaves all three."""
    keyed = [((i + 0.5) / len(tasks), name, task) for name, tasks in groups.items() for i, task in enumerate(tasks)]
    return [(name, task) for _, name, task in sorted(keyed, key=lambda k: k[:2])]


def draw(distances):
    m3 = [f for t in json.loads((HERE / "m3_foci.json").read_text(encoding="utf-8"))["tasks"] for f in t]
    used = set(m3) | set(PILOT_REGIONS)
    unused = [r for r in range(994) if r not in used]
    sides, rng = hemispheres(), np.random.default_rng(SELECTION_SEED)
    near = [r for r in unused if distances[r, m3].min() <= LIMIT_MM]
    m4 = alternate(near, sides, rng)[:sum(s["m4"] for s in STAGES)]
    far = [r for r in unused if r not in set(m4) and distances[r, m3 + m4].min() > LIMIT_MM]
    rest = alternate(far, sides, rng)
    want = sum(s["train"] + s["validation"] for s in STAGES)
    rest = rest[:min(want, len(rest) // PER_TASK * PER_TASK)]
    tasks, splits, number = [], [], 0
    for stage in STAGES:
        groups = {}
        for name, pool in (("m4", m4), ("validation", rest), ("train", rest)):
            chosen, pool[:] = pool[:stage[name]], pool[stage[name]:]
            groups[name] = chosen
        # Validation counts need not divide by four, so training and validation share a task where they must.
        both = groups.pop("validation") + groups["train"]
        labels = {f: "validation" for f in both[:stage["validation"]]}
        chunks = [both[i:i + PER_TASK] for i in range(0, len(both), PER_TASK)]
        cut = -(-stage["validation"] // PER_TASK)
        mixed = spread({"m4": [groups["m4"][i:i + PER_TASK] for i in range(0, len(groups["m4"]), PER_TASK)],
                        "train": chunks[cut:], "validation": chunks[:cut]})
        for name, task in mixed:
            tasks.append(task)
            splits.append(["m4" if name == "m4" else labels.get(f, "train") for f in task])
        number += len(mixed)
        stage["last_task"] = number - 1
    return tasks, splits, dict(unused=len(unused), near_m3=len(near), pass_rule=len(far))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--distances", type=Path, required=True, help="DeepSIF anatomy/dis_matrix_fs_20k.mat")
    parser.add_argument("--out", type=Path, required=True, help="New JSON file")
    args = parser.parse_args()
    tasks, splits, pools = draw(loadmat(args.distances)["raw_dis_matrix"])
    of = {f: s for task, names in zip(tasks, splits) for f, s in zip(task, names)}
    plan = dict(selection_seed=SELECTION_SEED, master_seed=MASTER_SEED, conditions=[0],
                count=len(of), excluded=PILOT_REGIONS, minimum_distance_mm=LIMIT_MM, pools=pools,
                counts={s: sum(v == s for v in of.values()) for s in ("m4", "train", "validation")},
                stage_last_task=[s["last_task"] for s in STAGES],
                inputs_sha256={f: sha256(ANATOMY / f) for f in FILES} | {args.distances.name: sha256(args.distances),
                                                                      "m3_foci.json": sha256(HERE / "m3_foci.json")},
                splits=splits, tasks=tasks)
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(plan, indent=1) + "\n")
    print({k: plan[k] for k in ("count", "counts", "pools", "stage_last_task")}, len(tasks), "tasks")


if __name__ == "__main__":
    main()
