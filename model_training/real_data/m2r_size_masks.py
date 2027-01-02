"""Write the two missing masks of the M2-R size x connectivity comparison. Run from the worktree root.

M2 used 10 consecutive atlas IDs. M2-R used connected patches of 11-32 regions. Both size and
connectivity changed. These masks complete the 2 x 2 so each can be varied alone.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.sparse.csgraph import connected_components, shortest_path

SMALL = 10


def shrink(patch, adjacency, distances):
    """Grow from the focus inside the M2-R patch, always taking the nearest touching region."""
    chosen = [patch[0]]
    while len(chosen) < SMALL:
        touching = [r for r in patch if r not in chosen and adjacency[r, chosen].any()]
        chosen.append(min(touching, key=lambda r: (distances[patch[0], r], r)))
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path, help="M2-R geometry.json")
    parser.add_argument("baseline", type=Path, help="Frozen M2 manifest.json")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    grown = json.loads(args.geometry.read_bytes())
    old = json.loads(args.baseline.read_bytes())
    adjacency = np.zeros((994, 994), bool)
    for i, row in enumerate(loadmat("anatomy/fs_cortex_20k_region_mapping.mat")["nbs"][0]):
        adjacency[i, row.ravel().astype(int) - 1] = True
    adjacency |= adjacency.T
    distances = loadmat("anatomy/dis_matrix_fs_20k.mat")["raw_dis_matrix"]
    hops = shortest_path(adjacency, directed=False, unweighted=True)
    rules = {
        "anatomical10": lambda p: shrink(p["patch"], adjacency, distances),
        "ids_matched": lambda p: [(p["center"] + i) % 993 for i in range(p["size"])],
    }
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rule in rules.items():
        patches = []
        for p, clip in zip(grown["patches"], old["clips"], strict=True):
            q = [int(r) for r in rule(p)]
            if p["center"] != clip["center"] or q[0] != p["center"] or len(set(q)) != len(q):
                raise ValueError("Invalid mask")
            parts = int(connected_components(adjacency[np.ix_(q, q)], directed=False, return_labels=False))
            if name == "anatomical10" and (parts != 1 or not set(q) <= set(p["patch"]) or len(q) != SMALL):
                raise ValueError("Small anatomical patch must be a connected subset of M2-R")
            if name == "ids_matched" and q[:SMALL] != clip["patch"]:
                raise ValueError("Consecutive IDs must extend the archived M2 patch")
            reach = hops[p["center"], q]
            patches.append(dict(center=p["center"], patch=q, size=len(q), components=parts,
                                max_hops=int(reach.max()) if np.isfinite(reach).all() else None,
                                radius_mm=float(distances[p["center"], q].max())))
        for case in old["cases"]:
            if len(case["clip_indices"]) == 2:
                a, b = (set(patches[i]["patch"]) for i in case["clip_indices"])
                if a & b:
                    raise ValueError(f"{name} pair {case['sample_id']} overlaps")
        (args.out / f"{name}.json").write_text(json.dumps(dict(rule=name, patches=patches), indent=2) + "\n")
        print(name, [(p["center"], p["size"], p["components"], round(p["radius_mm"], 1)) for p in patches])


if __name__ == "__main__":
    main()
