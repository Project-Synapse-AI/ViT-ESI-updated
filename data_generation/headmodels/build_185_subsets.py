"""Build the 128- and 32-electrode head models as nested subsets of the 185 ccepcoreg electrodes.

    python data_generation/headmodels/build_185_subsets.py                 # record: writes headmodels/{128,32}/
    python data_generation/headmodels/build_185_subsets.py -check -out DIR # rebuild into DIR/{128,32}/, fail if the
                                                                            # channels or leadfield differ from the record

How the electrodes are chosen (deterministic, no randomness):
  farthest-point sampling on the 185 positions, starting at the top-most electrode. Each next pick is the
  electrode farthest from all picks so far. The first 128 picks are the 128 set, the first 32 the 32 set,
  so 32 is inside 128 is inside 185, and every set spreads over the same scalp area as the 185.
  Only electrode density changes; coverage stays the same.

How the leadfield is made:
  the rows of the 185 file's `fwd_raw` (no reference) for the chosen electrodes, then average-referenced over
  the chosen electrodes. Same head model, BEM and source space as the 185; no new forward solution.

Files per set N (same keys as the 185 files): leadfield_N_20k.mat (fwd, G, fwd_raw, ch_names) and
electrode_N.mat (elocN) are generated, never committed (CLAUDE.md); electrodes_N.csv and checks_N.json are the
committed record. A rebuild must list the same channels from the same 185 file (exact) and give the same
fwd |sum| and L2 norm within 1e-9 (last float bits may differ between CPUs).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

HERE = Path(__file__).resolve().parent
SRC = HERE / "185"
SIZES = (128, 32)


def farthest_point_order(positions):
    order = [int(np.argmax(positions[:, 2]))]
    dist = np.linalg.norm(positions - positions[order[0]], axis=1)
    while len(order) < len(positions):
        j = int(np.argmax(dist))
        order.append(j)
        dist = np.minimum(dist, np.linalg.norm(positions - positions[j], axis=1))
    return order


def build():
    lf = loadmat(SRC / "leadfield_185_20k.mat")
    eloc = loadmat(SRC / "electrode_185.mat", simplify_cells=True)["eloc185"]
    names = [str(e["labels"]) for e in eloc]
    lf_names = [str(np.ravel(x)[0]) for x in np.ravel(lf["ch_names"])]
    if lf_names != names:
        sys.exit("HARD STOP: electrode_185.mat and leadfield_185_20k.mat list different channels")
    pos = np.array([[float(e[a]) for a in "XYZ"] for e in eloc])
    raw185 = lf["fwd_raw"]
    order = farthest_point_order(pos)
    out = {}
    for n in SIZES:
        keep = sorted(order[:n])  # keep the 185 file's channel order
        raw = raw185[keep]
        fwd = raw - raw.mean(axis=0, keepdims=True)
        sv = np.linalg.svd(fwd, compute_uv=False)
        rank = int(np.sum(sv > sv[0] * 1e-10))
        others = [i for i in range(len(names)) if i not in keep]
        gap = np.linalg.norm(pos[others][:, None] - pos[keep][None], axis=2).min(1) if others else np.zeros(1)
        spacing = np.sort(np.linalg.norm(pos[keep][:, None] - pos[keep][None], axis=2), 1)[:, 1]
        checks = {
            "n_electrodes": n, "parent": "185 ccepcoreg (data_generation/headmodels/185)",
            "selection": "farthest-point sampling from the top-most electrode; nested 32 < 128 < 185",
            "channels": [names[i] for i in keep],
            "shape": list(fwd.shape), "reference": "average over the chosen electrodes",
            "max_abs_column_mean": float(np.abs(fwd.mean(0)).max()),
            "rank": rank, "expected_rank": n - 1,
            "condition_number_first_rank_values": float(sv[0] / sv[n - 2]),
            "spacing_mm": {"median": float(np.median(spacing)), "min": float(spacing.min())},
            "largest_gap_to_unused_185_electrode_mm": float(gap.max()),
            "fwd_abs_sum": float(np.abs(fwd).sum()), "fwd_l2": float(np.linalg.norm(fwd)),
            "parent_sha256": hashlib.sha256((SRC / "leadfield_185_20k.mat").read_bytes()).hexdigest(),
        }
        if rank != n - 1 or not np.isfinite(fwd).all():
            sys.exit(f"HARD STOP: {n}-electrode leadfield has rank {rank}, expected {n - 1}")
        out[n] = dict(
            leadfield=dict(fwd=fwd, G=fwd, fwd_raw=raw, ch_names=np.array([names[i] for i in keep], dtype=object),
                           conductivity=lf["conductivity"],
                           note=f"rows of the 185 fwd_raw for {n} farthest-point electrodes, average-referenced over them"),
            electrodes={f"eloc{n}": np.array([dict(labels=names[i], X=pos[i, 0], Y=pos[i, 1], Z=pos[i, 2]) for i in keep],
                                             dtype=object)},
            csv="name,x_mm,y_mm,z_mm\n" + "".join(f"{names[i]},{pos[i, 0]:.4f},{pos[i, 1]:.4f},{pos[i, 2]:.4f}\n" for i in keep),
            checks=checks)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-check", action="store_true", help="compare the rebuild with the committed record")
    p.add_argument("-out", default=str(HERE), help="folder for the N/ subfolders (default: next to this script)")
    args = p.parse_args()
    for n, parts in build().items():
        c = parts["checks"]
        if args.check:
            ref = json.loads((HERE / str(n) / f"checks_{n}.json").read_text())
            for key in ("channels", "parent_sha256", "rank"):
                if ref[key] != c[key]:
                    sys.exit(f"HARD STOP: {n}-electrode rebuild differs from the committed record in {key}")
            if not np.allclose([ref["fwd_abs_sum"], ref["fwd_l2"]], [c["fwd_abs_sum"], c["fwd_l2"]], rtol=1e-9, atol=0):
                sys.exit(f"HARD STOP: {n}-electrode leadfield values differ from the committed record")
        d = Path(args.out) / str(n)
        d.mkdir(parents=True, exist_ok=True)
        savemat(d / f"leadfield_{n}_20k.mat", parts["leadfield"])
        savemat(d / f"electrode_{n}.mat", parts["electrodes"])
        if not args.check:
            (d / f"electrodes_{n}.csv").write_text(parts["csv"])
            (d / f"checks_{n}.json").write_text(json.dumps(c, indent=2) + "\n")
        print(f"{n}: shape {c['shape']}, rank {c['rank']}, cond {c['condition_number_first_rank_values']:.1f}, "
              f"spacing median {c['spacing_mm']['median']:.1f} mm, largest gap "
              f"{c['largest_gap_to_unused_185_electrode_mm']:.1f} mm{' (matches record)' if args.check else ''}")


if __name__ == "__main__":
    main()
