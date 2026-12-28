"""Smaller electrode sets taken from the original 75 electrodes, as in the DeepSIF electrode study (Rong et al. 2025).

    python headmodel_sub75/build_headmodel_sub75.py --repo <185_head-training clone> --select_only          # mapping tables only
    python headmodel_sub75/build_headmodel_sub75.py --repo <185_head-training clone> --set sub32            # writes into <clone>/anatomy

Method of the paper (section 2.2): the smaller leadfields are rows of the 75-electrode leadfield, and one network is trained per set.
Its exact electrode lists (Supplementary Fig. S1) were not available here, so standard layouts that lie fully inside the 75 are used:
  sub64  BioSemi 64 (10-10; the layout of the 64-channel model in the first DeepSIF paper)
  sub32  BioSemi 32 (10-20 system)
  sub21  the 21 named sites of the 10-20 system, including Fpz and Oz
  sub16  the 10-20 system without the midline and without Fpz / Oz
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "headmodel_netmap")]  # Kaggle: both files are in one folder
from build_headmodel_netmap import register_profile  # noqa: E402

SETS = {
    "sub64": "Fp1 AF7 AF3 F1 F3 F5 F7 FT7 FC5 FC3 FC1 C1 C3 C5 T7 TP7 CP5 CP3 CP1 P1 P3 P5 P7 P9 PO7 PO3 O1 Iz Oz POz Pz CPz "
             "Fpz Fp2 AF8 AF4 AFz Fz F2 F4 F6 F8 FT8 FC6 FC4 FC2 FCz Cz C2 C4 C6 T8 TP8 CP6 CP4 CP2 P2 P4 P6 P8 P10 PO8 PO4 O2",
    "sub32": "Fp1 AF3 F7 F3 FC1 FC5 T7 C3 CP1 CP5 P7 P3 Pz PO3 O1 Oz O2 PO4 P4 P8 CP6 CP2 C4 T8 FC6 FC2 F4 F8 AF4 Fp2 Fz Cz",
    "sub21": "Fp1 Fpz Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 O1 Oz O2",
    "sub16": "Fp1 Fp2 F7 F3 F4 F8 T7 C3 C4 T8 P7 P3 P4 P8 O1 O2",
}
REF_NOTE = "NOT re-referenced, like the 75-electrode leadfield whose rows it holds"


def select(repo, key):
    eloc = loadmat(str(repo / "anatomy/electrode_75.mat"), simplify_cells=True)["eloc75"]
    labels = [str(e["labels"]) for e in eloc]
    fwd = loadmat(str(repo / "anatomy/leadfield_75_20k.mat"))["fwd"].astype(float)
    names = SETS[key].split()
    n = int(key[3:])
    if fwd.shape != (75, 994) or len(set(labels)) != 75 or len(set(names)) != n or not set(names) <= set(labels):
        sys.exit(f"HARD STOP: {key} is not a set of {n} electrodes of the 75")
    idx = [labels.index(x) for x in names]
    if np.linalg.matrix_rank(fwd[idx]) != n:
        sys.exit(f"HARD STOP: {key} leadfield is not of rank {n}")
    return names, idx, [eloc[i] for i in idx], fwd[idx]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--set", choices=sorted(SETS), help="set to build in the clone")
    p.add_argument("--select_only", action="store_true", help="write the mapping tables of all sets to outputs/")
    a = p.parse_args()
    repo = a.repo.resolve()
    if a.select_only:
        summary = {}
        for key in SETS:
            names, idx, _, fwd = select(repo, key)
            with (HERE / f"outputs/electrodes_{key}.csv").open("w", newline="") as f:
                w = csv.writer(f, lineterminator="\n"); w.writerow(["order", "electrode", "row_in_75"])
                w.writerows((k + 1, x, i + 1) for k, (x, i) in enumerate(zip(names, idx)))
            summary[key] = dict(n_electrodes=len(names), leadfield_shape=list(fwd.shape), rank=int(np.linalg.matrix_rank(fwd)))
        (HERE / "outputs/summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
        return
    if not a.set:
        p.error("give --set or --select_only")
    key, anatomy = a.set, repo / "anatomy"
    names, idx, eloc, fwd = select(repo, key)
    free = np.load(anatomy / "leadfield_75_20k_free.npz")["lfd_free"]
    leadfield, electrodes = anatomy / f"leadfield_{key}_20k.mat", anatomy / f"electrode_{key}.mat"
    savemat(leadfield, dict(fwd=fwd, ch_names=np.array(names, dtype=object)))
    savemat(electrodes, {f"eloc{key}": np.array([dict(labels=x, X=float(e["X"]), Y=float(e["Y"]), Z=float(e["Z"]))
                                                for x, e in zip(names, eloc)], dtype=object)})
    np.savez_compressed(anatomy / f"leadfield_{key}_20k_free.npz", lfd_free=free[idx])
    register_profile(repo, key, len(names), leadfield, electrodes, f"= {len(names)} of the original 75 electrodes (10-10 names)", REF_NOTE)
    print(f"profile {key} ready: {len(names)} of the 75 electrodes")


if __name__ == "__main__":
    main()
