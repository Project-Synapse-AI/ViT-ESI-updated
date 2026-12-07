"""Checks the electrode configuration of the selected profile before any data are generated or any model is trained (profile = env ESI_PIPELINE, default 185).

    python kaggle_185/check_config_185.py

Verifies for the profile's files (anatomy/): the exact files (md5), the leadfield (shape n x 994, finite, no zero column, average reference and rank where the profile is average-referenced),
the electrode list (count, order = the leadfield's `ch_names` where the file has them) and the source-space files (994 region positions, region map of 20484 vertices, left / right split).
Exits with an error message when anything differs, so a wrong or modified file stops the notebook instead of silently changing the model.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config_185 as C  # noqa: E402

EXPECTED_MD5 = {                                                    # files as built / used for the results of this project
    "185": dict(leadfield="663e2dd2acf6065118d2b3058650894e", electrodes="9a287d2605d4b40a07812a0a5760498f", avg_ref=True),
    "75sub": dict(leadfield="8214d2a7f23045f1ded51bb19e431455", electrodes="3cac65c5cff7eef888b1f3773e5353d5", avg_ref=True),
    "256": dict(leadfield="9632c8554df92276b6f2f35d18c7d6e7", electrodes="608884c18e24e0a585db81756830fd51", avg_ref=True),
    "75": dict(leadfield="6d1cabf4d68fda09ecc3a3ce79afbf7f", electrodes="15323f341fb0f812efef3ec011ba7853", avg_ref=False),     # the previous team's original files, unchanged
}
SOURCES_MD5 = "1b42324541998e345546e530751a1a74"
REGION_MAP_MD5 = "4a07ef152fbd173ba900bf8ee4889dcd"
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()  # noqa: E731

exp = EXPECTED_MD5[C.PIPELINE]
rows, fails = [], []


def check(name, ok, detail=""):
    rows.append((name, ok, detail))
    if not ok:
        fails.append(name)


n = C.N_ELECTRODES
check("leadfield file is the expected one (md5)", md5(C.LEADFIELD) == exp["leadfield"], f"{C.LEADFIELD.name} {md5(C.LEADFIELD)[:12]}")
check("electrode file is the expected one (md5)", md5(C.ELECTRODES) == exp["electrodes"], f"{C.ELECTRODES.name} {md5(C.ELECTRODES)[:12]}")
check("source positions file is the expected one (md5)", md5(C.SOURCES_994) == SOURCES_MD5, md5(C.SOURCES_994)[:12])
check("region map file is the expected one (md5)", md5(C.REPO / "anatomy" / "fs_cortex_20k_region_mapping.mat") == REGION_MAP_MD5)

lf = loadmat(str(C.LEADFIELD), simplify_cells=True)
G = np.asarray(lf["G"] if "G" in lf else lf["fwd"], float)
check(f"leadfield shape is ({n}, 994)", G.shape == (n, 994), str(G.shape))
check("leadfield is finite and has no zero column", bool(np.isfinite(G).all()) and int((np.abs(G).max(0) == 0).sum()) == 0)
colmean = float(np.abs(G.mean(0)).max() / np.abs(G).max())
sv = np.linalg.svd(G, compute_uv=False); rank = int((sv > sv[0] * 1e-9).sum())
if exp["avg_ref"]:
    check("leadfield is average-referenced (max column mean / max < 1e-9)", colmean < 1e-9, f"{colmean:.1e}")
    check(f"numerical rank is {n - 1} (= {n} - 1 for the average reference)", rank == n - 1, str(rank))
else:
    check("leadfield is the unreferenced original (as the previous team trained)", colmean > 1e-3, f"column mean / max = {colmean:.1e}")
    check(f"numerical rank is {n}", rank == n, str(rank))

eloc = loadmat(str(C.ELECTRODES), simplify_cells=True)[C.ELOC_KEY]
labels = [str(x["labels"]) for x in eloc]
check(f"electrode list has {n} unique electrodes", len(labels) == n and len(set(labels)) == n, f"first {labels[:4]} last {labels[-2:]}")
pos = np.array([[x["X"], x["Y"], x["Z"]] for x in eloc], float)
check("electrode positions are finite, 3D and head-sized (60-150 mm from the head-frame origin; the net includes frontal / occipital electrodes about 130 mm away)", bool(np.isfinite(pos).all()) and 60 < np.linalg.norm(pos, axis=1).min() and np.linalg.norm(pos, axis=1).max() < 150,
      f"{np.linalg.norm(pos, axis=1).min():.0f}-{np.linalg.norm(pos, axis=1).max():.0f} mm")
if "ch_names" in lf:
    check("electrode order = the leadfield's channel order (ch_names)", [str(x) for x in lf["ch_names"]] == labels)

src = loadmat(str(C.SOURCES_994), simplify_cells=True)["positions"]
check("994 region positions (metres)", np.asarray(src).shape == (994, 3) and float(np.abs(src).max()) < 0.2, f"max |coordinate| {float(np.abs(src).max()):.3f}")
rm = loadmat(str(C.REPO / "anatomy" / "fs_cortex_20k_region_mapping.mat"), simplify_cells=True)["rm"].astype(int)
cx = loadmat(str(C.REPO / "anatomy" / "fs_cortex_20k.mat"), simplify_cells=True)["pos"]
check("region map: 20484 vertices, regions 0..993 all used", len(rm) == 20484 and rm.min() == 0 and rm.max() == 993 and len(np.unique(rm)) == 994)
check("vertex order: first 10242 vertices left (x < 0), the rest right (x > 0)", bool((cx[:10242, 0] < 0).mean() > 0.99 and (cx[10242:, 0] > 0).mean() > 0.99))

print(f"profile {C.PIPELINE}: {n} electrodes, leadfield {C.LEADFIELD.name}")
for name, ok, detail in rows:
    print(("PASS  " if ok else "FAIL  ") + name + (f"  [{detail}]" if detail else ""))
if fails:
    sys.exit("CONFIGURATION CHECK FAILED: " + "; ".join(fails))
print("configuration check passed")
