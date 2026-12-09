"""
Build an N-electrode x 994-region leadfield on the fsaverage head, following the recipe of the
185-electrode report (ViTESI_185_data_models_validation_report_final.pdf, section 1.3):

  * fsaverage template head and its standard head<->MRI transform (fsaverage-trans.fif)
  * source space: 20,484 cortex points (ico5, pial), fixed orientation perpendicular to the cortex
  * three-layer BEM, conductivities brain 0.33 / skull 0.004125 / scalp 0.33 S/m (ico4 surfaces)
  * electrodes from an MNE standard montage, projected onto the scalp by MNE
  * the columns of the points of each region (anatomy/fs_cortex_20k_region_mapping.mat, `rm`)
    are summed: one column per region
  * rows re-referenced to the average over the N electrodes (--reference average, the report's
    choice; note that anatomy/leadfield_75_20k.mat is NOT average-referenced)

It then runs the report's Table 2 checks (shape/order, average reference, electrode-to-scalp
distance, rank, condition number) and writes, into --out:

  leadfield_<name>_20k.mat   key `fwd`, shape (N, 994)   (same key as leadfield_75_20k.mat)
  electrode_<name>.mat       key `eloc<name>`, EEGLAB-like struct (labels, X front, Y left, Z up, mm)
  electrodes_<name>.csv      name + MNE head coordinates (m) + distance to scalp (mm)
  checks_<name>.json         the checks
  leadfield_<name>.png       electrode layout and singular values

Which electrodes to use is a research decision and is NOT made here: pass the montage and any
channels to drop (--exclude) or an exact ordered channel list (--keep-file).

  python kaggle/build_leadfield.py --name 128 --montage GSN-HydroCel-128 --expect 128 --out /kaggle/working/lf
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
CONDUCTIVITY = (0.33, 0.004125, 0.33)


def stop(msg):
    raise SystemExit(f"HARD STOP: {msg}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="label used in the file names, e.g. 128")
    p.add_argument("--montage", required=True, help="MNE standard montage, e.g. GSN-HydroCel-128")
    p.add_argument("--exclude", default="", help="comma-separated channel names to drop")
    p.add_argument("--keep-file", help="text file, one channel name per line: exact channels and row order")
    p.add_argument("--expect", type=int, help="HARD STOP unless exactly this many electrodes remain")
    p.add_argument("--reference", choices=["average", "none"], default="average")
    p.add_argument("--region-mapping", default=str(ROOT / "anatomy" / "fs_cortex_20k_region_mapping.mat"))
    p.add_argument("--out", required=True)
    a = p.parse_args()

    import mne
    from mne.datasets import fetch_fsaverage

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- electrodes
    montage = mne.channels.make_standard_montage(a.montage)
    available = list(montage.ch_names)
    print(f"{a.montage} channels ({len(available)}): {' '.join(available)}")
    if a.keep_file:
        names = [l.strip() for l in Path(a.keep_file).read_text().splitlines() if l.strip()]
        missing = [n for n in names if n not in available]
        if missing:
            stop(f"channels in --keep-file not in {a.montage}: {missing}")
    else:
        exclude = [c.strip() for c in a.exclude.split(",") if c.strip()]
        missing = [c for c in exclude if c not in available]
        if missing:
            stop(f"--exclude names not in {a.montage}: {missing}")
        names = [c for c in available if c not in exclude]
    if len(set(names)) != len(names):
        stop("duplicate channel names")
    if a.expect is not None and len(names) != a.expect:
        stop(f"{len(names)} electrodes remain, --expect {a.expect}")
    print(f"{a.montage}: {len(available)} channels in montage, {len(names)} used")

    info = mne.create_info(names, 500.0, ch_types="eeg", verbose=False)
    info.set_montage(montage, verbose=False)

    # ---- head model (fsaverage)
    fs_dir = Path(fetch_fsaverage(verbose=False))
    subjects_dir = fs_dir.parent
    trans = fs_dir / "bem" / "fsaverage-trans.fif"
    src = mne.setup_source_space("fsaverage", spacing="ico5", surface="pial", subjects_dir=subjects_dir,
                                 add_dist=False, n_jobs=-1, verbose=False)
    for hemi in src:
        if hemi["nuse"] != 10242 or not np.array_equal(hemi["vertno"], np.arange(10242)):
            stop("ico5 source space is not the expected 2 x 10242 vertices in order")
    model = mne.make_bem_model("fsaverage", ico=4, conductivity=CONDUCTIVITY, subjects_dir=subjects_dir,
                               verbose=False)
    bem = mne.make_bem_solution(model, verbose=False)

    fwd = mne.make_forward_solution(info, trans=str(trans), src=src, bem=bem, meg=False, eeg=True,
                                    n_jobs=-1, verbose=False)
    fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True, verbose=False)
    g_vert = fwd["sol"]["data"]
    if g_vert.shape != (len(names), 20484):
        stop(f"vertex forward has shape {g_vert.shape}, expected ({len(names)}, 20484) "
             "(sources dropped outside the inner skull?)")
    if list(fwd["info"]["ch_names"]) != names:
        stop("forward channel order differs from the requested order")

    # ---- regions
    rm = loadmat(a.region_mapping)["rm"].ravel().astype(int)
    if rm.shape != (20484,) or rm.min() != 0 or rm.max() != 993 or len(np.unique(rm)) != 994:
        stop("region mapping is not 20484 vertices -> 994 regions")
    G = np.zeros((len(names), 994))
    for r in range(994):
        G[:, r] = g_vert[:, rm == r].sum(axis=1)
    if a.reference == "average":
        G = G - G.mean(axis=0, keepdims=True)

    # ---- checks (report Table 2)
    head_to_mri = mne.read_trans(trans)  # fsaverage-trans.fif may be stored in either direction
    if head_to_mri["from"] != mne.io.constants.FIFF.FIFFV_COORD_HEAD:
        head_to_mri = mne.transforms.invert_transform(head_to_mri)
    if head_to_mri["from"] != mne.io.constants.FIFF.FIFFV_COORD_HEAD or head_to_mri["to"] != mne.io.constants.FIFF.FIFFV_COORD_MRI:
        stop(f"unexpected transform {head_to_mri}")
    pos_head = np.array([ch["loc"][:3] for ch in info["chs"]])
    pos_mri = mne.transforms.apply_trans(head_to_mri, pos_head)
    scalp = [s for s in model if s["id"] == mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_HEAD][0]
    dist_mm = cKDTree(scalp["rr"]).query(pos_mri)[0] * 1000
    s = np.linalg.svd(G, compute_uv=False)
    rank = int(np.linalg.matrix_rank(G))
    checks = {
        "name": a.name, "montage": a.montage, "n_electrodes": len(names), "channels": names,
        "excluded": [c for c in available if c not in names],
        "shape": list(G.shape), "reference": a.reference,
        "max_abs_column_mean": float(np.abs(G.mean(axis=0)).max()),
        "electrode_to_scalp_mm": {"median": float(np.median(dist_mm)), "max": float(dist_mm.max())},
        "rank": rank, "expected_rank": len(names) - (1 if a.reference == "average" else 0),
        "condition_number_first_rank_values": float(s[0] / s[rank - 1]),
        "conductivity_S_per_m": CONDUCTIVITY, "bem_ico": 4, "source_space": "fsaverage ico5 pial, fixed",
        "mne_version": mne.__version__,
    }
    if checks["rank"] != checks["expected_rank"]:
        stop(f"rank {rank}, expected {checks['expected_rank']}")
    print(json.dumps({k: v for k, v in checks.items() if k not in ("channels", "excluded")}, indent=2))

    # ---- save
    savemat(out / f"leadfield_{a.name}_20k.mat", {"fwd": G})
    xyz_mm = pos_head * 1000
    eloc = np.zeros((1, len(names)), dtype=[("labels", "O"), ("X", "O"), ("Y", "O"), ("Z", "O")])
    for i, n in enumerate(names):  # EEGLAB convention as in electrode_75.mat: X front, Y left, Z up
        eloc[0, i] = (n, xyz_mm[i, 1], -xyz_mm[i, 0], xyz_mm[i, 2])
    savemat(out / f"electrode_{a.name}.mat", {f"eloc{a.name}": eloc})
    with open(out / f"electrodes_{a.name}.csv", "w") as f:
        f.write("name,x_head_m,y_head_m,z_head_m,dist_to_scalp_mm\n")
        for n, (x, y, z), d in zip(names, pos_head, dist_mm):
            f.write(f"{n},{x:.6f},{y:.6f},{z:.6f},{d:.2f}\n")
    (out / f"checks_{a.name}.json").write_text(json.dumps(checks, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(12, 4))
    ax1 = fig.add_subplot(1, 3, 1)
    mne.viz.plot_sensors(info, kind="topomap", show_names=len(names) <= 64, axes=ax1, show=False)
    ax1.set_title(f"{len(names)} electrodes ({a.montage})")
    ax2 = fig.add_subplot(1, 3, 2)
    ax2.semilogy(s / s[0])
    ax2.set_title(f"singular values (rank {rank})")
    ax3 = fig.add_subplot(1, 3, 3)
    ax3.imshow(G, aspect="auto", cmap="RdBu_r", vmin=-np.abs(G).max(), vmax=np.abs(G).max())
    ax3.set_title(f"G {G.shape[0]} x {G.shape[1]}")
    fig.tight_layout()
    fig.savefig(out / f"leadfield_{a.name}.png", dpi=120)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
