"""Build the validation-ready dataset for the native 185-electrode model from the `ccepcoreg` BIDS release.

Read-only on the dataset.  Nothing in `model_training/`, `data_generation/` or `anatomy/` is touched.

    python -m real_data_validation.ccepcoreg.build_dataset [--out DIR] [--limit N]

Output (default ``experiments/data_experiments/validation_ready/ccepcoreg_185ch``):

    electrodes_185.csv                 channel order + template positions (mm, MNE head frame)
    manifest.csv                       one row per run: metadata, QC, ground truth, level flags, file names
    processing_log.json                parameters, counts, versions
    variant_A_full/all_runs/*.mat      -300..+698 ms @ 500 Hz, 500 samples (185 x 500)
    variant_A_full/{L1_all,L2_good,L3_best}/*.mat   hard links to the same files (one folder per level, for `-real_data_dir`)
    variant_B_event/...                -100..+698 ms @ 500 Hz (400 samples) zero-padded to 500
    variant_C_1kHz/...                 -100..+399 ms @ 1000 Hz (native rate, no decimation), 500 samples  <- matches the 1 kHz x 500 ms training data
Every .mat holds `data` and `eeg_data` (185 x 500, max-abs scaled to 1; the key `data` is the one read by `eval_real_*.py`)
plus the ground truth and provenance fields documented in the README of this folder.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat, savemat
from scipy.signal import decimate
from scipy.spatial import cKDTree

from .. import paths
from . import tools as T

REPO = paths.REPO

FS_OUT = 500                     # Hz, the model's sampling rate (n_times = 500 -> 1 s)
N_OUT = 500
LEVELS = {                       # fixed before any model is run (see 03_preprocessing_plan.md section 3)
    "hard": dict(max_outlier_channels=5, max_abs_uV=300.0, max_avgref_resid_uV=1e-3),
    "L2": dict(snr_db=6.0, split_half_r=0.8, max_d_cortex_mm=10.0),
    "L3": dict(snr_db=10.0, split_half_r=0.9, min_trials=25),
}
VARIANT_B_WINDOW_MS = (-100, 700)


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


VARIANTS = {          # folder name: (window start ms, window end ms (exclusive), decimation factor)
    "variant_A_full": (-300, 700, 2),         # 500 Hz, 1 s
    "variant_B_event": (VARIANT_B_WINDOW_MS[0], VARIANT_B_WINDOW_MS[1], 2),   # 500 Hz, -100..+698 ms, zero-padded to 500 samples
    "variant_C_1kHz": (-100, 400, 1),         # 1000 Hz (native, no decimation), 500 samples = -100..+399 ms; matches the 75-electrode training data (1 kHz x 500 ms)
}


def to_model_array(X_uV: np.ndarray, t0_ms: int, t1_ms: int, decimate_by: int = 2, ch_idx=None) -> dict:
    """trials x 185 x 1001 (uV) -> baseline (-300..-50 ms of the FULL epoch) -> trial average -> average reference -> [decimate] -> crop -> zero-pad -> max-abs scale.

    The baseline is always estimated on the full epoch before cropping (a baseline estimated inside a short window would be noisier:
    see 11_variant_c_quality_analysis.md).

    ch_idx: optional channel subset (e.g. the 75 electrodes selected from the 185); the channels are selected first and the average reference is taken over the
    selected channels (re-referencing to the subset's own average, the reference of a model trained on that subset)."""
    evk = T.baseline_correct(X_uV).mean(axis=0)                         # (185, 1001), baseline -300..-50 ms
    if ch_idx is not None:
        evk = evk[np.asarray(ch_idx)]
    evk = evk - evk.mean(axis=0, keepdims=True)                         # average reference over the channels used
    if decimate_by > 1:
        e_all = decimate(evk, decimate_by, ftype="fir", zero_phase=True, axis=1)   # anti-aliased; sample k <-> t = -300 + decimate_by*k ms
        t_all = T.T_MS[::decimate_by]
    else:
        e_all, t_all = evk, T.T_MS
    keep = (t_all >= t0_ms) & (t_all < t1_ms)                           # the epoch ends at +700 ms (exclusive)
    e = e_all[:, keep][:, :N_OUT]
    n_valid = e.shape[1]
    if n_valid < N_OUT:
        e = np.concatenate([e, np.zeros((e.shape[0], N_OUT - n_valid))], axis=1)
    scale = float(np.abs(e).max())
    return dict(eeg_uV=e, eeg=e / scale, scale_uV=scale, n_valid=n_valid, t_ms=t_all[keep][:N_OUT], fs_hz=1000 // decimate_by)


def write_run_file(out: Path, vname: str, stem: str, o: dict, r, V, ref_names, levels=("L1_all", "L2_good", "L3_best"), n_ch: int = 185) -> str:
    """Write one run of one variant (+ hard links into the level folders); returns the path relative to `out`."""
    assert o["eeg"].shape == (n_ch, N_OUT) and np.isfinite(o["eeg"]).all()
    assert abs(np.abs(o["eeg"]).max() - 1.0) < 1e-12 and np.abs(o["eeg"][:, : o["n_valid"]].mean(axis=0)).max() < 1e-9
    rec = dict(
        data=o["eeg"].astype(np.float32), eeg_data=o["eeg"].astype(np.float32), scale_uV=o["scale_uV"], n_valid_samples=o["n_valid"],
        t_ms=o["t_ms"].astype(np.float32), fs_hz=o["fs_hz"], channel_names=np.array(ref_names, dtype=object),
        subject=r.subj, run=r.run, stim_pair=r.stim_pair, current_mA=float(r.current_mA) if pd.notna(r.current_mA) else np.nan,
        pulse_ms=float(r.pulse_ms), tissue=r.tissue, angle=r.angle, hemisphere=r.hemisphere, n_trials=int(r.n_trials), n_bad_channels=int(r.n_bad),
        snr_evoked_db=float(r.snr_evoked_db), split_half_r=float(r.split_half_r_sb),
        gt_region_0based=int(r.gt_region_0based), gt_region_1based=int(r.gt_region_0based) + 1, gt_vertex_0based=int(r.gt_vertex),
        gt_vertex_pos_mm=V[int(r.gt_vertex)].astype(np.float64), stim_mni_mm=np.array([r.mni_x, r.mni_y, r.mni_z], float), d_cortex_mm=float(r.d_cortex_mm),
        level_L1=bool(r.L1_all), level_L2=bool(r.L2_good), level_L3=bool(r.L3_best), variant=vname)
    d = _mk(out / vname / "all_runs")
    savemat(d / f"{stem}.mat", rec, do_compression=True)
    for lv in levels:
        if r[lv]:
            _link(d / f"{stem}.mat", _mk(out / vname / lv) / f"{stem}.mat")
    return f"{vname}/all_runs/{stem}.mat"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(paths.VALIDATION_READY_DIR))
    ap.add_argument("--limit", type=int, default=0, help="process only the first N runs (smoke test)")
    args = ap.parse_args()
    out = Path(args.out)
    t_start = time.time()
    root = T.dataset_root(REPO)
    print("dataset:", root, "\noutput :", out)

    # ---- step 1: inventory + integrity ---------------------------------------------------------------
    inv = T.build_inventory(root)
    if args.limit:
        inv = inv.iloc[: args.limit]
    subjects = sorted(inv.subj.unique())
    ref_names = None
    pos_mm = {}
    for s in subjects:
        el, _ = T.load_subject_electrodes(root, s)
        nm = [n.upper() for n in el.name]
        ref_names = ref_names or nm
        assert nm == ref_names, f"{s}: electrode order differs from the reference order"
    template_xyz = T.gsn256_template_positions(ref_names)
    pd.DataFrame(dict(index=range(len(ref_names)), name=ref_names, x_mm=template_xyz[:, 0], y_mm=template_xyz[:, 1], z_mm=template_xyz[:, 2],
                      net_number=[int(n[1:]) for n in ref_names])).to_csv(_mk(out) / "electrodes_185.csv", index=False)

    # ---- step 2/3: per-run QC, ground truth, levels --------------------------------------------------
    V, rm, centre = T.load_fsaverage(REPO)
    gt = T.ground_truth_table(root, inv, V, rm, centre)
    vtree = cKDTree(V)
    rows = []
    for k, r in inv.iterrows():
        X, ch, good = T.load_run(root, r.subj, r.run)
        assert X.shape[1:] == (185, 1001), (r.subj, r.run, X.shape)
        assert [n.upper() for n in ch.name] == ref_names
        q = T.compute_run_qc(X, good)
        g = gt[(gt.subj == r.subj) & (gt.run == r.run)].iloc[0]
        assert bool(g.found), f"stimulated pair not found: {r.subj} {r.run}"
        _, vi = vtree.query([g.mni_x, g.mni_y, g.mni_z])
        rows.append({**r.to_dict(), **{c: q[c] for c in ("snr_evoked_db", "split_half_r_sb", "n_outlier_good_channels_z5", "max_abs_uV", "avgref_resid_good_uV", "gmfp_peak_uV")},
                     "n_trials": q["n_trials"], "n_bad": int((~good).sum()), "gt_vertex": int(vi), "gt_region_0based": int(rm[vi]),
                     "mni_x": g.mni_x, "mni_y": g.mni_y, "mni_z": g.mni_z, "d_cortex_mm": g.d_cortex_mm})
        if (k + 1) % 50 == 0:
            print(f"  QC {k + 1}/{len(inv)} ({time.time() - t_start:.0f}s)")
    m = pd.DataFrame(rows)
    h = LEVELS["hard"]
    m["L1_all"] = (m.n_outlier_good_channels_z5 <= h["max_outlier_channels"]) & (m.max_abs_uV <= h["max_abs_uV"]) & (m.avgref_resid_good_uV.abs() < h["max_avgref_resid_uV"])
    l2, l3 = LEVELS["L2"], LEVELS["L3"]
    m["L2_good"] = m.L1_all & (m.snr_evoked_db >= l2["snr_db"]) & (m.split_half_r_sb >= l2["split_half_r"]) & (m.d_cortex_mm <= l2["max_d_cortex_mm"])
    m["L3_best"] = m.L2_good & (m.snr_evoked_db >= l3["snr_db"]) & (m.split_half_r_sb >= l3["split_half_r"]) & (m.n_trials >= l3["min_trials"]) & (m.parse_flags.fillna("") == "")

    # ---- step 4-9: transform + write -----------------------------------------------------------------
    lev_cols = {"L1_all": "L1_all", "L2_good": "L2_good", "L3_best": "L3_best"}
    files = {v: [] for v in VARIANTS}
    for i, r in m.iterrows():
        X, _, good = T.load_run(root, r.subj, r.run)      # reloaded (cheap) to keep memory bounded
        stem = f"eeg_and_src_data_{r.subj}_{r.run}"
        for vname, (t0, t1, dec) in VARIANTS.items():
            files[vname].append(write_run_file(out, vname, stem, to_model_array(X, t0, t1, dec), r, V, ref_names))
        if (i + 1) % 50 == 0:
            print(f"  wrote {i + 1}/{len(m)} ({time.time() - t_start:.0f}s)")
    m["file_variant_A"] = files["variant_A_full"]
    m["file_variant_B"] = files["variant_B_event"]
    m["file_variant_C"] = files["variant_C_1kHz"]
    keep = ["subj", "run", "stim_pair", "current_mA", "pulse_ms", "freq_hz", "angle", "tissue", "hemisphere", "n_trials", "n_bad", "snr_evoked_db", "split_half_r_sb",
            "n_outlier_good_channels_z5", "max_abs_uV", "d_cortex_mm", "mni_x", "mni_y", "mni_z", "gt_vertex", "gt_region_0based", "L1_all", "L2_good", "L3_best",
            "file_variant_A", "file_variant_B", "file_variant_C"]
    m[keep].to_csv(out / "manifest.csv", index=False)

    # ---- verification with the same reader as the model's evaluation script --------------------------
    chk = loadmat(out / m.file_variant_A.iloc[0])
    assert chk["data"].shape == (185, N_OUT) and chk["eeg_data"].shape == (185, N_OUT)
    log = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), git=git_hash(), runs=int(len(m)), subjects=len(subjects), levels={k: int(m[k].sum()) for k in lev_cols},
               level_subjects={k: int(m.loc[m[k], "subj"].nunique()) for k in lev_cols}, thresholds=LEVELS, variant_B_window_ms=list(VARIANT_B_WINDOW_MS),
               fs_out_hz=dict(A=500, B=500, C=1000), variant_windows_ms={k: list(v[:2]) for k, v in VARIANTS.items()}, n_samples=N_OUT, n_electrodes=185, baseline_window_ms=list(T.BASELINE_WINDOW_MS), seconds=round(time.time() - t_start, 1),
               python=sys.version.split()[0], numpy=np.__version__)
    (out / "processing_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))


def _mk(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def _link(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        import shutil
        shutil.copy2(src, dst)


if __name__ == "__main__":
    main()
