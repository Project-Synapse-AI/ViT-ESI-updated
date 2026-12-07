"""Helpers for the `ccepcoreg` data: reading runs, quality control, ground truth, montage harmonisation.

Used by `build_dataset.py` and by the validation scripts. Nothing here modifies a dataset file.

Conventions
-----------
* Scalp EEG arrays are (n_trials, n_channels, n_times), 1 kHz, epoch -300..+700 ms
  (stimulus at sample index 300), stored in volts; helpers convert to microvolts.
* The model's template montage (`anatomy/electrode_75.mat`) uses the EEGLAB
  convention x = anterior, y = left, z = superior (mm).  The dataset uses RAS
  (x = right, y = anterior, z = superior).  `ras_to_eloc` converts.
"""
from __future__ import annotations

import glob
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .. import paths

FS_HZ = 1000.0
N_TIMES = 1001
T_MS = np.arange(N_TIMES) - 300           # -300 .. +700 ms, stimulus at index 300

BASELINE_WINDOW_MS = (-300, -50)          # paper / supplement: baseline correction window
SNR_PRE_MS = (-300, -10)                  # paper: SNR baseline window
SNR_POST_MS = (10, 500)                   # paper: SNR response window


# --------------------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------------------
def find_repo_root(start: str | os.PathLike | None = None) -> Path:
    """Repository root (the folder with `anatomy/` and `model_training/`)."""
    p = Path(start or os.getcwd()).resolve()
    for cand in [p, *p.parents]:
        if (cand / "anatomy").is_dir() and (cand / "model_training").is_dir():
            return cand
    raise FileNotFoundError("could not locate the repository root")


def dataset_root(repo_root: Path | None = None) -> Path:
    """Root of the downloaded ccepcoreg BIDS release (environment variable CCEPCOREG_DIR, see paths.py)."""
    return paths.CCEPCOREG_DIR


# --------------------------------------------------------------------------------------
# metadata parsing / inventory
# --------------------------------------------------------------------------------------
_NUM = r"(\d+(?:\.\d+)?)"


def parse_trial_type(s: str) -> dict:
    """`"R'6-7 5ma 0.5ms 0.5hz parallel wh_wh"` -> dict.  Unparsable tokens are flagged, never guessed."""
    tok = s.split()
    out = dict(stim_pair=np.nan, current_mA=np.nan, pulse_ms=np.nan, freq_hz=np.nan,
               angle=np.nan, tissue=np.nan, parse_flags="")
    flags = []
    if len(tok) != 6:
        out["parse_flags"] = f"n_tokens={len(tok)}"
        return out
    out["stim_pair"], out["angle"], out["tissue"] = tok[0], tok[4], tok[5]
    for key, pat, val in [("current_mA", rf"^{_NUM}ma$", tok[1]), ("pulse_ms", rf"^{_NUM}ms$", tok[2]),
                          ("freq_hz", rf"^{_NUM}hz$", tok[3])]:
        m = re.match(pat, val)
        if m:
            out[key] = float(m.group(1))
        else:
            flags.append(f"unparsable_{key}:{val}")
    out["parse_flags"] = ";".join(flags)
    return out


def list_runs(root: Path) -> pd.DataFrame:
    deriv = root / "derivatives" / "epochs"
    rows = []
    for sdir in sorted(deriv.glob("sub-*")):
        for f in sorted((sdir / "eeg").glob(f"{sdir.name}_task-ccepcoreg_run-*_epochs.npy")):
            run = re.search(r"(run-\d+)", f.name).group(1)
            rows.append(dict(subj=sdir.name, run=run))
    return pd.DataFrame(rows)


def _base(root: Path, subj: str, run: str, kind: str) -> Path:
    return root / "derivatives" / "epochs" / subj / kind / f"{subj}_task-ccepcoreg_{run}"


def build_inventory(root: Path) -> pd.DataFrame:
    """One row per run: shapes (memory-mapped, no data read), channel status counts, parsed stimulation metadata."""
    rows = []
    for _, r in list_runs(root).iterrows():
        s, run = r.subj, r.run
        eeg = np.load(str(_base(root, s, run, "eeg")) + "_epochs.npy", mmap_mode="r", allow_pickle=False)
        ie = np.load(str(_base(root, s, run, "ieeg")) + "_epochs.npy", mmap_mode="r", allow_pickle=False)
        ch = pd.read_csv(str(_base(root, s, run, "eeg")) + "_channels.tsv", sep="\t")
        chi = pd.read_csv(str(_base(root, s, run, "ieeg")) + "_channels.tsv", sep="\t")
        tt = pd.read_csv(str(_base(root, s, run, "eeg")) + "_epochs.tsv", sep="\t").trial_type.iloc[0]
        rows.append(dict(subj=s, run=run, n_trials_eeg=eeg.shape[0], n_trials_ieeg=ie.shape[0],
                         n_ch_eeg=eeg.shape[1], n_ch_ieeg=ie.shape[1], n_times=eeg.shape[2],
                         n_bad_eeg=int((ch.status == "bad").sum()), n_bad_ieeg=int((chi.status == "bad").sum()),
                         trial_type=tt, **parse_trial_type(tt)))
    inv = pd.DataFrame(rows)
    inv["hemisphere"] = np.where(inv.stim_pair.fillna("").str.contains("'"), "L", "R")
    inv["bad_frac_eeg"] = inv.n_bad_eeg / inv.n_ch_eeg
    return inv


def load_run(root: Path, subj: str, run: str):
    """-> X_uV (trials, ch, time) float64, channels DataFrame (name, status), good mask."""
    base = str(_base(root, subj, run, "eeg"))
    X = np.load(base + "_epochs.npy", allow_pickle=False) * 1e6
    ch = pd.read_csv(base + "_channels.tsv", sep="\t")
    return X, ch, (ch.status == "good").to_numpy()


def load_subject_electrodes(root: Path, subj: str):
    d = root / "derivatives" / "epochs" / subj / "eeg"
    el = pd.read_csv(d / f"{subj}_task-ccepcoreg_electrodes.tsv", sep="\t")
    fid = json.load(open(d / f"{subj}_task-ccepcoreg_coordsystem.json"))["AnatomicalLandmarkCoordinates"]
    return el, {k: np.array(v, float) for k, v in fid.items()}


def load_stim_coordinates(root: Path, subj: str) -> dict[str, pd.DataFrame]:
    """bipolar-pair coordinates (converted to mm) in native T1w and MNI152NLin2009aSym space."""
    d = root / "derivatives" / "epochs" / subj / "ieeg"
    out = {}
    for space in ("T1w", "MNI152NLin2009aSym"):
        df = pd.read_csv(d / f"{subj}_task-ccepcoreg_space-{space}_electrodes.tsv", sep="\t").set_index("name")
        out[space] = df[["x", "y", "z"]] * 1000.0
    return out


# --------------------------------------------------------------------------------------
# signal QC
# --------------------------------------------------------------------------------------
def baseline_correct(X: np.ndarray, t_ms: np.ndarray = T_MS, window=BASELINE_WINDOW_MS) -> np.ndarray:
    m = (t_ms >= window[0]) & (t_ms < window[1])
    return X - X[..., m].mean(axis=-1, keepdims=True)


def _win(t_ms, lo, hi):
    return (t_ms >= lo) & (t_ms < hi)


def _topo_corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def robust_z(x: np.ndarray) -> np.ndarray:
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    return (x - med) / (mad if mad > 0 else 1.0)


def topography_decorrelation(evoked: np.ndarray, t_ms: np.ndarray = T_MS, ref=(2, 5), thresh=0.5,
                             t_max=300) -> tuple[float, np.ndarray]:
    """Time at which the evoked topography stops resembling the 2-5 ms (artifact-dominated) topography.

    Returns (t_decorr_ms, r(t)) where r(t) is the correlation of the (3 ms smoothed) topography at t with the
    reference.  t_decorr is the first t > ref end with r < thresh; NaN if it never decorrelates before t_max.
    """
    ref_topo = evoked[:, _win(t_ms, *ref)].mean(axis=1)
    k = 3
    sm = np.apply_along_axis(lambda v: np.convolve(v, np.ones(k) / k, mode="same"), 1, evoked)
    r = np.array([_topo_corr(ref_topo, sm[:, i]) for i in range(evoked.shape[1])])
    cand = np.where((t_ms > ref[1]) & (t_ms <= t_max) & (r < thresh))[0]
    return (float(t_ms[cand[0]]) if len(cand) else np.nan), r


def compute_run_qc(X_uV: np.ndarray, good: np.ndarray, t_ms: np.ndarray = T_MS) -> dict:
    """Run-level quality metrics on *good* channels.  X_uV is the released (uncorrected) data in uV."""
    n_tr = X_uV.shape[0]
    G = X_uV[:, good, :]
    out: dict = dict(n_trials=n_tr, n_good=int(good.sum()))

    # ---- state of the released data -------------------------------------------------
    bw = _win(t_ms, *BASELINE_WINDOW_MS)
    out["baseline_offset_trial_uV"] = float(np.median(np.abs(G[:, :, bw].mean(axis=2))))
    out["baseline_offset_evoked_uV"] = float(np.median(np.abs(G.mean(axis=0)[:, bw].mean(axis=1))))
    out["avgref_resid_good_uV"] = float(np.abs(G.mean(axis=1)).max())
    out["avgref_resid_all_uV"] = float(np.abs(X_uV.mean(axis=1)).max())

    Gb = baseline_correct(G, t_ms)                       # re-baselined single trials
    evk = Gb.mean(axis=0)                                # (good, time)
    gm = evk.std(axis=0)                                 # GMFP of the evoked response

    pre = _win(t_ms, *SNR_PRE_MS)
    post = _win(t_ms, *SNR_POST_MS)
    # ---- noise / SNR -----------------------------------------------------------------
    out["noise_rms_trial_uV"] = float(np.sqrt((Gb[:, :, bw] ** 2).mean()))
    p_pre = float((evk[:, pre] ** 2).mean()); p_post = float((evk[:, post] ** 2).mean())
    out["snr_evoked_db"] = 10 * np.log10(p_post / p_pre)
    ch_pre = (evk[:, pre] ** 2).mean(axis=1); ch_post = (evk[:, post] ** 2).mean(axis=1)
    out["snr_evoked_maxch_db"] = float(10 * np.log10((ch_post / ch_pre)[np.argmax(ch_post)]))
    tr_pre = (Gb[:, :, pre] ** 2).mean(axis=(1, 2)); tr_post = (Gb[:, :, post] ** 2).mean(axis=(1, 2))
    out["snr_single_trial_db"] = float(10 * np.log10(tr_post.mean() / tr_pre.mean()))

    # ---- evoked response -----------------------------------------------------------
    m10_300 = _win(t_ms, 10, 300)
    i = np.argmax(np.where(m10_300, gm, -np.inf))
    out["gmfp_peak_uV"], out["gmfp_peak_lat_ms"] = float(gm[i]), float(t_ms[i])
    out["gmfp_baseline_uV"] = float(gm[pre].mean())
    out["evoked_ptp_max_uV"] = float((evk[:, m10_300].max(axis=1) - evk[:, m10_300].min(axis=1)).max())
    base_sd = evk[:, pre].std(axis=1) + 1e-12
    z = np.abs(evk[:, m10_300]).max(axis=1) / base_sd
    out["frac_ch_z6"] = float((z > 6).mean())

    # ---- reproducibility -----------------------------------------------------------
    if n_tr >= 4:
        a, b = Gb[0::2][:, :, m10_300].mean(axis=0).ravel(), Gb[1::2][:, :, m10_300].mean(axis=0).ravel()
        r = float(np.corrcoef(a, b)[0, 1])
        out["split_half_r"], out["split_half_r_sb"] = r, 2 * r / (1 + r)
    else:
        out["split_half_r"] = out["split_half_r_sb"] = np.nan

    # ---- stimulation artifact ------------------------------------------------------
    out["gmfp_art_2_5ms_uV"] = float(gm[_win(t_ms, 2, 5)].mean())
    out["art_to_noise_ratio"] = out["gmfp_art_2_5ms_uV"] / out["gmfp_baseline_uV"]
    out["prestim_leak_ratio"] = float(gm[_win(t_ms, -5, 0)].mean() / gm[pre].mean())
    t_dec, r_t = topography_decorrelation(evk, t_ms)
    out["art_decorr_ms"] = t_dec
    for tt in (10, 20, 30, 50):
        out[f"topo_r_{tt}ms"] = float(r_t[np.argmin(np.abs(t_ms - tt))])

    # ---- trial / channel outliers --------------------------------------------------
    t_rms_pre = np.sqrt((Gb[:, :, bw] ** 2).mean(axis=(1, 2)))
    t_rms_post = np.sqrt((Gb[:, :, post] ** 2).mean(axis=(1, 2)))
    out["n_outlier_trials_z5"] = int(((robust_z(t_rms_pre) > 5) | (robust_z(t_rms_post) > 5)).sum()) if n_tr >= 5 else 0
    ch_sd = Gb[:, :, bw].std(axis=(0, 2))
    out["n_outlier_good_channels_z5"] = int((np.abs(robust_z(ch_sd)) > 5).sum())
    out["max_abs_uV"] = float(np.abs(Gb).max())
    return out


# --------------------------------------------------------------------------------------
# montage harmonisation
# --------------------------------------------------------------------------------------
def load_template(repo_root: Path):
    e75 = loadmat(str(repo_root / "anatomy" / "electrode_75.mat"), simplify_cells=True)["eloc75"]
    labels = [e["labels"] for e in e75]
    xyz = np.array([[e["X"], e["Y"], e["Z"]] for e in e75], float)
    return labels, xyz


def ras_to_eloc(P: np.ndarray) -> np.ndarray:
    return np.c_[P[:, 1], -P[:, 0], P[:, 2]]


def _umeyama(src, dst, with_scale=True):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    d = np.ones(3); d[-1] = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag(d) @ Vt
    s = (sig * d).sum() / ((S ** 2).sum() / len(src)) if with_scale else 1.0
    return s, R, mu_d - s * R @ mu_s


def align_template_to_subject(T: np.ndarray, P_eloc: np.ndarray, trim: float = 0.8, n_iter: int = 60,
                              mode: str = "similarity") -> dict:
    """Trimmed ICP of the template (T) onto a subject's net (P_eloc), both in eloc convention.

    Only the best `trim` fraction of template electrodes (smallest NN distance) drive each update, so
    template positions the net does not cover (nasion, inion, cheek/neck-level) cannot distort the fit.
    mode: 'rigid' | 'similarity' (rotation+uniform scale) | 'affine'.
    Returns dict(T_aligned, center_T, center_P, params).
    """
    cT, cP = T.mean(0), P_eloc.mean(0)
    src, dst = T - cT, P_eloc - cP
    tree = cKDTree(dst)
    cur = src.copy()
    S1 = np.c_[src, np.ones(len(src))]
    for _ in range(n_iter):
        d, idx = tree.query(cur)
        keep = d <= np.quantile(d, trim)
        if mode == "affine":
            sol, *_ = np.linalg.lstsq(S1[keep], dst[idx[keep]], rcond=None)
            cur = S1 @ sol
        else:
            s, R, t = _umeyama(src[keep], dst[idx[keep]], with_scale=(mode == "similarity"))
            cur = s * src @ R.T + t
    return dict(T_aligned=cur, center_P=cP, center_T=cT)   # aligned template is in the subject-centred frame


def one_to_one_assignment(T_aligned: np.ndarray, P_centered: np.ndarray, allowed: np.ndarray | None = None):
    """Hungarian assignment template-electrode -> distinct net electrode (optionally restricted to `allowed`)."""
    cols = np.where(allowed)[0] if allowed is not None else np.arange(len(P_centered))
    cost = np.linalg.norm(T_aligned[:, None, :] - P_centered[None, cols, :], axis=2)
    r, c = linear_sum_assignment(cost)
    return cols[c], cost[r, c]


def fit_sphere_center(P: np.ndarray) -> np.ndarray:
    A = np.c_[2 * P, np.ones(len(P))]
    b = (P ** 2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    return sol[:3]


def spherical_spline_matrix(pos_from: np.ndarray, pos_to: np.ndarray, alpha: float = 1e-5,
                            stiffness: int = 4, n_terms: int = 50, center: np.ndarray | None = None) -> np.ndarray:
    """Perrin et al. (1989) spherical-spline interpolation matrix W so that  v_to = W @ v_from.

    Same maths and defaults as MNE-Python's `_make_interpolation_matrix` (stiffness 4, 50 Legendre terms,
    alpha 1e-5; verified numerically in the analysis notebook).  Positions are projected onto a unit
    sphere around `center` (default: least-squares sphere fitted to `pos_from`)."""
    c = fit_sphere_center(pos_from) if center is None else center
    pf = pos_from - c; pt = pos_to - c
    pf = pf / np.linalg.norm(pf, axis=1, keepdims=True)
    pt = pt / np.linalg.norm(pt, axis=1, keepdims=True)
    factors = [(2 * n + 1) / (n ** stiffness * (n + 1) ** stiffness * 4 * np.pi) for n in range(1, n_terms + 1)]

    def g(cosang):
        return np.polynomial.legendre.legval(cosang, [0] + factors)

    G_ff = g(pf @ pf.T)
    G_tf = g(pt @ pf.T)
    G_ff.flat[:: len(G_ff) + 1] += alpha
    n = len(pf)
    C = np.zeros((n + 1, n + 1))
    C[:n, :n], C[:n, n], C[n, :n] = G_ff, 1.0, 1.0
    C_inv = np.linalg.pinv(C)
    return np.hstack([G_tf, np.ones((len(pt), 1))]) @ C_inv[:, :-1]


# --------------------------------------------------------------------------------------
# ground truth geometry
# --------------------------------------------------------------------------------------
def load_fsaverage(repo_root: Path):
    cortex = loadmat(str(repo_root / "anatomy" / "fs_cortex_20k.mat"), simplify_cells=True)
    rm = loadmat(str(repo_root / "anatomy" / "fs_cortex_20k_region_mapping.mat"), simplify_cells=True)["rm"]
    V = cortex["pos"]
    centre = np.array([V[rm == k].mean(0) for k in range(994)])
    return V, rm, centre


def ground_truth_table(root: Path, inv: pd.DataFrame, V: np.ndarray, rm: np.ndarray, centre: np.ndarray):
    tree_v, tree_c = cKDTree(V), cKDTree(centre)
    cache: dict = {}
    rows = []
    for _, r in inv.iterrows():
        if r.subj not in cache:
            cache[r.subj] = load_stim_coordinates(root, r.subj)
            el, _ = load_subject_electrodes(root, r.subj)
            cache[r.subj]["_scalp"] = el[["x", "y", "z"]].to_numpy(float)
        c = cache[r.subj]
        if r.stim_pair not in c["MNI152NLin2009aSym"].index:
            rows.append(dict(subj=r.subj, run=r.run, found=False)); continue
        mni = c["MNI152NLin2009aSym"].loc[r.stim_pair].to_numpy(float)
        t1w = c["T1w"].loc[r.stim_pair].to_numpy(float)
        d_v, i_v = tree_v.query(mni)
        d_c, i_c = tree_c.query(mni)
        depth = np.linalg.norm(c["_scalp"] - t1w, axis=1).min()
        rows.append(dict(subj=r.subj, run=r.run, found=True,
                         mni_x=mni[0], mni_y=mni[1], mni_z=mni[2], t1w_x=t1w[0], t1w_y=t1w[1], t1w_z=t1w[2],
                         d_cortex_mm=d_v, region_nearest_vertex=int(rm[i_v]), region_nearest_centre=int(i_c),
                         d_region_centre_mm=d_c, nearest_scalp_electrode_mm=depth))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# prototype of the proposed model-ready transformation (illustration / feasibility check)
# --------------------------------------------------------------------------------------
def prototype_model_ready(X_uV: np.ndarray, good: np.ndarray, P_eloc_centered: np.ndarray,
                          T_aligned: np.ndarray, t_ms: np.ndarray = T_MS, trial_idx=None) -> dict:
    """Evoked-average -> baseline -> spline-interpolate onto the aligned 75-template -> avg-ref -> 500 Hz -> 500 samples.

    Returns dict(eeg_75x500_uV, eeg_scaled, scale, t_ms_500).  Illustrative; the production pipeline
    additionally applies run/trial selection (see 03_preprocessing_plan.md).
    """
    from scipy.signal import decimate

    Xs = X_uV if trial_idx is None else X_uV[trial_idx]
    Xb = baseline_correct(Xs[:, good, :], t_ms)
    evk = Xb.mean(axis=0)                                         # (good, 1001)
    W = spherical_spline_matrix(P_eloc_centered[good], T_aligned)  # (75, n_good)
    e75 = W @ evk                                                 # (75, 1001)
    e75 = e75 - e75.mean(axis=0, keepdims=True)                   # average reference over the 75 model channels
    e500 = decimate(e75, 2, ftype="fir", zero_phase=True, axis=1)[:, :501]
    e500 = e500[:, :500]                                          # t = -300 .. +698 ms, 500 samples @ 500 Hz
    scale = float(np.abs(e500).max())
    return dict(eeg_75x500_uV=e500, eeg_scaled=e500 / scale, scale=scale, t_ms_500=t_ms[::2][:500])


# --------------------------------------------------------------------------------------
# 185-channel direct validation (model trained on the native 185-electrode montage)
# --------------------------------------------------------------------------------------
def gsn256_template_positions(names) -> np.ndarray:
    """Positions (mm, MNE head frame, RAS) of the named channels in MNE's GSN-HydroCel-256 template montage."""
    import mne
    pos = mne.channels.make_standard_montage("GSN-HydroCel-256").get_positions()["ch_pos"]
    return np.array([pos[n.upper()] for n in names]) * 1000.0


def similarity_fit_named(P: np.ndarray, Q: np.ndarray):
    """Least-squares similarity (scale, rotation, translation) mapping P onto Q (rows are matched by name)."""
    c, R, t = _umeyama(P, Q)
    Pa = (c * (R @ P.T)).T + t
    return c, Pa, np.linalg.norm(Pa - Q, axis=1)


def prototype_model_ready_185(X_uV: np.ndarray, t_ms: np.ndarray = T_MS, trial_idx=None) -> dict:
    """Evoked average -> baseline (-300..-50 ms) -> average reference over all 185 channels -> 500 Hz -> 500 samples -> max-abs scale.

    No spatial mapping: the released channel order is the model's electrode order. Flagged-bad channels keep the
    values the authors interpolated (audit: they are interpolated, not raw).
    """
    from scipy.signal import decimate

    Xs = X_uV if trial_idx is None else X_uV[trial_idx]
    evk = baseline_correct(Xs, t_ms).mean(axis=0)
    evk = evk - evk.mean(axis=0, keepdims=True)
    e500 = decimate(evk, 2, ftype="fir", zero_phase=True, axis=1)[:, :500]
    scale = float(np.abs(e500).max())
    return dict(eeg_uV=e500, eeg_scaled=e500 / scale, scale=scale, t_ms_500=t_ms[::2][:500])
