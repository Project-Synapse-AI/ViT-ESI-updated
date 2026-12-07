"""Core functions of the real-data validation on ccepcoreg: known stimulation site = ground truth.

Model loading, inference, sLORETA, brain geometry, the localisation metric and the chance-level statistics.

Inference follows the team's real-data script (`model_training/predict/eval_real_vit.py`): the EEG (already max-abs scaled) goes through the model,
then the output is scaled per time step so that the forward projection has the measured global field power (`utils.utl.gfp_scaling`).

Localisation (pre-specified, same definition as the thesis' real-data evaluation, section 5.5): the predicted location is the region with the highest mean
absolute amplitude over a time window; the localisation error (LE) is the distance in mm between the centroid of that region and the stimulation site.
Default windows of the first analysis: late 60-300 ms and early 10-100 ms from the pulse. The final analysis scores the window 36-60 ms (see run_validation.py).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat

from . import paths

REPO = paths.REPO
paths.ensure_model_training_on_path()

WINDOWS = {"late": (60.0, 300.0), "early": (10.0, 100.0)}
N_SOURCES = 994


# ------------------------------------------------------------------------------------------------ model / inference
def load_model(kind: str, weights: str | Path, n_sensor: int, n_times: int = 500):
    """Same constructors as eval.py (`optimizer=None`), weights = a Lightning-module state_dict."""
    if kind.lower() in ("vit", "eeg_vit", "vitesi"):
        from models.vit import EEGViTpl

        model = EEGViTpl(num_sensor=n_sensor, num_source=N_SOURCES, n_times=n_times, embed_dim=256, depth=6, num_heads=8, mlp_dim=512, dropout=0.1,
                         optimizer=None, lr=1e-3, criterion=None)
    elif kind.lower() in ("deepsif", "deep_sif"):
        from models.deepsif import DeepSIFpl

        model = DeepSIFpl(num_sensor=n_sensor, num_source=N_SOURCES, temporal_input_size=n_times, optimizer=None, lr=1e-3, criterion=None)
    else:
        raise ValueError(kind)
    model.load_state_dict(torch.load(str(weights), map_location="cpu"))
    return model.eval()


@torch.no_grad()
def predict(model, X: np.ndarray, G: np.ndarray | None = None, gfp_scale: bool = True) -> np.ndarray:
    """X (n_ch, T) -> J (994, T).  gfp_scale: per-time-step amplitude scaling with the leadfield G (as in the team's real-data script)."""
    J = model(torch.from_numpy(np.ascontiguousarray(X[None])).float())[0]
    if gfp_scale:
        from utils import utl

        J = utl.gfp_scaling(torch.from_numpy(X).float(), J, torch.from_numpy(G).float())
    return J.numpy()


def sloreta_operator(G: np.ndarray, snr: float = 3.0) -> np.ndarray:
    """Standard sLORETA (Pascual-Marqui 2002) with MNE's default regularisation (lambda^2 = 1/SNR^2, SNR = 3, scaled by the mean sensor power).  Returns W (994, n_ch)."""
    n = G.shape[0]
    alpha = float(np.trace(G @ G.T) / n) / snr ** 2
    K = G.T @ np.linalg.inv(G @ G.T + alpha * np.eye(n))
    d = np.einsum("sn,ns->s", K, G)
    return K / np.sqrt(d)[:, None]


# ------------------------------------------------------------------------------------------------ geometry / ground truth
class Geometry:
    """fsaverage 20k cortex (MNI-like mm, the frame of the stimulation coordinates) and the 994 regions."""

    def __init__(self, repo: Path = REPO):
        ctx = loadmat(str(repo / "anatomy" / "fs_cortex_20k.mat"), simplify_cells=True)
        self.V = np.asarray(ctx["pos"], float)
        self.rm = loadmat(str(repo / "anatomy" / "fs_cortex_20k_region_mapping.mat"), simplify_cells=True)["rm"].astype(int)
        self.centroid = np.array([self.V[self.rm == r].mean(0) for r in range(N_SOURCES)])
        self.hemi = np.where(self.centroid[:, 0] < 0, "L", "R")
        self.n_vertices = np.bincount(self.rm, minlength=N_SOURCES)

    def vertex_scores(self, region_scores: np.ndarray) -> np.ndarray:
        return region_scores[self.rm]


def window_mask(t_ms: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    return (t_ms >= window[0]) & (t_ms < window[1])


def region_scores(J: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean absolute amplitude of every region over the window (the thesis' definition for real data)."""
    return np.abs(J[:, mask]).mean(axis=1)


def localisation(scores: np.ndarray, gt_region: int, gt_point: np.ndarray, geo: Geometry) -> dict:
    order = np.argsort(-scores)
    pred = int(order[0])
    rank = int(np.where(order == gt_region)[0][0]) + 1
    c = geo.centroid
    return dict(pred_region=pred, pred_x=c[pred, 0], pred_y=c[pred, 1], pred_z=c[pred, 2], le_mm=float(np.linalg.norm(c[pred] - gt_point)),
                le_region_mm=float(np.linalg.norm(c[pred] - c[gt_region])), gt_rank=rank, hit1=int(rank == 1), hit3=int(rank <= 3), hit5=int(rank <= 5), hit10=int(rank <= 10),
                within10=int(np.linalg.norm(c[pred] - gt_point) <= 10), within20=int(np.linalg.norm(c[pred] - gt_point) <= 20),
                hemisphere_ok=int(geo.hemi[pred] == ("L" if gt_point[0] < 0 else "R")),
                focality_top5=float((np.sort(scores ** 2)[::-1][:5]).sum() / (scores ** 2).sum()))


def run_record(model, sl_op, G, X: np.ndarray, t_ms: np.ndarray, gt_region: int, gt_point: np.ndarray, geo: Geometry) -> tuple[dict, dict]:
    """All metrics of one run for the model (with and without the GFP scaling) and sLORETA, both windows.  Returns (flat record, arrays for saving)."""
    out, arrays = {}, {}
    J = predict(model, X, G, gfp_scale=True)
    J_ns = predict(model, X, G, gfp_scale=False)
    J_sl = sl_op @ X
    for wname, w in WINDOWS.items():
        m = window_mask(t_ms, w)
        for mname, JJ in (("model", J), ("model_noscale", J_ns), ("sloreta", J_sl)):
            s = region_scores(JJ, m)
            for k, v in localisation(s, gt_region, gt_point, geo).items():
                out[f"{mname}_{wname}_{k}"] = v
            if mname in ("model", "sloreta"):
                arrays[f"scores_{mname}_{wname}"] = s.astype(np.float32)
            if mname == "model" and wname == "late":
                g = np.linalg.norm(JJ[:, m], axis=0)
                out["pred_peak_time_ms"] = float(t_ms[m][np.argmax(g)])
                Mhat = G @ JJ[:, m]
                out["fit_r2_late"] = float(1 - ((X[:, m] - Mhat) ** 2).sum() / (X[:, m] ** 2).sum())          # sensor-space fit of the forward projection (after GFP scaling)
                out["fit_corr_late"] = float(np.corrcoef(X[:, m].ravel(), Mhat.ravel())[0, 1])
    arrays["J_model_ds"] = J[:, ::5].astype(np.float16)
    arrays["t_ms_ds"] = t_ms[::5].astype(np.float32)
    return out, arrays


# ------------------------------------------------------------------------------------------------ statistics
def bootstrap_ci(values: np.ndarray, stat=np.mean, n: int = 10000, seed: int = 0, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    boots = np.array([stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n)])
    return float(stat(v)), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def shuffled_gt_null(pred_xyz: np.ndarray, gt_xyz: np.ndarray, subj: np.ndarray, n_perm: int = 2000, seed: int = 0) -> dict:
    """Chance level: pair every prediction with the ground truth of a different, randomly chosen run of ANOTHER patient."""
    rng = np.random.default_rng(seed)
    n = len(pred_xyz)
    obs = np.linalg.norm(pred_xyz - gt_xyz, axis=1)
    same = subj[:, None] == subj[None, :]
    if same.all():  # a single patient: no "other patient" exists, so the null is undefined
        nan = float("nan")
        return dict(observed_mean_run=float(obs.mean()), null_mean_run=nan, null_p05_run=nan, p_value_run=nan,
                    observed_mean_patient=float(obs.mean()), null_mean_patient=nan, null_p05_patient=nan, p_value_patient=nan)
    null_run, null_pat = [], []
    subs = pd.unique(subj)
    for _ in range(n_perm):
        j = np.empty(n, int)
        for i in range(n):
            cand = np.where(~same[i])[0]
            j[i] = cand[rng.integers(len(cand))]
        d = np.linalg.norm(pred_xyz - gt_xyz[j], axis=1)
        null_run.append(d.mean())
        null_pat.append(pd.Series(d).groupby(subj).mean().mean())
    null_run, null_pat = np.array(null_run), np.array(null_pat)
    pat_obs = pd.Series(obs).groupby(subj).mean().mean()
    return dict(observed_mean_run=float(obs.mean()), null_mean_run=float(null_run.mean()), null_p05_run=float(np.quantile(null_run, 0.05)),
                p_value_run=float((np.sum(null_run <= obs.mean()) + 1) / (n_perm + 1)), observed_mean_patient=float(pat_obs), null_mean_patient=float(null_pat.mean()),
                null_p05_patient=float(np.quantile(null_pat, 0.05)), p_value_patient=float((np.sum(null_pat <= pat_obs) + 1) / (n_perm + 1)))
