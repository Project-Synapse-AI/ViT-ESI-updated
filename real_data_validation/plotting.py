"""Brain images of the real-data validation (one run, one patient, several methods in one figure)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .core import WINDOWS, Geometry


def _view_xy(V: np.ndarray, P: np.ndarray, view: str, hemi: str):
    """(horizontal, vertical) plot coordinates for 'lateral', 'top', 'front' views."""
    if view == "lateral":                                   # looking at the hemisphere of the stimulation: anterior to the left for the left hemisphere
        sgn = -1.0 if hemi == "L" else 1.0
        return sgn * V[:, 1], V[:, 2], sgn * P[..., 1], P[..., 2]
    if view == "top":
        return V[:, 0], V[:, 1], P[..., 0], P[..., 1]
    return V[:, 0], V[:, 2], P[..., 0], P[..., 2]           # front


def plot_run(path: Path, rec: dict, X: np.ndarray, t_ms: np.ndarray, scores: dict, geo: Geometry, gt_point: np.ndarray, gt_region: int, title: str, window=WINDOWS["late"], J=None, t_ds=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hemi = "L" if gt_point[0] < 0 else "R"
    fig = plt.figure(figsize=(17, 9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.5])
    ax0 = fig.add_subplot(gs[0, 0:2])
    ax0.plot(t_ms, X.T, lw=0.3, color="gray"); ax0.axvspan(*window, color="green", alpha=0.12, label="window"); ax0.axvline(0, color="k", lw=0.8)
    ax0.set_title("measured EEG (scaled)"); ax0.set_xlabel("ms from the pulse"); ax0.legend(fontsize=7)
    ax1 = fig.add_subplot(gs[0, 2])
    if J is not None:
        g = np.linalg.norm(J.astype(float), axis=0); ax1.plot(t_ds, g / g.max(), label="model: source power")
    gm = X.std(axis=0); ax1.plot(t_ms, gm / gm.max(), label="EEG GMFP", alpha=0.7); ax1.axvspan(*window, color="green", alpha=0.12); ax1.legend(fontsize=7); ax1.set_xlabel("ms")
    ax1.set_title("time course")
    pc = rec["pred_xyz"]
    vs = geo.vertex_scores(scores["model"]); vs = vs / (vs.max() + 1e-12)
    sl = geo.vertex_scores(scores["sloreta"]); sl = sl / (sl.max() + 1e-12)
    for k, view in enumerate(("lateral", "top", "front")):
        ax = fig.add_subplot(gs[1, k])
        hx, hy, gx, gy = _view_xy(geo.V, np.vstack([gt_point, pc, geo.centroid[gt_region]]), view, hemi)
        sel = np.ones(len(geo.V), bool) if view != "lateral" else ((geo.V[:, 0] < 0) == (hemi == "L"))
        ax.scatter(hx[sel], hy[sel], c="#e6e6e6", s=1.2, rasterized=True)
        o = np.argsort(vs[sel])
        m = vs[sel][o] > 0.15
        ax.scatter(hx[sel][o][m], hy[sel][o][m], c=vs[sel][o][m], cmap="YlOrRd", vmin=0.15, vmax=1, s=4, rasterized=True)
        gr = geo.rm == gt_region
        ax.scatter(hx[gr], hy[gr], facecolors="none", edgecolors="tab:cyan", s=14, linewidths=0.7, label="GT region")
        ax.scatter(gx[0], gy[0], marker="*", s=330, c="lime", edgecolors="k", label="stimulation site (GT)", zorder=5)
        ax.scatter(gx[1], gy[1], marker="X", s=140, c="tab:blue", edgecolors="k", label="model peak region", zorder=5)
        ax.plot([gx[0], gx[1]], [gy[0], gy[1]], "--", c="tab:blue", lw=1)
        ps = rec["sloreta_xyz"]; _, _, sx, sy = _view_xy(geo.V, ps, view, hemi)
        ax.scatter(sx, sy, marker="P", s=90, c="tab:purple", edgecolors="k", label="sLORETA peak", zorder=4)
        ax.set_aspect("equal"); ax.set_title(f"{view} view", fontsize=9); ax.axis("off")
        if k == 0:
            ax.legend(fontsize=7, loc="lower left")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=70)
    plt.close(fig)


def plot_patient(path: Path, df_p: pd.DataFrame, geo: Geometry, title: str, prefix: str = "model_late"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 4, figsize=(20, 5))
    cmap = plt.get_cmap("tab20")
    for k, (view, a) in enumerate(zip(("top", "lateral", "front"), ax[:3])):
        hx, hy, _, _ = _view_xy(geo.V, np.zeros((1, 3)), view, "R")
        a.scatter(hx, hy, c="#e6e6e6", s=0.8, rasterized=True)
        for i, (_, r) in enumerate(df_p.iterrows()):
            gt = np.array([r.gt_x, r.gt_y, r.gt_z]); pr = np.array([r[f"{prefix}_pred_x"], r[f"{prefix}_pred_y"], r[f"{prefix}_pred_z"]])
            _, _, gx, gy = _view_xy(geo.V, np.vstack([gt, pr]), view, "R")             # horizontal / vertical coordinates of [site, prediction]
            a.annotate("", xy=(gx[1], gy[1]), xytext=(gx[0], gy[0]), arrowprops=dict(arrowstyle="->", color=cmap(i % 20), lw=1.2))
            a.scatter(gx[0], gy[0], marker="*", s=130, color=cmap(i % 20), edgecolors="k", zorder=5)
        a.set_aspect("equal"); a.axis("off"); a.set_title(f"{view} (star = stimulation site, arrow -> model peak)", fontsize=8)
    d = df_p.sort_values("run")
    ax[3].barh(d.run, d[f"{prefix}_le_mm"], color=[cmap(i % 20) for i in range(len(d))]); ax[3].set_xlabel("LE (mm)"); ax[3].set_title("localisation error per run"); ax[3].invert_yaxis()
    fig.suptitle(title); fig.tight_layout(rect=(0, 0, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=75)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ plotting: several methods in one figure
METHOD_STYLE = {"vit": dict(label="ViT-ESI", color="tab:blue", marker="X"), "deepsif": dict(label="DeepSIF", color="tab:red", marker="D"), "sloreta": dict(label="sLORETA", color="tab:purple", marker="P")}


def plot_run_compare(path: Path, methods: dict, X: np.ndarray, t_ms: np.ndarray, geo: Geometry, gt_point: np.ndarray, gt_region: int, title: str, window=WINDOWS["late"]):
    """One figure per run with every method in its own row.  methods = {key: dict(scores=(994,), pred_xyz=(3,), le=float, J=(994, T') or None, t_ds=(T',) or None)}, key in METHOD_STYLE."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hemi = "L" if gt_point[0] < 0 else "R"
    nm = len(methods)
    fig = plt.figure(figsize=(17, 4.2 + 3.9 * nm))
    gs = fig.add_gridspec(1 + nm, 3, height_ratios=[1] + [1.5] * nm)
    ax0 = fig.add_subplot(gs[0, 0:2])
    ax0.plot(t_ms, X.T, lw=0.3, color="gray"); ax0.axvspan(*window, color="green", alpha=0.12, label="analysis window"); ax0.axvline(0, color="k", lw=0.8)
    ax0.set_title("measured EEG (scaled)"); ax0.set_xlabel("ms from the pulse"); ax0.legend(fontsize=7)
    ax1 = fig.add_subplot(gs[0, 2])
    gm = X.std(axis=0); ax1.plot(t_ms, gm / gm.max(), color="k", lw=1.2, label="EEG GMFP")
    for key, m in methods.items():
        if m.get("J") is not None:
            g = np.linalg.norm(m["J"].astype(float), axis=0); ax1.plot(m["t_ds"], g / g.max(), color=METHOD_STYLE[key]["color"], label=f"{METHOD_STYLE[key]['label']}: source power", alpha=0.85)
    ax1.axvspan(*window, color="green", alpha=0.12); ax1.legend(fontsize=7); ax1.set_xlabel("ms"); ax1.set_title("time course (normalised)")
    for row, (key, m) in enumerate(methods.items(), start=1):
        st = METHOD_STYLE[key]
        vs = geo.vertex_scores(m["scores"]); vs = vs / (vs.max() + 1e-12)
        for k, view in enumerate(("lateral", "top", "front")):
            ax = fig.add_subplot(gs[row, k])
            hx, hy, gx, gy = _view_xy(geo.V, np.vstack([gt_point, m["pred_xyz"]]), view, hemi)
            sel = np.ones(len(geo.V), bool) if view != "lateral" else ((geo.V[:, 0] < 0) == (hemi == "L"))
            ax.scatter(hx[sel], hy[sel], c="#e6e6e6", s=1.2, rasterized=True)
            o = np.argsort(vs[sel]); mk = vs[sel][o] > 0.15
            ax.scatter(hx[sel][o][mk], hy[sel][o][mk], c=vs[sel][o][mk], cmap="YlOrRd", vmin=0.15, vmax=1, s=4, rasterized=True)
            gr = geo.rm == gt_region
            ax.scatter(hx[gr], hy[gr], facecolors="none", edgecolors="tab:cyan", s=14, linewidths=0.7, label="GT region")
            ax.scatter(gx[0], gy[0], marker="*", s=330, c="lime", edgecolors="k", label="stimulation site (GT)", zorder=5)
            ax.scatter(gx[1], gy[1], marker=st["marker"], s=140, c=st["color"], edgecolors="k", label=f"{st['label']} peak region", zorder=5)
            ax.plot([gx[0], gx[1]], [gy[0], gy[1]], "--", c=st["color"], lw=1)
            ax.set_aspect("equal"); ax.axis("off"); ax.set_title(f"{st['label']}: {view} view" + (f"  (LE {m['le']:.1f} mm)" if k == 0 else ""), fontsize=9)
            if k == 0:
                ax.legend(fontsize=7, loc="lower left")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=65)
    plt.close(fig)


def plot_patient_compare(path: Path, df_p: pd.DataFrame, geo: Geometry, title: str, prefixes: dict):
    """Per patient: one row per method (arrows stimulation site -> predicted peak, one colour per run, three views) and a grouped bar chart of the LE of every run.
    prefixes = {key: column prefix of the predicted xyz / LE columns in df_p}, key in METHOD_STYLE."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nm = len(prefixes)
    fig = plt.figure(figsize=(20, 4.6 * nm))
    gs = fig.add_gridspec(nm, 4, width_ratios=[1, 1, 1, 1.1])
    cmap = plt.get_cmap("tab20")
    d = df_p.sort_values("run").reset_index(drop=True)
    for row, (key, pref) in enumerate(prefixes.items()):
        st = METHOD_STYLE[key]
        for k, view in enumerate(("top", "lateral", "front")):
            a = fig.add_subplot(gs[row, k])
            hx, hy, _, _ = _view_xy(geo.V, np.zeros((1, 3)), view, "R")
            a.scatter(hx, hy, c="#e6e6e6", s=0.8, rasterized=True)
            for i, r in d.iterrows():
                gt = np.array([r.gt_x, r.gt_y, r.gt_z]); pr = np.array([r[f"{pref}_pred_x"], r[f"{pref}_pred_y"], r[f"{pref}_pred_z"]])
                _, _, gx, gy = _view_xy(geo.V, np.vstack([gt, pr]), view, "R")
                a.annotate("", xy=(gx[1], gy[1]), xytext=(gx[0], gy[0]), arrowprops=dict(arrowstyle="->", color=cmap(i % 20), lw=1.2))
                a.scatter(gx[0], gy[0], marker="*", s=130, color=cmap(i % 20), edgecolors="k", zorder=5)
            a.set_aspect("equal"); a.axis("off"); a.set_title(f"{st['label']}, {view} (star = stimulation site, arrow -> peak)", fontsize=8)
    ab = fig.add_subplot(gs[:, 3]); ypos = np.arange(len(d)); h = 0.8 / nm
    for j, (key, pref) in enumerate(prefixes.items()):
        ab.barh(ypos + (j - (nm - 1) / 2) * h, d[f"{pref}_le_mm"], height=h, color=METHOD_STYLE[key]["color"], label=METHOD_STYLE[key]["label"])
    ab.set_yticks(ypos); ab.set_yticklabels(d.run); ab.invert_yaxis(); ab.set_xlabel("LE (mm)"); ab.set_title("localisation error per run"); ab.legend(fontsize=8)
    fig.suptitle(title); fig.tight_layout(rect=(0, 0, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=65)
    plt.close(fig)
