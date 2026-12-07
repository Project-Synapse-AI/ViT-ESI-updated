"""Simulated-to-real mismatch test.

Simulates EEG with the project's own SEREEGA generator functions (data_generation/sereega/utils.py, loaded under another module name,
not modified) and the 185-electrode leadfield: first exactly like the training data (white noise, 10 dB), then changing one property at a
time (noise structure, pulse width, latency, source extent, delayed secondary sources) towards what the real recordings look like. It
measures how the localisation error of the trained model (and of sLORETA) changes. Three score windows are used: the true pulse window,
the window around the largest GFP peak, and a fixed 160-400 ms window.

    python -m real_data_validation.mismatch_test                       # ViT-ESI seed 0 + sLORETA, 200 samples per condition
    python -m real_data_validation.mismatch_test --deepsif --n 40      # DeepSIF on the secondary-source conditions

Needs `anatomy/sources_fsav_994.mat` and the ccepcoreg epochs (only for the "real EEG" noise condition).
Writes `<RDV_OUT_DIR>/mismatch/mismatch_10dB.csv` (and `mismatch_10dB_deepsif.csv`).
"""
from __future__ import annotations

import argparse
import importlib.util
import time
import warnings

import numpy as np
import pandas as pd
from scipy.io import loadmat

from . import paths
from .core import Geometry, predict, sloreta_operator
from .evaluation import load_epochs, load_runs
from .models import load_leadfield, load_models


def _load_sereega():
    spec = importlib.util.spec_from_file_location("sereega_utils", paths.REPO / "data_generation" / "sereega" / "utils.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


SU = _load_sereega()
TIMELINE = dict(n=1, srate=1000, length=500, marker="event1", prestim=0)
PULSE_SAMPLE = 100                                        # sample of the stimulation pulse in the model input (variant C: -100 ... +399 ms)

BASE = dict(n_patch=(1, 1), order=(1, 4), margin=2, width=50.0, width_dev=0.02, center=(125.0, 375.0), center_dev=0.3, ampl=(0.5, 1.5), ampl_dev=0.7, width_dev_patch=0.1,
            n_sec=0, sec_delay=(40.0, 150.0), sec_ampl=(0.5, 1.5), sec_min_dist=50.0, sec_order=(2, 4),
            noise="white", snr_db=10.0)
# defaults replicate simu_extended_source.py (1-4 patches there; one primary patch here so that the ground truth is one site, like the stimulated point), training noise of the final models: 10 dB white noise


def knn_neighbors(pos: np.ndarray, k: int = 10) -> np.ndarray:
    n = len(pos); nbs = np.zeros((n, k), dtype=np.int64)
    for i in range(n):
        d = np.sum((pos - pos[i]) ** 2, axis=1); d[i] = np.inf; nbs[i] = np.argsort(d)[:k]
    return nbs


class Simulator:
    def __init__(self, G: np.ndarray, spos: np.ndarray, geo: Geometry):
        self.G, self.spos, self.geo = G, spos, geo
        self.neigh = knn_neighbors(spos, 10)

    def draw(self, rng: np.random.Generator, cfg: dict) -> dict:
        """One simulated sample (noise-free scalp EEG + description of the sources), drawn like simu_extended_source.py."""
        c = {**BASE, **cfg}
        n_patch = int(rng.integers(c["n_patch"][0], c["n_patch"][1] + 1))
        base_ampl = rng.uniform(*c["ampl"]); base_width = rng.uniform(c["width"] * (1 - c["width_dev"]), c["width"] * (1 + c["width_dev"])); base_center = rng.uniform(*c["center"])
        removed = set(); comps, seeds, centers = [], [], []
        def add_patch(order, seed, ampl, width, center):
            nonlocal removed
            cc, patch, _ = SU.get_component_extended_src(order, seed, self.neigh, self.spos, dict(ampl=ampl, width=width, center=center), dict(ampl=0, width=0, center=0), TIMELINE)
            comps.extend(cc); seeds.append(seed); centers.append(center)
            removed |= set(np.asarray(SU.get_patch(order + c["margin"], seed, self.neigh), int).tolist())
            return patch
        for _ in range(n_patch):
            order = int(rng.integers(c["order"][0], c["order"][1] + 1))
            avail = np.array(sorted(set(range(994)) - removed)); seed = int(rng.choice(avail))
            ampl = rng.uniform(base_ampl * (1 - c["ampl_dev"]), base_ampl * (1 + c["ampl_dev"]))
            width = np.ceil(rng.uniform(base_width * (1 - c["width_dev_patch"]), base_width * (1 + c["width_dev_patch"])))
            center = np.ceil(rng.uniform(base_center * (1 - c["center_dev"]), base_center * (1 + c["center_dev"]))) if c["center_dev"] > 0 else float(np.ceil(base_center))
            add_patch(order, seed, ampl, width, center)
        prim = seeds[0]; prim_center = centers[0]
        for _ in range(int(c["n_sec"])):                                                    # delayed secondary sources far from the primary one (network propagation)
            d = np.linalg.norm(self.geo.centroid - self.geo.centroid[prim], axis=1)
            avail = np.array(sorted(set(np.where(d >= c["sec_min_dist"])[0].tolist()) - removed))
            if len(avail) == 0:
                break
            seed = int(rng.choice(avail)); order = int(rng.integers(c["sec_order"][0], c["sec_order"][1] + 1))
            add_patch(order, seed, base_ampl * rng.uniform(*c["sec_ampl"]), np.ceil(base_width), np.ceil(prim_center + rng.uniform(*c["sec_delay"])))
        X, act = SU.generate_scalp_data(comps, self.G, TIMELINE)
        return dict(X_clean=X.astype(np.float64), comps=comps, act=act, seeds=seeds, centers=centers, primary=prim, primary_center=prim_center, width=base_width, n_patch=n_patch)

    def J_true(self, s: dict) -> np.ndarray:
        J = np.zeros((994, 500))
        for cmp_, a in zip(s["comps"], s["act"]):
            J[cmp_.source] += a
        return J


def real_noise_bank(runs: list) -> np.ndarray:
    """runs = list of (185, 250) baseline segments of the trial-averaged, average-referenced real EEG (-300...-50 ms)."""
    return np.stack(runs)


def make_input(s: dict, rng: np.random.Generator, noise: str, snr_db: float, bank: np.ndarray | None) -> np.ndarray:
    """Noisy, scaled model input exactly as in the training loader: signal + noise at a global SNR (norm ratio), range scaling to the clean min/max, division by the max absolute value."""
    X = s["X_clean"]
    if noise == "white":
        nz = rng.standard_normal(X.shape)
    else:
        i, j = rng.choice(len(bank), 2, replace=False)
        nz = np.concatenate([bank[i] * rng.choice([-1, 1]), bank[j] * rng.choice([-1, 1])], axis=1)          # 2 x 250 samples of real background EEG
    x = X + nz / np.linalg.norm(nz) * np.linalg.norm(X) / np.sqrt(10 ** (snr_db / 10))
    xs = (x - x.min()) * ((X.max() - X.min()) / (x.max() - x.min())) + x.min()
    return (xs / np.abs(xs).max()).astype(np.float32)


def pulse_window(s: dict, half_min: float = 10.0) -> tuple[int, int]:
    sig = s["width"] / 6.0
    h = max(2 * sig, half_min); c = s["primary_center"]
    return int(max(c - h, 0)), int(min(c + h, 499))


def evaluate(model, W_sl, G, geo: Geometry, sim: Simulator, cfg: dict, n: int, seed: int, bank=None, keep_examples: int = 0, with_sloreta: bool = True) -> tuple[pd.DataFrame, list]:
    rng = np.random.default_rng(seed); rows, ex = [], []
    c = {**BASE, **cfg}
    for k in range(n):
        s = sim.draw(rng, cfg); X = make_input(s, rng, c["noise"], c["snr_db"], bank)
        J = predict(model, X, G, gfp_scale=True); lo, hi = pulse_window(s)
        sl = (W_sl @ X.astype(np.float64)) if with_sloreta else None
        g_ = np.convolve(X.std(0), np.ones(9) / 9, "same"); gk = int(np.clip(np.argmax(g_[20:480]) + 20, 10, 489))      # the largest pulse of the input (what an analyst would pick without knowing the truth)
        prim = geo.centroid[s["primary"]]; allseeds = geo.centroid[s["seeds"]]
        row = dict(i=k, n_patch=s["n_patch"], center=s["primary_center"], width=s["width"], n_seeds=len(s["seeds"]), lo=lo, hi=hi, gfp_peak=gk)
        for nm, JJ in (("vit", J), ("sloreta", sl)):
            if JJ is None:
                continue
            for wn, (a, b) in (("pulse", (lo, hi)), ("gfp", (gk - 10, gk + 10)), ("fixed", (160, 400))):
                sc = np.abs(JJ[:, a:b + 1]).mean(1); p = int(sc.argmax()); d = np.linalg.norm(geo.centroid[p] - prim); dn = np.linalg.norm(allseeds - geo.centroid[p], axis=1).min()
                row[f"{nm}_{wn}_le_primary"] = d; row[f"{nm}_{wn}_le_nearest_seed"] = dn; row[f"{nm}_{wn}_hit20"] = float(d <= 20); row[f"{nm}_{wn}_rank"] = int((sc > sc[s["primary"]]).sum()) + 1
        rows.append(row)
        if k < keep_examples:
            ex.append(dict(s=s, X=X, J=J, sl=sl, lo=lo, hi=hi))
    return pd.DataFrame(rows), ex


# ------------------------------------------------------------------------------------------------ conditions
CF = dict(center_dev=0.0)
CONDITIONS = {   # name: (changed settings, seed offset)  -- the seed offset keeps the samples of every condition fixed
    "R0 training-like (control)": ({}, 0),
    "noise: real EEG 15 dB": (dict(noise="real", snr_db=15.0), 4),
    "width 200 ms": (dict(width=200.0), 6),
    "latency: pulse at 15 ms": (dict(center=(115.0, 115.0), **CF), 10),
    "extent: patch order 5-6": (dict(order=(5, 6)), 11),
    "network: 1 delayed secondary source": (dict(n_sec=1, center=(125.0, 250.0), **CF), 12),
    "network: 3 delayed secondary sources": (dict(n_sec=3, center=(125.0, 250.0), **CF), 13),
}
DEEPSIF_CONDITIONS = ["R0 training-like (control)", "network: 1 delayed secondary source", "network: 3 delayed secondary sources"]


def real_background_bank(n_runs: int = 80) -> np.ndarray:
    """Pre-stimulus segments (-300...-50 ms) of real, trial-averaged, average-referenced recordings: the noise of the 'real EEG' condition."""
    pick = load_runs("L2").sample(min(n_runs, len(load_runs("L2"))), random_state=0)
    segs = []
    for _, r in pick.iterrows():
        ev = load_epochs(r).mean(0)                          # (185, 1001), microvolts, stimulus at index 300
        seg = ev[:, :250] - ev[:, :250].mean(axis=1, keepdims=True)
        seg = seg - seg.mean(axis=0, keepdims=True)          # average reference
        segs.append(seg.astype(np.float64))
    return real_noise_bank(segs)


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200, help="samples per condition")
    ap.add_argument("--deepsif", action="store_true", help="run DeepSIF on the secondary-source conditions instead of ViT-ESI + sLORETA")
    ap.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=None)
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    if a.threads:
        import torch
        torch.set_num_threads(a.threads)
    G = load_leadfield()
    geo = Geometry()
    W = sloreta_operator(G)
    spos = loadmat(str(paths.REPO / "anatomy" / "sources_fsav_994.mat"))["positions"]
    sim = Simulator(G, spos, geo)
    name = "DeepSIF" if a.deepsif else "ViT-ESI seed 0"
    model = load_models([name])[name]
    conds = a.conditions or (DEEPSIF_CONDITIONS if a.deepsif else list(CONDITIONS))
    bank = None if a.deepsif else real_background_bank()
    rows, t0 = [], time.time()
    for cname in conds:
        cfg, k = CONDITIONS[cname]
        df, _ = evaluate(model, W, G, geo, sim, cfg, a.n, (500 if a.deepsif else 100) + k, bank=bank, with_sloreta=not a.deepsif)
        row = dict(condition=cname, n=a.n)
        for m_ in (("vit",) if a.deepsif else ("vit", "sloreta")):
            for w_ in ("pulse", "gfp", "fixed"):
                row[f"{name if m_ == 'vit' else 'sLORETA'}_{w_}_LE"] = df[f"{m_}_{w_}_le_primary"].mean()
        rows.append(row)
        print(f"{cname:40s} " + "  ".join(f"{k_}={v:.1f}" for k_, v in row.items() if k_.endswith("_LE")) + f"  ({time.time() - t0:.0f}s)", flush=True)
    out = paths.out_dir("mismatch") / ("mismatch_10dB_deepsif.csv" if a.deepsif else "mismatch_10dB.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("written to", out)


if __name__ == "__main__":
    main()
