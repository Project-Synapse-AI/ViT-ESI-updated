"""Shared building blocks of the validation scripts: run list, epochs, and one object that gives the source activity of every method."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from . import paths
from .ccepcoreg import tools
from .core import Geometry, predict, sloreta_operator, window_mask
from .models import load_leadfield, load_models

LEVELS = {"L1": "L1_all", "L2": "L2_good", "L3": "L3_best"}   # columns of manifest.csv
METHODS = ["sLORETA", *paths.MODEL_FILES]
FINAL_WINDOW_MS = (36.0, 60.0)


def load_runs(level: str = "L2", limit: int = 0) -> pd.DataFrame:
    """Runs of one quality level from manifest.csv (written by ccepcoreg/build_dataset.py), sorted by patient and run."""
    path = paths.VALIDATION_READY_DIR / "manifest.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: run `python -m real_data_validation.ccepcoreg.build_dataset` first (or set VALIDATION_READY_DIR)")
    man = pd.read_csv(path)
    runs = man[man[LEVELS[level]] == True].sort_values(["subj", "run"]).reset_index(drop=True)  # noqa: E712
    return runs.head(limit) if limit else runs


def ground_truth(run: pd.Series) -> np.ndarray:
    """Stimulated point in mm (MNI) of one manifest row."""
    return np.array([run.mni_x, run.mni_y, run.mni_z], float)


def load_epochs(run: pd.Series) -> np.ndarray:
    """Released epochs of one run, (trials, 185, 1001) in microvolts."""
    return tools.load_run(tools.dataset_root(), run.subj, run.run)[0]


def summarise(errors: pd.DataFrame, subj: np.ndarray) -> pd.DataFrame:
    """Mean per run, median, share within 20 mm and mean per patient for every column of `errors` (mm)."""
    rows = []
    for m in errors.columns:
        e = errors[m].to_numpy(float)
        rows.append(dict(method=m, mean_run_mm=e.mean(), median_mm=np.median(e), within20=float((e <= 20).mean()), mean_patient_mm=float(pd.Series(e).groupby(subj).mean().mean())))
    return pd.DataFrame(rows)


class Evaluator:
    """Holds the leadfield, brain geometry, sLORETA operator and the requested models; gives |source activity| (994, T) per method."""

    def __init__(self, methods=None, models_dir=None, leadfield=None, threads: int | None = None):
        if threads:
            torch.set_num_threads(threads)
        self.names = list(methods or METHODS)
        self.G = load_leadfield(leadfield)
        self.geo = Geometry()
        self.centroid = self.geo.centroid
        self.sloreta = sloreta_operator(self.G)
        self.models = load_models([n for n in self.names if n != "sLORETA"], models_dir)

    def activity(self, name: str, x: np.ndarray) -> np.ndarray:
        if name == "sLORETA":
            return np.abs(self.sloreta @ x)
        return np.abs(predict(self.models[name], x, self.G, gfp_scale=True))

    def peak_region(self, J: np.ndarray, mask: np.ndarray) -> int:
        """Region with the highest mean absolute amplitude in the window (the decision rule of the thesis)."""
        return int(np.argmax(J[:, mask].mean(axis=1)))

    def error_mm(self, region: int, gt: np.ndarray) -> float:
        return float(np.linalg.norm(self.centroid[region] - gt))

    def mask(self, t_ms: np.ndarray, window=FINAL_WINDOW_MS) -> np.ndarray:
        return window_mask(np.asarray(t_ms, float), (float(window[0]), float(window[1])))
