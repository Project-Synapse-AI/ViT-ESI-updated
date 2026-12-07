"""Loading of the five trained 185-electrode models and of the leadfield."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat

from . import paths
from .core import N_SOURCES, load_model

N_SENSORS = 185

_KIND = {"ViT-ESI seed 0": "vit", "ViT-ESI seed 12": "vit", "DeepSIF": "deepsif", "1D-CNN": "cnn1d", "LSTM": "lstm"}


def load_baseline(kind: str, weights: str | Path):
    """1D-CNN or LSTM with the constructor arguments of the 185-electrode training runs."""
    paths.ensure_model_training_on_path()
    if kind == "cnn1d":
        from models.cnn_1d import CNN1Dpl

        model = CNN1Dpl([N_SENSORS, 4096, N_SOURCES], 5, False, criterion=None)
    elif kind == "lstm":
        from models.lstm import HeckerLSTMpl

        model = HeckerLSTMpl(N_SENSORS, 85, N_SOURCES, False, criterion=None, mc_dropout_rate=0)
    else:
        raise ValueError(kind)
    model.load_state_dict(torch.load(str(weights), map_location="cpu"))
    return model.eval()


def load_models(names=None, models_dir: str | Path | None = None) -> dict:
    """{display name: model in eval mode} for the requested names (default: all five)."""
    base = Path(models_dir) if models_dir else paths.MODELS_DIR
    out = {}
    for name in names or paths.MODEL_FILES:
        w = base / paths.MODEL_FILES[name]
        if not w.is_file():
            raise FileNotFoundError(f"checkpoint for '{name}' not found: {w} (set ESI_MODELS_DIR, see README)")
        kind = _KIND[name]
        out[name] = load_model(kind, w, N_SENSORS) if kind in ("vit", "deepsif") else load_baseline(kind, w)
    return out


def load_leadfield(path: str | Path | None = None) -> np.ndarray:
    """Regional leadfield G (185 x 994) of the 185 electrodes."""
    p = Path(path) if path else paths.LEADFIELD_185
    if not p.is_file():
        raise FileNotFoundError(f"leadfield not found: {p} (run headmodel_185/build_headmodel_185.py or set LEADFIELD_185)")
    return np.asarray(loadmat(str(p))["G"], float)
