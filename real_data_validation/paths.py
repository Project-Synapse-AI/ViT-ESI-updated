"""All paths of the real-data validation.

Nothing is hard-coded to one machine. Every external folder or file is read from an environment
variable, with a default inside the repository:

    CCEPCOREG_DIR         downloaded ccepcoreg BIDS release (contains derivatives/epochs/sub-*/eeg/...)
    VALIDATION_READY_DIR  output of ccepcoreg/build_dataset.py (manifest.csv, electrodes_185.csv)
    LEADFIELD_185         regional leadfield of the 185 electrodes (185 x 994, key "G"), built by headmodel_185/
    ESI_MODELS_DIR        folder with the trained checkpoints, one file per model (see MODEL_FILES)
    RDV_OUT_DIR           where the scripts write tables and figures

Data and trained models are not part of the repository.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _env(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, str(default)))


CCEPCOREG_DIR = _env("CCEPCOREG_DIR", REPO / "experiments" / "data_experiments" / "wsgzp-osfstorage-data-archive" / "ccepcoreg-bids" / "ccepcoreg")
VALIDATION_READY_DIR = _env("VALIDATION_READY_DIR", REPO / "experiments" / "data_experiments" / "validation_ready" / "ccepcoreg_185ch")
LEADFIELD_185 = _env("LEADFIELD_185", REPO / "anatomy" / "leadfield_185_20k.mat")
MODELS_DIR = _env("ESI_MODELS_DIR", REPO / "models_185")
OUT_DIR = _env("RDV_OUT_DIR", REPO / "real_data_validation" / "outputs")

# One checkpoint (Lightning state_dict, "best_val_model.pt") per model, relative to ESI_MODELS_DIR.
# All models: 185 electrodes, 994 regions, 10 dB training noise, 8000 training samples.
MODEL_FILES = {
    "ViT-ESI seed 0": "vitesi_seed0.pt",      # main model
    "ViT-ESI seed 12": "vitesi_seed12.pt",    # same recipe, data seed 12 (consistency check)
    "DeepSIF": "deepsif.pt",
    "1D-CNN": "cnn1d.pt",
    "LSTM": "lstm.pt",
}


def ensure_model_training_on_path() -> None:
    """The model classes live in model_training/models; make them importable as `models`."""
    p = str(REPO / "model_training")
    if p not in sys.path:
        sys.path.insert(0, p)


def out_dir(*parts: str) -> Path:
    d = OUT_DIR.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d
