"""Run the #4 validation-selected ViTESI checkpoint on the frozen P2/P3 data."""

import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import scipy
import torch

from ..models.vit import EEGViTpl
from .ictal_evaluator import MANIFEST, N_REGIONS, REPO, load_dataset, sha256, write_results


TRAINING_COMMIT = "84d435c79f0859b649805423256d6e8008cefe20"
CHECKPOINT_SHA256 = "0385eca30a2a423639cea9ca5bf53993cf9996ffb3a76235eccfdcd1da186a69"
MODEL_CONFIG = {
    "num_sensor": 75,
    "num_source": N_REGIONS,
    "n_times": 500,
    "embed_dim": 256,
    "depth": 6,
    "num_heads": 8,
    "mlp_dim": 512,
    "dropout": 0.1,
    "mixer": "attention",
}


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deepsif-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Infer and score only frozen P2/data1")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output directory already exists: {args.out}")
    if sha256(args.checkpoint) != CHECKPOINT_SHA256:
        parser.error("checkpoint does not match the #4 validation-selected weights")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for this ViTESI run")

    dataset = load_dataset(args.deepsif_root, args.manifest)
    commit = _git("rev-parse", "HEAD")
    dirty = bool(_git("status", "--porcelain"))
    torch.set_float32_matmul_precision("highest")
    model = EEGViTpl(**MODEL_CONFIG, optimizer=None, criterion=None)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True), strict=True)
    model = model.eval().to("cuda")

    windows = list(dataset.windows.items())
    if args.smoke:
        windows = windows[:1]
    predictions = {}
    with torch.inference_mode():
        for key, eeg in windows:
            predictions[key] = model(torch.from_numpy(eeg[None]).to("cuda"))[0].cpu().numpy()
            print(f"Inferred {key[0]}/{key[1]}", flush=True)

    results = write_results(
        args.out,
        dataset,
        predictions,
        atlas_sha256=dataset.atlas_sha256,
        region_ids=np.arange(N_REGIONS),
        method="ViTESI",
        method_details={
            "training_commit": TRAINING_COMMIT,
            "checkpoint_selection": "validation_loss",
            "checkpoint_epoch_zero_based": 93,
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "model_config": MODEL_CONFIG,
            "evaluator_commit": commit,
            "evaluator_worktree_dirty": dirty,
            "device": torch.cuda.get_device_name(),
            "inference_dtype": "float32",
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        smoke=args.smoke,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
