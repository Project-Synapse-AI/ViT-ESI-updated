"""Prepare fixed sLORETA and score matched DeepSIF on the frozen P2/P3 windows."""

import argparse
from hashlib import sha256 as hash_bytes
import json
from pathlib import Path
import re
import subprocess
from types import ModuleType

import numpy as np
from scipy.linalg import helmert, solve

from .ictal_evaluator import N_REGIONS, REPO, load_dataset, sha256, write_results


LAMBDA2 = 0.04
PUBLISHED_WEIGHTS_SHA256 = "569c04fd42567e29e141db9ffdbc1a8e8b7fce2116674a53393b90b1133b00a1"
PUBLISHED_CODE_BLOB = "34dd01f73fe095d843607d9cab7004b6e6882532"


def sloreta_operator(leadfield):
    """Fixed-orientation standardized minimum norm in the average-reference subspace."""
    gain = np.asarray(leadfield, dtype=np.float64)
    if gain.shape != (75, N_REGIONS) or not np.isfinite(gain).all():
        raise ValueError("Expected the finite 75 by 994 fixed-orientation lead field")
    reference = helmert(gain.shape[0], full=False)
    projected = reference @ gain
    rank = reference.shape[0]
    energy = np.sum(projected * projected)
    if energy <= 0:
        raise ValueError("Lead field has no average-referenced signal")
    # With identity noise covariance, scale the uniform source prior so
    # the referenced gain covariance has trace equal to the sensor rank.
    normalized = projected * np.sqrt(rank / energy)
    inverse = solve(normalized @ normalized.T + LAMBDA2 * np.eye(rank), normalized, assume_a="pos").T
    resolution_diag = np.einsum("ij,ji->i", inverse, normalized)
    if np.any(resolution_diag <= 0):
        raise ValueError("Nonpositive resolution variance")
    return (inverse / np.sqrt(resolution_diag[:, None])) @ reference


def verify_sloreta(gain, operator):
    """Check the matrix against an SVD calculation and noiseless sources."""
    referenced = gain - gain.mean(axis=0)
    scale = np.sqrt((gain.shape[0] - 1) / np.sum(referenced ** 2))
    u, singular, vh = np.linalg.svd(referenced * scale, full_matrices=False)
    filters = singular / (singular ** 2 + LAMBDA2)
    minimum_norm = (vh.T * filters) @ u.T
    diagonal = np.sum(vh.T ** 2 * (singular * filters), axis=1)
    reference = minimum_norm / np.sqrt(diagonal[:, None])
    np.testing.assert_allclose(operator, reference, atol=1e-11, rtol=1e-9)
    np.testing.assert_allclose(operator.sum(axis=1), 0.0, atol=1e-11)
    ids = np.array([0, 248, 497, 745, 993])
    np.testing.assert_array_equal(np.argmax(np.abs(operator @ gain[:, ids]), axis=0), ids)
    return {"reference": "independent SVD", "max_operator_error": float(np.max(np.abs(operator - reference))),
            "verified_noiseless_source_ids": ids.tolist()}


def matched_predictions(dataset, checkpoint, expected_sha256):
    import torch
    from ..models.deepsif import DeepSIFpl

    actual = sha256(checkpoint)
    if actual != expected_sha256:
        raise ValueError(f"Matched checkpoint SHA-256 mismatch: {actual}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for matched DeepSIF")
    model = DeepSIFpl(num_sensor=75, num_source=N_REGIONS, temporal_input_size=500, rnn_layer=3)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    torch.set_float32_matmul_precision("highest")
    model.eval().to("cuda")
    with torch.inference_mode():
        predictions = {key: model(torch.from_numpy(eeg[None]).to("cuda"))[0].cpu().numpy()
                       for key, eeg in dataset.windows.items()}
    return predictions, {"checkpoint_sha256": actual, "checkpoint_selection": "validation_loss",
                         "torch": torch.__version__, "device": torch.cuda.get_device_name(),
                         "inference_precision": "FP32", "architecture": "fork DeepSIFpl, 3 LSTM layers"}


def load_published_deepsif(root, manifest, atlas_sha256):
    """Load the pinned original 75-channel DeepSIF for the audited montage."""
    import torch

    source = manifest["source"]["commit"]
    checkpoint = root / "model_weights/model_weights.pt"
    if sha256(checkpoint) != PUBLISHED_WEIGHTS_SHA256:
        raise ValueError("Published 75-channel checkpoint SHA-256 mismatch")
    if sha256(root / "anatomy/fs_cortex_20k_region_mapping.mat") != atlas_sha256:
        raise ValueError("Published atlas does not match the frozen template")
    gain_hash = next(entry["sha256"] for entry in manifest["template_inputs"]["files"]
                     if entry["path"] == "anatomy/leadfield_75_20k.mat")
    if sha256(root / "anatomy/leadfield_75_20k.mat") != gain_hash:
        raise ValueError("Published lead field does not match the frozen sensor and source ordering")
    readme = subprocess.check_output(["git", "show", f"{source}:model_weights/README.md"], cwd=root, text=True)
    order = re.search(r"75 channels \(`model_weights\.pt`\):\s*([^\r\n]+)", readme)
    if order is None or order[1].split(", ") != manifest["channel_order"]["labels_by_column"]:
        raise ValueError("Published electrode labels do not match the declared montage")

    module_path = f"{source}:network.py"
    canonical = subprocess.check_output(["git", "show", module_path], cwd=root)
    blob = subprocess.check_output(["git", "hash-object", "--stdin"], input=canonical, cwd=root).decode().strip()
    if blob != PUBLISHED_CODE_BLOB:
        raise ValueError("Unexpected DeepSIF implementation")
    original = ModuleType("pinned_deepsif_network")
    exec(compile(canonical, module_path, "exec"), original.__dict__)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for published DeepSIF")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    torch.set_float32_matmul_precision("highest")
    # The 75-channel training entry point at the weight release uses the
    # post-ELU spatial output documented in the 2022 architecture.
    model = original.TemporalInverseNet(
        num_sensor=75, num_source=N_REGIONS, rnn_layer=3, temporal_input_size=500,
        spatial_output="value_activation", spatial_activation="ELU", temporal_activation="ELU",
    )
    model.load_state_dict(weights, strict=True)
    return model.eval().to("cuda")


def published_predictions(dataset, root):
    import torch

    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if source != dataset.manifest["source"]["commit"]:
        raise ValueError("Use the pinned DeepSIF release checkout")
    model = load_published_deepsif(root, dataset.manifest, dataset.atlas_sha256)
    gain_hash = next(entry["sha256"] for entry in dataset.manifest["template_inputs"]["files"]
                     if entry["path"] == "anatomy/leadfield_75_20k.mat")
    with torch.inference_mode():
        predictions = {
            key: model(torch.from_numpy(eeg.T.copy()[None]).to("cuda"))["last"][0].T.cpu().numpy()
            for key, eeg in dataset.windows.items()
        }
    return predictions, {
        "checkpoint_sha256": PUBLISHED_WEIGHTS_SHA256, "source_commit": source, "leadfield_sha256": gain_hash,
        "weight_release_commit": "c40fc8425cf301627f048f16ddd178b11d728cec",
        "architecture": "original 75-channel training entry point, ELU value_activation, 3 LSTM layers",
        "release_readme_discrepancy": "Generic example refers to unavailable MLPSpatialFilter2 and pre-ELU value",
        "torch": torch.__version__, "device": torch.cuda.get_device_name(), "inference_precision": "FP32",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("sloreta", "matched-deepsif", "published-deepsif"), required=True)
    parser.add_argument("--deepsif-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-sha256")
    args = parser.parse_args()
    if args.method == "matched-deepsif" and not (args.checkpoint and args.checkpoint_sha256):
        parser.error("matched DeepSIF requires the checkpoint and its recorded SHA-256")
    dataset = load_dataset(args.deepsif_root)
    if args.method == "sloreta":
        operator = sloreta_operator(dataset.leadfield)
        checks = verify_sloreta(dataset.leadfield, operator)
        predictions = {key: operator @ eeg for key, eeg in dataset.windows.items()}
        details = {
            "lambda2": LAMBDA2,
            "reference": "average-reference EEG and gain, identity covariance in the 74-dimensional subspace",
            "source_prior": "fixed orientation, uniform prior scaled to the referenced sensor rank",
            "standardization": "square root of minimum-norm resolution diagonal",
            "leadfield_sha256": next(f["sha256"] for f in dataset.manifest["template_inputs"]["files"]
                                     if Path(f["path"]).stem == "leadfield_75_20k"),
            "operator_sha256": hash_bytes(operator.astype("<f8").tobytes()).hexdigest(),
            "verification": checks,
        }
    elif args.method == "matched-deepsif":
        predictions, details = matched_predictions(dataset, args.checkpoint, args.checkpoint_sha256)
    else:
        predictions, details = published_predictions(dataset, args.deepsif_root.resolve())
    details["evaluator_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    rows = write_results(args.out, dataset, predictions, atlas_sha256=dataset.atlas_sha256,
                         region_ids=np.arange(N_REGIONS), method=args.method, method_details=details)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
