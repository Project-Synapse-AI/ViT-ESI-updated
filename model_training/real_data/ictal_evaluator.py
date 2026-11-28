"""Load and score the frozen exploratory P2/P3 inputs for any source estimator."""

import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import loadmat
from scipy.spatial import cKDTree


REPO = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).with_name("p2_p3_ictal_v1.json")
PREPROCESSING = "native_order_transpose_window_max_abs_fp32"
FRAME = "Patient-specific Curry space"
DATASET_ID = "deepsif-ictal-p2-p3-v1"
N_REGIONS = 994
WINDOW_SHAPE = (500, 75)
WINDOW_IDS = ("data1", "data2", "data3")
PATIENT_IDS = ("P2", "P3")


@dataclass(frozen=True)
class Patient:
    region_centroids_mm: np.ndarray
    resection_ids: np.ndarray
    resection_centroid_mm: np.ndarray


@dataclass(frozen=True)
class Dataset:
    manifest: dict
    manifest_sha256: str
    atlas_sha256: str
    leadfield: np.ndarray
    patients: dict
    windows: dict


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _load_pinned_mat(root, entry):
    path = root / entry["path"]
    _require(sha256(path) == entry["sha256"], f"SHA-256 mismatch: {path}")
    fields = entry["mat_fields"]
    mat = loadmat(path, variable_names=list(fields), verify_compressed_data_integrity=True)
    for key, shape in fields.items():
        _require(key in mat and mat[key].shape == tuple(shape), f"Unexpected shape/key: {path}:{key}")
    return mat


def coordinates_mm(positions, units):
    """Convert Cartesian coordinates before taking distances."""
    _require(units in ("m", "mm"), f"Unsupported spatial units: {units}")
    xyz = np.asarray(positions, dtype=np.float64)
    _require(xyz.shape[-1:] == (3,) and np.isfinite(xyz).all(), "Expected finite Cartesian coordinates")
    return xyz * 1000.0 if units == "m" else xyz


def _load_patient(root, files, patient_id, units):
    surface = _load_pinned_mat(root, files["surface"])
    reference = _load_pinned_mat(root, files["resection_reference"])
    xyz = coordinates_mm(surface["pos"], units)
    labels = surface["rm"].ravel()
    ref_ids = reference["resection_region"].ravel()
    full_ids = np.arange(N_REGIONS)
    _require(
        labels.dtype.kind in "iu" and np.array_equal(np.unique(labels), full_ids),
        f"{patient_id}: expected every zero-based atlas ID",
    )
    _require(
        ref_ids.dtype.kind in "iu" and ref_ids.size > 0
        and np.unique(ref_ids).size == ref_ids.size and np.isin(ref_ids, full_ids).all(),
        f"{patient_id}: invalid resection region IDs",
    )
    projected = coordinates_mm(reference["projected_resection"], units)
    _require(
        projected.size > 0 and np.all(cKDTree(xyz).query(projected)[0] == 0),
        f"{patient_id}: resection points do not match the patient mesh",
    )
    counts = np.bincount(labels, minlength=N_REGIONS)
    sums = np.column_stack([np.bincount(labels, weights=axis, minlength=N_REGIONS) for axis in xyz.T])
    centroids = sums / counts[:, None]
    return Patient(centroids, ref_ids, centroids[ref_ids].mean(axis=0))


def load_dataset(deepsif_root, manifest_path=MANIFEST, template_root=REPO):
    """Return normalized (channel, time) windows keyed by (patient, window ID)."""
    deepsif_root = Path(deepsif_root)
    template_root = Path(template_root)
    # Match the manifest's Git bytes on both Windows and Linux checkouts.
    raw_manifest = Path(manifest_path).read_bytes().replace(b"\r\n", b"\n")
    manifest = json.loads(raw_manifest)
    _require(
        manifest["schema_version"] == 1 and manifest["dataset_id"] == DATASET_ID
        and manifest["purpose"] == "exploratory_ictal_comparison"
        and manifest["table_5_6_replay_status"] == "unverified_original_inputs",
        "Expected the frozen exploratory P2/P3 manifest",
    )
    fmt = manifest["window_format"]
    _require(
        fmt["stored_axes"] == ["time", "channel"] and fmt["model_axes"] == ["channel", "time"]
        and fmt["stored_dtype"] == "float64" and fmt["sampling_hz"] == 500,
        "Unexpected EEG axes, dtype or sample rate",
    )
    coords = manifest["coordinate_protocol"]
    _require(
        coords["frame"] == FRAME and coords["units"] == "mm"
        and coords["region_id_base"] == 0 and coords["region_count"] == N_REGIONS,
        "Unexpected patient coordinate frame, units or atlas indexing",
    )

    files = {Path(entry["path"]).stem: entry for entry in manifest["template_inputs"]["files"]}
    montage = _load_pinned_mat(template_root, files["electrode_75"])["eloc75"]
    ordered_labels = [str(label.item()) for label in montage["labels"].ravel()]
    channels = manifest["channel_order"]
    _require(
        channels["status"] == "assumed_native_release_order"
        and ordered_labels == channels["labels_by_column"] and len(set(ordered_labels)) == 75,
        "Pinned template montage does not match the declared channel order",
    )
    leadfield = _load_pinned_mat(template_root, files["leadfield_75_20k"])["fwd"]
    _require(leadfield.shape == (75, N_REGIONS) and np.isfinite(leadfield).all(), "Invalid lead field")
    atlas = files["fs_cortex_20k_region_mapping"]
    atlas_ids = _load_pinned_mat(template_root, atlas)["rm"].ravel()
    _require(np.array_equal(np.unique(atlas_ids), np.arange(N_REGIONS)), "Invalid template atlas IDs")

    _require(set(manifest["patients"]) == set(PATIENT_IDS), "Expected P2 and P3")
    patients = {}
    windows = {}
    for pid in PATIENT_IDS:
        files = manifest["patients"][pid]
        patients[pid] = _load_patient(deepsif_root, files, pid, coords["units"])
        entries = files["windows"]
        _require(
            tuple(Path(entry["path"]).stem for entry in entries) == WINDOW_IDS,
            f"{pid}: unexpected window set or order",
        )
        for window_id, entry in zip(WINDOW_IDS, entries):
            eeg = _load_pinned_mat(deepsif_root, entry)["data"]
            _require(
                eeg.shape == WINDOW_SHAPE and eeg.dtype.name == fmt["stored_dtype"] and np.isfinite(eeg).all(),
                f"{pid}/{window_id}: unexpected or nonfinite EEG",
            )
            peak = np.max(np.abs(eeg))
            _require(peak > 0, f"{pid}/{window_id}: empty EEG")
            windows[pid, window_id] = np.ascontiguousarray(eeg.T / peak, dtype=np.float32)

    return Dataset(manifest, hashlib.sha256(raw_manifest).hexdigest(), atlas["sha256"], leadfield, patients, windows)


def score_predictions(dataset, predictions, *, atlas_sha256, region_ids, method, smoke=False):
    """Score arrays shaped (994 regions, 500 samples), keyed by (patient, window)."""
    _require(atlas_sha256 == dataset.atlas_sha256, "Prediction atlas does not match frozen template")
    ids = np.asarray(region_ids)
    _require(
        ids.dtype.kind in "iu" and np.array_equal(ids, np.arange(N_REGIONS)),
        "Prediction rows must be in contiguous zero-based atlas order",
    )
    expected = list(dataset.windows)
    if smoke:
        expected = expected[:1]
    _require(set(predictions) == set(expected), "Prediction keys do not match the required windows")
    rows = []
    for pid, window_id in expected:
        values = np.asarray(predictions[pid, window_id])
        _require(
            values.shape == (N_REGIONS, WINDOW_SHAPE[0])
            and values.dtype.kind in "fiu" and np.isfinite(values).all(),
            f"{pid}/{window_id}: expected finite source-by-time predictions",
        )
        values = values.astype(np.float64)
        # A shared positive divisor preserves RMS ranking and prevents squaring overflow.
        scale = np.max(np.abs(values))
        _require(scale > 0, f"{pid}/{window_id}: all-zero source prediction")
        strength = np.sqrt(np.mean(np.square(values / scale), axis=1))
        top = int(np.argmax(strength))
        patient = dataset.patients[pid]
        distance = float(np.linalg.norm(patient.region_centroids_mm[top] - patient.resection_centroid_mm))
        rows.append({
            "method": method,
            "patient": pid,
            "window": window_id,
            "peak_region_zero_based": top,
            "localization_error_mm": distance,
            "peak_in_resection": int(top in patient.resection_ids),
        })

    summaries = []
    for pid in dict.fromkeys(row["patient"] for row in rows):
        grouped = [row for row in rows if row["patient"] == pid]
        summaries.append({
            "method": method,
            "patient": pid,
            "windows": len(grouped),
            "mean_localization_error_mm": float(np.mean([row["localization_error_mm"] for row in grouped])),
            "peak_in_resection_count": sum(row["peak_in_resection"] for row in grouped),
        })
    return rows, summaries


def write_results(out, dataset, predictions, *, atlas_sha256, region_ids, method, method_details, smoke=False):
    """Publish both CSVs and provenance together to a new local output directory."""
    rows, summaries = score_predictions(
        dataset, predictions, atlas_sha256=atlas_sha256, region_ids=region_ids, method=method, smoke=smoke,
    )
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "artifacts"
        stage.mkdir()
        for name, records in (("per_window.csv", rows), ("per_patient.csv", summaries)):
            with (stage / name).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)

        record = {
            "dataset_id": DATASET_ID,
            "input_manifest_sha256": dataset.manifest_sha256,
            "data_source": dataset.manifest["source"],
            "atlas_sha256": dataset.atlas_sha256,
            "channel_order": dataset.manifest["channel_order"],
            "coordinate_protocol": dataset.manifest["coordinate_protocol"],
            "preprocessing": PREPROCESSING,
            "peak_selection": "maximum region RMS across all 500 samples; ties favor smallest zero-based ID",
            "table_5_6_replay_status": dataset.manifest["table_5_6_replay_status"],
            "scope": "single_real_window_smoke" if smoke else "exploratory_ictal_comparison",
            "method": method,
            "method_details": method_details,
            "csv_sha256": {path.name: sha256(path) for path in sorted(stage.glob("*.csv"))},
        }
        (stage / "run_manifest.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        stage.rename(out)
    return summaries
