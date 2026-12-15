"""Score frozen EEG source estimates with DeepSIF 2022 and source recovery metrics."""
from hashlib import sha256
from pathlib import Path
import subprocess
from types import ModuleType

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from skimage.filters import threshold_otsu

DEEPSIF_RELEASE = "03ccfd7525dcd74248af7787e78c5c21f4fbf143"
DEEPSIF_SCORER_BLOB = "f07c40d7e41c6f028831695a8bad47187638b799"
PAD_REGION = 15213
MIN_SAMPLES = 8


def load_deepsif_scorer(root: Path):
    """Load the unchanged scorer from the same release snapshot as the network."""
    path = f"{DEEPSIF_RELEASE}:utils.py"
    source = subprocess.check_output(["git", "show", path], cwd=root)
    blob = subprocess.check_output(
        ["git", "hash-object", "--stdin"], input=source, cwd=root, text=False,
    ).decode().strip()
    if blob != DEEPSIF_SCORER_BLOB:
        raise ValueError("Unexpected DeepSIF scorer source")
    module = ModuleType("pinned_deepsif_scorer")
    exec(compile(source, path, "exec"), module.__dict__)
    return module.get_otsu_regions, sha256(source).hexdigest()


def cortical_adjacency(neighbors):
    """Build the symmetric cortical graph from zero-based atlas neighbor IDs."""
    rows, cols = np.where(neighbors >= 0)
    ids = neighbors[rows, cols].astype(int)
    if np.any(ids >= len(neighbors)) or not np.array_equal(ids, neighbors[rows, cols]):
        raise ValueError("Invalid atlas neighbor IDs")
    graph = csr_matrix((np.ones(len(rows), dtype=bool), (rows, ids)),
                       shape=(len(neighbors), len(neighbors)))
    return graph.maximum(graph.T)


def released_regions(prediction, patches, upstream):
    # The upstream Otsu normalization divides by the maximum magnitude.
    if not np.any(prediction):
        return np.empty(0, dtype=int)
    labels = np.full((1, len(patches), max(map(len, patches))), PAD_REGION, dtype=int)
    for i, patch in enumerate(patches):
        labels[0, i, :len(patch)] = patch
    return upstream(prediction.T[None], labels)["all_regions"][0]


def magnitude_regions(prediction):
    magnitude = np.abs(prediction)
    low, high = magnitude.min(), magnitude.max()
    if high == low:
        return np.empty(0, dtype=int)
    magnitude = (magnitude - low) / (high - low)
    threshold = threshold_otsu(magnitude, nbins=100)
    return np.flatnonzero((magnitude > threshold).sum(axis=1) >= MIN_SAMPLES)


def overlap_metrics(active, truth, distances):
    overlap = np.intersect1d(active, truth).size
    if not active.size:
        return {"precision": None, "recall": 0.0, "le_mm": None, "bidirectional_le_mm": None}
    restricted = distances[np.ix_(active, truth)]
    forward = float(restricted.min(axis=1).mean())
    reverse = float(restricted.min(axis=0).mean())
    return {"precision": overlap / active.size, "recall": overlap / truth.size,
            "le_mm": forward, "bidirectional_le_mm": (forward + reverse) / 2}


def match_sources(components, truth, min_iou):
    """Maximize the number of one-to-one patch matches above the fixed IoU."""
    if not components:
        return 0
    iou = np.array([[len(p & t) / len(p | t) for t in truth] for p in components])
    qualifies = iou >= min_iou
    # Maximize qualifying matches so a component can contribute at most one hit.
    rows, cols = linear_sum_assignment(qualifies.astype(float), maximize=True)
    return int(qualifies[rows, cols].sum())


def score_prediction(prediction, true_patches, distances, adjacency, min_iou, upstream):
    prediction = np.asarray(prediction)
    n_regions = len(distances)
    if prediction.ndim != 2 or prediction.shape[0] != n_regions or not np.isfinite(prediction).all():
        raise ValueError("Expected a finite region-by-time estimate on the common atlas")
    if not 0 < min_iou <= 1 or not true_patches:
        raise ValueError("Expected labelled patches and an IoU cutoff in (0, 1]")
    patches = [np.unique(patch) for patch in true_patches]
    truth = np.unique(np.concatenate(patches))
    if (not all(patch.size and np.issubdtype(patch.dtype, np.integer) for patch in patches)
            or truth.size != sum(map(len, patches)) or truth.min() < 0 or truth.max() >= n_regions):
        raise ValueError("Expected nonempty, disjoint true patches with valid zero-based IDs")

    old_active = released_regions(prediction, patches, upstream)
    reference = overlap_metrics(old_active, truth, distances)

    active = magnitude_regions(prediction)
    components = []
    if active.size:
        count, membership = connected_components(adjacency[active][:, active], directed=False)
        components = [set() for _ in range(count)]
        for region, component in zip(active.tolist(), membership.tolist(), strict=True):
            components[component].add(region)
    found = match_sources(components, [set(patch.tolist()) for patch in patches], min_iou)
    common = overlap_metrics(active, truth, distances)
    return {
        "n_true_sources": len(patches),
        "n_recovered_sources": found,
        "all_sources_recovered": int(found == len(patches)),
        "n_predicted_components": len(components),
        "bidirectional_le_mm": common["bidirectional_le_mm"],
        "magnitude_empty": int(not active.size),
        "deepsif_2022_le_mm": reference["le_mm"],
        "deepsif_2022_precision": reference["precision"],
        "deepsif_2022_recall": reference["recall"],
        "deepsif_2022_empty": int(not old_active.size),
        "magnitude_active_regions": active.tolist(),
        "deepsif_2022_active_regions": old_active.tolist(),
    }
