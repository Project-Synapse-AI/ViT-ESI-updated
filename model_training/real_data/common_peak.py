"""Exploratory common-time simulation metrics for the 75-channel study (#44)."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from skimage.filters import threshold_otsu


def observed_peak(eeg):
    """Return the earliest maximum of spatial standard deviation, using EEG alone."""
    eeg = np.asarray(eeg)
    if eeg.ndim != 2 or eeg.shape[0] < 2 or not eeg.shape[1] or not np.isfinite(eeg).all():
        raise ValueError("Expected a finite channel-by-time EEG window")
    spread = np.std(eeg, axis=0)
    if not spread.max() > 0:
        raise ValueError("EEG has no spatial variation")
    return int(spread.argmax())


def score_peak_map(source_map, true_regions, distances_mm):
    """Score one cortical vector, using all labelled regions once per case.

    The caller selects the same EEG peak for every model. The spatial distance
    matrix uses source centres, with one row per atlas region. AP uses the
    stepwise precision-recall definition. Masks are secondary diagnostics.
    """
    magnitude = np.abs(np.asarray(source_map))
    if magnitude.ndim != 1 or not magnitude.size or not np.isfinite(magnitude).all():
        raise ValueError("Expected one finite regional vector")
    truth = np.unique(true_regions)
    if (not np.issubdtype(truth.dtype, np.integer) or not 0 < truth.size < magnitude.size
            or truth.min() < 0 or truth.max() >= magnitude.size):
        raise ValueError("Expected both positive and negative regions with zero-based IDs")
    if distances_mm.shape != (magnitude.size, magnitude.size):
        raise ValueError("Atlas size and distance matrix disagree")

    labels = np.zeros(magnitude.size, dtype=bool)
    labels[truth] = True
    energy = np.square(magnitude.astype(np.float64))
    total = energy.sum()
    active = np.empty(0, dtype=int)
    symmetric_mm = peak_mm = np.nan
    if magnitude.min() < magnitude.max():
        peak_mm = float(distances_mm[magnitude.argmax(), truth].min())
        active = np.flatnonzero(magnitude > threshold_otsu(magnitude, nbins=100))
    if active.size:
        pairs = distances_mm[np.ix_(active, truth)]
        symmetric_mm = float((pairs.min(axis=0).mean() + pairs.min(axis=1).mean()) / 2)
    hits = labels[active].sum()
    return {
        "auprc": average_precision_score(labels, magnitude),
        "auc": roc_auc_score(labels, magnitude),
        "energy_fraction": energy[labels].sum() / total if total else np.nan,
        "prevalence": labels.mean(),
        "active_regions": active.size,
        "map_precision": hits / active.size if active.size else np.nan,
        "map_recall": hits / truth.size,
        "map_f1": 2 * hits / (active.size + truth.size),
        "map_empty": int(not active.size),
        "map_symmetric_le_mm": symmetric_mm,
        "map_peak_distance_mm": peak_mm,
        "map_max_abs": float(magnitude.max()),
    }
