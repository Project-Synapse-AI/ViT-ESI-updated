"""Frozen scoring protocol for simulated single, staggered and simultaneous sources (#44).

`score_case` returns one row per protocol. Labels choose the time only in the event rows.
Pair roles were corrected on 23 December 2026, after the 12-foci benchmark was seen and
before any M3 scoring. The computation is unchanged since 81d58d2.

eeg_peak          Primary for single sources and for simultaneous pairs (0 ms apart only). One
                  frame at the largest observed EEG spread, against the union of all patches.
eeg_peaks         Primary for staggered pairs (50 ms or more apart). Union of the maps at every
                  observed EEG peak at least half the largest, 50 ms apart. Uses EEG alone.
event_0.5         Companion for staggered pairs, shown beside eeg_peaks. Each source at its known
                  spike time, against every patch at or above 50% of its own peak then.
deepsif_corrected Secondary. DeepSIF's whole-window rule with the magnitude normalised before
                  the Otsu comparison, and a missed source counted as zero recall.

Every gap keeps its own row, and every row carries the patch size, because the model ranking
changes with it. Show precision, recall, their harmonic mean (map_f1) and the two-way distance
(map_symmetric_le_mm) together. eeg_peaks rows have no map_f1 column: compute it for each case,
before averaging, as 2 * map_recall * target_regions / (active_regions + target_regions).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from skimage.filters import threshold_otsu

from model_training.real_data.common_peak import observed_peak, score_peak_map

# Approved 23 December 2026. Samples are 2 ms.
ACTIVE_LEVEL = 0.5
PEAK_HEIGHT, PEAK_GAP = 0.5, 25
WINDOW_SAMPLES = 7


@dataclass(frozen=True, eq=False)
class Source:
    name: str
    patch: np.ndarray  # zero-based region IDs
    trace: np.ndarray  # simulated time course of the patch centre
    peak: int  # known spike sample


def otsu_regions(magnitude):
    if magnitude.max() <= magnitude.min():
        return np.empty(0, int)
    return np.flatnonzero(magnitude > threshold_otsu(magnitude, nbins=100))


def window_regions(magnitude):
    """Regions above one whole-window Otsu cutoff for more than seven samples."""
    if magnitude.max() <= magnitude.min():
        return np.empty(0, int)
    scaled = (magnitude - magnitude.min()) / magnitude.max()
    return np.flatnonzero((scaled > threshold_otsu(scaled, nbins=100)).sum(axis=1) > WINDOW_SAMPLES)


def eeg_peaks(eeg):
    """Samples of well-separated spatial spread peaks, using observed EEG alone."""
    observed_peak(eeg)  # validates the window
    spread = np.std(eeg, axis=0)
    # Padding lets a peak on the window edge count.
    return find_peaks(np.pad(spread, 1), height=PEAK_HEIGHT * spread.max(), distance=PEAK_GAP)[0] - 1


def recall(active, patch):
    return np.intersect1d(active, patch).size / patch.size


def check_sources(sources, shape):
    regions, samples = shape
    if not sources or len({s.name for s in sources}) != len(sources):
        raise ValueError("Expected at least one source, each with its own name")
    for s in sources:
        patch = np.asarray(s.patch)
        if (patch.ndim != 1 or not patch.size or not np.issubdtype(patch.dtype, np.integer)
                or patch.min() < 0 or patch.max() >= regions):
            raise ValueError(f"Source {s.name}: expected valid zero-based region IDs")
        if len(s.trace) != samples or not 0 <= s.peak < samples or not s.trace[s.peak]:
            raise ValueError(f"Source {s.name}: spike time and trace do not fit the window")
    together = np.concatenate([s.patch for s in sources])
    if np.unique(together).size != together.size:
        raise ValueError("Patches overlap or repeat regions, so regions cannot be assigned to one source")
    return together


def score_case(estimate, eeg, sources, distances_mm, active_levels=(ACTIVE_LEVEL,)):
    """Score one region-by-time estimate. Extra `active_levels` are sensitivity checks."""
    magnitude = np.abs(np.asarray(estimate))
    if magnitude.ndim != 2 or not np.isfinite(magnitude).all() or np.shape(eeg)[1:] != magnitude.shape[1:]:
        raise ValueError("Expected a finite region-by-time estimate matching the EEG window")
    together = check_sources(sources, magnitude.shape)
    union = np.unique(together)
    if distances_mm.shape != (len(magnitude),) * 2:
        raise ValueError("Atlas size and distance matrix disagree")
    peak = observed_peak(eeg)
    each = lambda active: {f"recall_{s.name}": recall(active, s.patch) for s in sources}
    pooled = dict(patch_regions=union.size / len(sources), target_regions=union.size)

    rows = [dict(protocol="eeg_peak", sample=peak, n_maps=1, **pooled,
                 **score_peak_map(magnitude[:, peak], union, distances_mm),
                 **each(otsu_regions(magnitude[:, peak])))]

    for level in active_levels:
        for s in sources:
            live = [o for o in sources if abs(o.trace[s.peak]) >= level * np.abs(o.trace).max()]
            # A source always counts at its own spike time, even if its trace is larger elsewhere.
            if s not in live:
                live.append(s)
            target = np.unique(np.concatenate([o.patch for o in live]))
            frame = magnitude[:, s.peak]
            rows.append(dict(protocol=f"event_{level}", sample=s.peak, n_maps=1, event=s.name, n_active=len(live),
                             patch_regions=s.patch.size, target_regions=target.size,
                             own_recall=recall(otsu_regions(frame), s.patch),
                             **score_peak_map(frame, target, distances_mm)))

    found = eeg_peaks(eeg)
    active = np.unique(np.concatenate([otsu_regions(magnitude[:, t]) for t in found]))
    hits = np.intersect1d(active, union).size
    row = dict(protocol="eeg_peaks", sample=peak, n_maps=len(found), **pooled, active_regions=active.size,
               map_precision=np.nan, map_recall=hits / union.size, map_empty=int(not active.size),
               map_symmetric_le_mm=np.nan, **each(active))
    if active.size:
        pairs = distances_mm[np.ix_(active, union)]
        row.update(map_precision=hits / active.size,
                   map_symmetric_le_mm=float((pairs.min(0).mean() + pairs.min(1).mean()) / 2))
    rows.append(row)

    active = window_regions(magnitude)
    owner = np.repeat(np.arange(len(sources)), [s.patch.size for s in sources])
    nearest = owner[np.argmin(distances_mm[np.ix_(together, active)], axis=0)] if active.size else np.empty(0, int)
    for k, s in enumerate(sources):
        mine = active[nearest == k]
        hits = np.intersect1d(mine, s.patch).size
        rows.append(dict(protocol="deepsif_corrected", sample=-1, n_maps=1, event=s.name,
                         patch_regions=s.patch.size, target_regions=s.patch.size,
                         active_regions=active.size, assigned_regions=mine.size, map_empty=int(not mine.size),
                         own_recall=hits / s.patch.size,
                         map_precision=hits / mine.size if mine.size else np.nan,
                         # DeepSIF's distance: predicted to nearest true region, one way only.
                         map_forward_le_mm=float(distances_mm[np.ix_(mine, s.patch)].min(1).mean())
                         if mine.size else np.nan))
    return rows


def average_events(rows, case_keys):
    """Average events within each case and protocol, so every case then counts once.

    Undefined precision and distance are left out of their means. `map_empty` keeps the
    share of empty maps visible, and an empty map has already scored zero recall.
    """
    return (pd.DataFrame(rows).groupby([*case_keys, "protocol"], sort=False)
            .mean(numeric_only=True).drop(columns="sample").reset_index())
