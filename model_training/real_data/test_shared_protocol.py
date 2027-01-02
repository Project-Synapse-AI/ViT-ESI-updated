"""Known-answer checks for the shared scoring protocol."""
import unittest

import numpy as np
import pandas as pd

from model_training.real_data.shared_protocol import Source, average_events, eeg_peaks, score_case, window_regions

REGIONS, SAMPLES = 20, 200
DISTANCES = np.abs(np.subtract.outer(np.arange(REGIONS), np.arange(REGIONS))) * 10.0
LEFT, RIGHT = np.array([2, 3]), np.array([15, 16, 17])


def pulse(peak, height=1.0):
    return height * np.exp(-((np.arange(SAMPLES) - peak) / 5) ** 2 / 2)


def case(first, second, found=(True, True), heights=(1.0, 0.8)):
    """Two patches seen by two opposite electrode pairs, with a perfect estimate of the found ones."""
    traces = pulse(first, heights[0]), pulse(second, heights[1])
    sources = [Source("a", LEFT, traces[0], first), Source("b", RIGHT, traces[1], second)]
    eeg = np.stack([traces[0], -traces[0], traces[1], -traces[1]])
    estimate = np.zeros((REGIONS, SAMPLES))
    for s, keep in zip(sources, found):
        if keep:
            estimate[s.patch] = s.trace
    return estimate, eeg, sources


def table(*args, **kwargs):
    return pd.DataFrame(score_case(*args, DISTANCES, **kwargs))


class SharedProtocolTests(unittest.TestCase):
    def test_staggered_sources_need_event_scoring(self):
        rows = table(*case(50, 150)).set_index("protocol")
        self.assertEqual(rows.loc["eeg_peak", "recall_a"], 1)
        self.assertEqual(rows.loc["eeg_peak", "recall_b"], 0)
        self.assertEqual(rows.loc["event_0.5", "own_recall"].tolist(), [1, 1])
        self.assertEqual(rows.loc["event_0.5", "map_precision"].tolist(), [1, 1])
        self.assertEqual(rows.loc["event_0.5", "n_active"].tolist(), [1, 1])
        self.assertEqual(rows.loc["eeg_peaks", ["n_maps", "map_recall", "map_precision"]].tolist(), [2, 1, 1])

    def test_simultaneous_sources_share_one_target(self):
        rows = table(*case(100, 100)).set_index("protocol")
        self.assertEqual(rows.loc["eeg_peak", "map_recall"], 1)
        self.assertEqual(rows.loc["event_0.5", "n_active"].tolist(), [2, 2])
        self.assertEqual(rows.loc["event_0.5", "target_regions"].tolist(), [5, 5])

    def test_missed_source_counts_as_zero_recall(self):
        rows = table(*case(50, 150, found=(True, False)))
        window = rows[rows.protocol == "deepsif_corrected"].set_index("event")
        self.assertEqual(window.own_recall.to_dict(), {"a": 1, "b": 0})
        self.assertEqual(window.map_empty.to_dict(), {"a": 0, "b": 1})
        self.assertTrue(np.isnan(window.map_precision["b"]))
        mean = average_events(rows.assign(sample_id=0), ["sample_id"]).set_index("protocol")
        self.assertEqual(mean.own_recall["deepsif_corrected"], 0.5)
        self.assertEqual(mean.own_recall["event_0.5"], 0.5)

    def test_silent_estimate_scores_zero_without_failing(self):
        rows = table(*case(50, 150, found=(False, False)))
        self.assertEqual(rows.own_recall.dropna().tolist(), [0] * 4)
        self.assertEqual(rows.map_recall.dropna().tolist(), [0] * 4)
        self.assertTrue((rows.map_empty == 1).all() and rows.map_precision.isna().all())

    def test_output_units_and_polarity_do_not_matter(self):
        estimate, eeg, sources = case(50, 150)
        estimate = estimate + 0.3 * np.random.RandomState(0).rand(*estimate.shape)
        expected = table(estimate, eeg, sources).drop(columns="map_max_abs")
        for factor in (-1, 1000, 1e-3):
            actual = table(factor * estimate, eeg, sources).drop(columns="map_max_abs")
            pd.testing.assert_frame_equal(expected, actual)

    def test_window_rule_needs_more_than_seven_samples(self):
        magnitude = np.zeros((2, 30))
        magnitude[0, :8] = magnitude[1, :7] = 1
        self.assertEqual(window_regions(magnitude).tolist(), [0])

    def test_window_regions_go_to_the_nearest_patch(self):
        estimate, eeg, sources = case(50, 150)
        estimate[13] = pulse(150)  # false positive beside the second patch
        window = table(estimate, eeg, sources).query("protocol == 'deepsif_corrected'").set_index("event")
        self.assertEqual(window.assigned_regions.to_dict(), {"a": 2, "b": 4})
        self.assertEqual(window.map_precision.to_dict(), {"a": 1, "b": 0.75})
        self.assertEqual(window.map_forward_le_mm.to_dict(), {"a": 0, "b": 5})

    def test_eeg_peaks_respect_height_and_gap(self):
        eeg = lambda *parts: np.outer([1, -1], sum(parts))
        self.assertEqual(eeg_peaks(eeg(pulse(50), pulse(150, 0.6))).tolist(), [50, 150])
        self.assertEqual(eeg_peaks(eeg(pulse(50), pulse(150, 0.4))).tolist(), [50])
        self.assertEqual(eeg_peaks(eeg(pulse(50), pulse(70, 0.9))).tolist(), [50])

    def test_case_with_more_events_does_not_weigh_more(self):
        rows = [dict(id=0, protocol="event_0.5", sample=1, own_recall=1.0)]
        rows += [dict(id=1, protocol="event_0.5", sample=t, own_recall=r) for t, r in ((1, 0.0), (2, 0.5), (3, 0.1))]
        self.assertAlmostEqual(average_events(rows, ["id"]).own_recall.mean(), 0.6)

    def test_patch_size_is_always_reported(self):
        rows = table(*case(50, 150))
        self.assertFalse(rows[["patch_regions", "target_regions"]].isna().any().any())
        self.assertEqual(rows.query("protocol == 'event_0.5'").patch_regions.tolist(), [2, 3])

    def test_bad_labels_are_rejected(self):
        estimate, eeg, (a, b) = case(50, 150)
        overlapping = Source("b", np.array([3, 4]), b.trace, b.peak)
        outside = Source("b", np.array([REGIONS]), b.trace, b.peak)
        for sources in ([], [a, a], [a, overlapping], [a, outside], [Source("a", LEFT, a.trace, SAMPLES)]):
            with self.assertRaises(ValueError):
                score_case(estimate, eeg, sources, DISTANCES)


if __name__ == "__main__":
    unittest.main()
