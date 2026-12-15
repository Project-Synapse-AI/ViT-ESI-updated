"""Known-mask edge cases for interictal scoring."""
import unittest

import numpy as np

from model_training.real_data.interictal_scoring import (
    cortical_adjacency, magnitude_regions, match_sources, overlap_metrics,
)


class InterictalScoringTests(unittest.TestCase):
    def test_only_one_source_recovered(self):
        coords = np.array([0, 60])
        distances = abs(coords[:, None] - coords)
        metrics = overlap_metrics(np.array([0]), np.array([0, 1]), distances)
        self.assertEqual(metrics["le_mm"], 0)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertEqual(metrics["bidirectional_le_mm"], 15)

    def test_distant_false_positive_counts_in_distance(self):
        coords = np.array([0, 60, 80])
        distances = abs(coords[:, None] - coords)
        metrics = overlap_metrics(np.arange(3), np.array([0, 1]), distances)
        self.assertAlmostEqual(metrics["le_mm"], 20 / 3)
        self.assertAlmostEqual(metrics["bidirectional_le_mm"], 10 / 3)

    def test_empty_prediction_is_a_miss(self):
        metrics = overlap_metrics(np.array([], dtype=int), np.array([0, 1]), np.zeros((2, 2)))
        self.assertIsNone(metrics["le_mm"])
        self.assertIsNone(metrics["bidirectional_le_mm"])
        self.assertEqual(metrics["recall"], 0)
        self.assertEqual(match_sources([], [{0}, {1}], 0.1), 0)

    def test_component_can_match_only_one_source(self):
        self.assertEqual(match_sources([{0, 1}], [{0}, {1}], 0.1), 1)
        self.assertEqual(match_sources([{0}, {1}], [{0}, {1}], 0.1), 2)
        self.assertEqual(match_sources([{2}], [{0}, {1}], 0.1), 0)

    def test_magnitude_is_polarity_invariant_and_requires_eight_samples(self):
        prediction = np.zeros((2, 16))
        prediction[0, :8] = -1
        prediction[1, :7] = 1
        np.testing.assert_array_equal(magnitude_regions(prediction), [0])
        np.testing.assert_array_equal(magnitude_regions(-prediction), [0])

    def test_atlas_adjacency_is_undirected(self):
        graph = cortical_adjacency(np.array([[1], [-2]]))
        np.testing.assert_array_equal(graph.toarray(), [[False, True], [True, False]])


if __name__ == "__main__":
    unittest.main()
