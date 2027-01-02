"""python -m unittest model_training.real_data.test_agreed_measures"""
import unittest

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import shortest_path

from model_training.real_data.agreed_measures import Transport, bootstrap, quick_measures, region_graph, surface_share

rng = np.random.default_rng(1)
SIDE = 12
POSITION = np.concatenate([rng.uniform([0, 0, 0], [30, 60, 30], (SIDE, 3)), rng.uniform([35, 0, 0], [65, 60, 30], (SIDE, 3))])
DISTANCE = np.linalg.norm(POSITION[:, None] - POSITION[None], axis=-1)


def neighbours():
    """A chain in each hemisphere plus a few extra borders."""
    linked = np.zeros((2 * SIDE,) * 2, bool)
    for start in (0, SIDE):
        for i in range(SIDE - 1):
            linked[start + i, start + i + 1] = True
        linked[start, start + 5] = linked[start + 3, start + 9] = True
    return linked


def dense(cost, x, y):
    """Textbook transport between every pair of regions, as an independent answer."""
    n = len(x)
    i, j = np.divmod(np.arange(n * n), n)
    a = coo_matrix((np.ones(2 * n * n), (np.r_[i, n + j], np.tile(np.arange(n * n), 2))), shape=(2 * n, n * n))
    return linprog(cost.ravel(), A_eq=a.tocsr(), b_eq=np.r_[x, y], method="highs",
                   options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)).fun


class AgreedMeasuresTest(unittest.TestCase):
    def setUp(self):
        self.graph = region_graph(neighbours(), DISTANCE)
        self.along = shortest_path(csr_matrix(self.graph), directed=False)
        self.move = Transport(self.graph)

    def test_graph(self):
        self.assertTrue(np.isfinite(self.along).all())
        np.testing.assert_array_equal(self.graph, self.graph.T)
        self.assertTrue((self.along >= DISTANCE - 1e-9).all())
        for i, j in np.argwhere(self.graph[:SIDE, SIDE:]):
            self.assertEqual(DISTANCE[i, SIDE:].argmin(), j)
            self.assertEqual(DISTANCE[:SIDE, SIDE + j].argmin(), i)

    def test_transport_matches_dense_solver(self):
        for truth in ([3], [2, 3, 4], [1, 2, 18, 19], [20, 21]):  # one patch, two patches, other hemisphere
            for power in (1, 6):
                x = rng.random(2 * SIDE) ** power
                y = np.zeros(2 * SIDE)
                y[truth] = 1 / len(truth)
                self.assertAlmostEqual(self.move(x, truth), dense(self.along, x / x.sum(), y), places=8)

    def test_transport_known_answers(self):
        point = np.zeros(2 * SIDE)
        point[4] = 7
        self.assertAlmostEqual(self.move(point, [20]), self.along[4, 20], places=9)
        self.assertAlmostEqual(self.move(point, [4]), 0, places=12)
        self.assertTrue(np.isnan(self.move(np.zeros(2 * SIDE), [4])))

    def test_quick_measures(self):
        share = np.full(2 * SIDE, 1 / (2 * SIDE))
        x = np.zeros(2 * SIDE)
        x[2], x[10] = 3, 4
        got = quick_measures(x, [2, 3], DISTANCE, share)
        away = DISTANCE[10, [2, 3]].min()
        self.assertAlmostEqual(got["energy_fraction"], 9 / 25)
        self.assertAlmostEqual(got["energy_chance_regions"], 2 / 24)
        self.assertAlmostEqual(got["peak_distance_mm"], away)
        self.assertAlmostEqual(got["dispersion_mm"], np.sqrt(16 * away ** 2 / 25))
        x[2] = 9
        self.assertEqual(quick_measures(x, [2, 3], DISTANCE, share)["peak_distance_mm"], 0)
        self.assertAlmostEqual(quick_measures(np.ones(24), [2, 3], DISTANCE, share)["energy_fraction"], 2 / 24)

    def test_sign_is_ignored(self):
        x, share = rng.normal(size=24), np.full(24, 1 / 24)
        self.assertEqual(quick_measures(x, [2, 3], DISTANCE, share), quick_measures(-x, [2, 3], DISTANCE, share))
        self.assertAlmostEqual(self.move(x, [2, 3]), self.move(np.abs(x), [2, 3]), places=9)

    def test_scrambling_the_map_equals_scrambling_the_truth_for_energy(self):
        order, x, share = rng.permutation(24), rng.random(24), np.full(24, 1 / 24)
        truth = np.array([5, 6, 7])
        self.assertAlmostEqual(quick_measures(x[order], truth, DISTANCE, share)["energy_fraction"],
                               quick_measures(x, order[truth], DISTANCE, share)["energy_fraction"])

    def test_surface_share(self):
        p = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0.0]])
        got = surface_share(p, np.array([[0, 1, 2], [1, 3, 2]]), np.array([0, 0, 1, 1]), 2)
        np.testing.assert_allclose(got, [0.5, 0.5])

    def test_bootstrap(self):
        x = rng.normal(2, 1, 200)
        got = bootstrap(np.r_[x, np.nan])
        self.assertEqual(got["n"], 200)
        half = 1.96 * x.std(ddof=1) / 200 ** 0.5
        np.testing.assert_allclose([got["low"], got["high"]], [x.mean() - half, x.mean() + half], atol=0.02)


if __name__ == "__main__":
    unittest.main()
