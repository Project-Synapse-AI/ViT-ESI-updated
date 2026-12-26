"""Secondary map measures agreed for simulated data in December 2026 (#42, #44). They carry no margin and no claim.

Every measure scores the absolute values of one map (one value per region) against the union of all true patches.

energy_fraction   Sum of squared values inside the truth / sum over all regions.
                  Chance is the truth's share of the cortical surface. A flat region map scores the truth's share
                  of regions instead, so both are given.
wasserstein_mm    Exact cost of moving the map, scaled to sum 1, onto a uniform distribution over the true regions.
                  Distances run along the cortex, see `region_graph`. Skill = 1 - cost / cost of a flat map, so
                  1 is perfect, 0 is no better than a flat map, and negative is worse.
peak_distance_mm  Straight line from the strongest region to the nearest true region, 0 if inside.
dispersion_mm     sqrt(sum(d^2 x^2) / sum(x^2)), with d the straight line from each region to the nearest true
                  region (0 inside) and x the map. The energy-weighted spread of activity away from the truth.

Permutation null: the map's values are scrambled over the regions and the truth stays in place. Scrambling the truth
would scatter it over the brain, which makes distance measures easy by chance.

Needs numpy and scipy only.
"""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components


def region_graph(neighbours, distances_mm):
    """Link lengths in mm between neighbouring regions, 0 where there is no link.

    `neighbours` is a true/false matrix from the published list `nbs` in fs_cortex_20k_region_mapping.mat, which patches
    are grown on too. `nbs` counts regions from 1. It is close to "touching on the mesh" but not the same: 427 of its
    3,258 links join regions two steps apart, and 146 touching pairs are missing. On test maps the choice moved the
    skill by .009 on average and .048 at most, so skill differences of a few hundredths should not be read as real.
    A link is as long as the straight line between the two region centres.
    The atlas never links the hemispheres, so every pair of regions that are each other's nearest region in the other
    hemisphere is linked too. Mass on the wrong side then has a finite cost, with no threshold to choose.
    """
    linked = np.asarray(neighbours, bool) | np.asarray(neighbours, bool).T
    np.fill_diagonal(linked, False)
    n, side = connected_components(csr_matrix(linked))
    if n != 2:
        raise ValueError(f"Expected two hemispheres, found {n} separate parts")
    a, b = np.flatnonzero(side == 0), np.flatnonzero(side == 1)
    across = distances_mm[np.ix_(a, b)]
    nearest_b, nearest_a = across.argmin(1), across.argmin(0)
    mutual = np.flatnonzero(nearest_a[nearest_b] == np.arange(len(a)))
    linked[a[mutual], b[nearest_b[mutual]]] = linked[b[nearest_b[mutual]], a[mutual]] = True
    return np.where(linked, distances_mm, 0.0)


def surface_share(positions, triangles, region_of, n_regions=994):
    """Each region's share of the cortical surface. A triangle is split equally over its three corners. Zero-based IDs."""
    p, q, r = (positions[triangles[:, k]] for k in range(3))
    area = np.linalg.norm(np.cross(q - p, r - p), axis=1) / 2
    total = np.zeros(n_regions)
    for k in range(3):
        np.add.at(total, region_of[triangles[:, k]], area / 3)
    return total / total.sum()


class Transport:
    """Exact transport on the region graph, solved as a minimum-cost flow over its links."""

    def __init__(self, graph):
        source, target = np.nonzero(graph)
        n, links = len(graph), np.arange(len(source))
        self.cost = graph[source, target]
        self.flow = coo_matrix((np.r_[np.ones(len(links)), -np.ones(len(links))],
                                (np.r_[source, target], np.r_[links, links])), shape=(n, len(links))).tocsc()

    def __call__(self, weights, truth):
        weights = np.abs(np.asarray(weights, np.float64))
        if not weights.sum() > 0:
            return np.nan
        surplus = weights / weights.sum()
        surplus[truth] -= 1 / len(truth)
        result = linprog(self.cost, A_eq=self.flow, b_eq=surplus, method="highs-ds",
                         options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10))
        if result.status != 0:
            raise RuntimeError(f"Transport was not solved: {result.message}")
        return float(result.fun)


def quick_measures(magnitude, truth, distances_mm, share):
    """Everything except transport."""
    x = np.abs(np.asarray(magnitude, np.float64))
    truth = np.unique(truth)
    energy, away = x ** 2, distances_mm[:, truth].min(1)
    total = energy.sum()
    flat = not x.max() > x.min()
    return dict(energy_fraction=energy[truth].sum() / total if total else np.nan,
                energy_chance_surface=share[truth].sum(), energy_chance_regions=len(truth) / len(x),
                peak_distance_mm=np.nan if flat else float(away[x.argmax()]),
                dispersion_mm=float(np.sqrt((away ** 2 * energy).sum() / total)) if total else np.nan)


def bootstrap(values, draws=10_000, seed=0):
    """Mean and 95% percentile interval over foci. `values` holds one number per focus."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    rng = np.random.default_rng(seed)
    means = np.concatenate([values[rng.integers(0, len(values), (500, len(values)))].mean(1) for _ in range(draws // 500)])
    low, high = np.percentile(means, [2.5, 97.5])
    return dict(n=len(values), mean=values.mean(), low=low, high=high)
