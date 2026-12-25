"""Clustering of mixed data, and a test of whether the clusters are there at all.

Every clustering algorithm returns clusters, whether the data have any or not. The helpers
here compare what ``k`` clusters explain in the data with what they explain in reference
data that have the same columns but, by construction, no groups. The idea is that of the gap
statistic (Tibshirani, Walther and Hastie, 2001), with references that keep the real,
partly categorical distribution of every column.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

Floats = NDArray[np.float64]
Labels = NDArray[np.int64]
Draw = Callable[[np.random.Generator], pd.DataFrame]

K_MEDOIDS, WARD, K_MEANS = "k-medoids", "Ward", "k-means"


def gower(frame: pd.DataFrame, numeric: Sequence[str], categorical: Sequence[str]) -> Floats:
    """Gower distance between all pairs of rows, from 0 (identical) to 1.

    A numeric column contributes the difference divided by the column's range, a categorical
    one 0 if the values are equal and 1 if not; the distance is the mean over the columns.
    """
    total = np.zeros((len(frame), len(frame)))
    for column in numeric:
        values = frame[column].to_numpy(dtype=float)
        spread = np.ptp(values)
        if spread > 0:
            total += np.abs(values[:, None] - values[None, :]) / spread
    for column in categorical:
        codes = pd.factorize(frame[column])[0]
        total += codes[:, None] != codes[None, :]
    return total / (len(numeric) + len(categorical))


def encode(frame: pd.DataFrame, numeric: Sequence[str], categorical: Sequence[str]) -> Floats:
    """Numbers for k-means in which a numeric and a categorical column weigh alike.

    Numeric columns are standardised. A categorical column becomes one centred 0/1 column per
    category, divided by the square root of the category's share, as in factor analysis of
    mixed data (FAMD).
    """
    blocks = []
    for column in numeric:
        values = frame[column].to_numpy(dtype=float)
        spread = values.std()
        blocks.append(((values - values.mean()) / (spread if spread > 0 else 1.0))[:, None])
    for column in categorical:
        indicator = pd.get_dummies(frame[column]).to_numpy(dtype=float)
        share = indicator.mean(axis=0)
        blocks.append((indicator - share) / np.sqrt(share))
    return np.hstack(blocks)


def k_medoids(distances: Floats, k: int) -> Labels:
    """Partition around medoids (PAM) from a distance matrix; returns a label per row.

    Starts from greedily chosen medoids and swaps a medoid for another row as long as that
    lowers the summed distance of the rows to their nearest medoid. It has no random start,
    and like k-means it can stop slightly short of the best solution.
    """
    n = len(distances)
    if not 1 <= k <= n:
        raise ValueError("k must be between 1 and the number of rows")
    medoids = [int(distances.sum(axis=0).argmin())]
    while len(medoids) < k:
        nearest = distances[:, medoids].min(axis=1)
        gain = np.maximum(nearest[:, None] - distances, 0).sum(axis=0)
        gain[medoids] = -1
        medoids.append(int(gain.argmax()))
    cost = distances[:, medoids].min(axis=1).sum()
    while True:
        best_cost, best_medoids = cost, medoids
        for position in range(k):
            others = medoids[:position] + medoids[position + 1 :]
            rest = distances[:, others].min(axis=1) if others else np.full(n, np.inf)
            costs = np.minimum(rest[:, None], distances).sum(axis=0)
            candidate = int(costs.argmin())
            if costs[candidate] < best_cost - 1e-9:
                best_cost, best_medoids = costs[candidate], [*others, candidate]
        if best_medoids is medoids:
            break
        cost, medoids = best_cost, best_medoids
    return np.asarray(distances[:, sorted(medoids)].argmin(axis=1), dtype=np.int64)


def _around_medoids(distances: Floats, labels: Labels) -> float:
    total = 0.0
    for label in np.unique(labels):
        member = labels == label
        total += float(distances[np.ix_(member, member)].sum(axis=0).min())
    return total


def _around_means(points: Floats, labels: Labels) -> float:
    total = 0.0
    for label in np.unique(labels):
        member = points[labels == label]
        total += float(((member - member.mean(axis=0)) ** 2).sum())
    return total


def explained(
    frame: pd.DataFrame,
    numeric: Sequence[str],
    categorical: Sequence[str],
    algorithm: str,
    ks: Sequence[int],
) -> Floats:
    """Share of the dispersion that ``k`` clusters explain, for every ``k`` in ``ks``.

    0 with a single cluster, 1 when every row sits on the centre of its cluster. For
    k-medoids the dispersion is the summed Gower distance to the medoid; for k-means and
    hierarchical clustering (Ward) it is the summed squared distance to the mean of the
    encoded columns.
    """
    if algorithm == K_MEDOIDS:
        distances = gower(frame, numeric, categorical)
        costs = [_around_medoids(distances, k_medoids(distances, k)) for k in ks]
        whole = float(distances.sum(axis=0).min())
    else:
        points = encode(frame, numeric, categorical)
        whole = float(((points - points.mean(axis=0)) ** 2).sum())
        if algorithm == K_MEANS:
            costs = [
                float(KMeans(n_clusters=k, n_init=5, random_state=0).fit(points).inertia_)
                for k in ks
            ]
        elif algorithm == WARD:
            tree = linkage(points, method="ward")
            costs = [_around_means(points, fcluster(tree, k, criterion="maxclust")) for k in ks]
        else:
            raise ValueError(f"unknown algorithm: {algorithm}")
    return np.asarray(1 - np.array(costs) / whole, dtype=float)


def shuffle_columns(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """The same columns, each shuffled on its own: no relation between them is left."""
    return pd.DataFrame({name: rng.permutation(frame[name].to_numpy()) for name in frame})


def shuffle_within(
    frame: pd.DataFrame, groups: pd.Series, rng: np.random.Generator
) -> pd.DataFrame:
    """Shuffle each column on its own, but only among the rows of the same group.

    Every group keeps its own mix of values, so what is left of the structure is only what
    comes from the groups being different.
    """
    rows = [np.flatnonzero(groups.to_numpy() == group) for group in groups.unique()]
    shuffled = {}
    for name in frame:
        values = frame[name].to_numpy(copy=True)
        for index in rows:
            values[index] = values[rng.permutation(index)]
        shuffled[name] = values
    return pd.DataFrame(shuffled)


class CorrelatedReference:
    """Draws rows with the real columns and their real correlations, but a single group.

    A Gaussian copula: rows come from one multivariate normal cloud, and each column is then
    mapped to the values observed in the data. The correlations of the cloud are adjusted
    until the drawn columns have the rank correlations of the data. Clusters that stand out
    from shuffled columns but not from this reference are correlation, not groups.
    """

    def __init__(
        self, frame: pd.DataFrame, rng: np.random.Generator, sample: int = 20_000, steps: int = 15
    ) -> None:
        self.columns = frame.columns
        self.values = np.sort(frame.to_numpy(dtype=float), axis=0)
        target = np.corrcoef(frame.rank().to_numpy(), rowvar=False)
        normal = rng.standard_normal((sample, frame.shape[1]))
        latent = target.copy()
        for _ in range(steps):
            self.root = self._root(latent)
            drawn = pd.DataFrame(self._to_values(normal @ self.root.T)).rank().to_numpy()
            error = target - np.corrcoef(drawn, rowvar=False)
            latent = np.clip(latent + error, -0.99, 0.99)
            np.fill_diagonal(latent, 1.0)
        self.largest_error = float(np.abs(error).max())

    @staticmethod
    def _root(correlation: Floats) -> Floats:
        # The nearest valid correlation matrix (no negative eigenvalues), as a triangular root.
        eigenvalues, vectors = np.linalg.eigh(correlation)
        valid = (vectors * np.clip(eigenvalues, 1e-6, None)) @ vectors.T
        scale = np.sqrt(np.diag(valid))
        return np.asarray(np.linalg.cholesky(valid / np.outer(scale, scale)), dtype=float)

    def _to_values(self, normal: Floats) -> Floats:
        n = len(self.values)
        position = np.minimum((norm.cdf(normal) * n).astype(int), n - 1)
        return np.asarray(np.take_along_axis(self.values, position, axis=0), dtype=float)

    def __call__(self, rng: np.random.Generator) -> pd.DataFrame:
        """As many rows as the data have, with new values in every call."""
        normal = rng.standard_normal(self.values.shape)
        return pd.DataFrame(self._to_values(normal @ self.root.T), columns=self.columns)


@dataclass(frozen=True)
class StructureTest:
    """What clusters explain in the data (``observed``) and in each reference draw (rows)."""

    ks: tuple[int, ...]
    observed: Floats
    reference: Floats

    @property
    def gap(self) -> Floats:
        """How much more the clusters explain in the data than in the reference on average."""
        return np.asarray(self.observed - self.reference.mean(axis=0), dtype=float)

    @property
    def p_value(self) -> float:
        """Chance of a surplus this large, at any ``k``, in data without groups.

        The surplus at each ``k`` is measured in standard deviations, and the largest one
        over all ``k`` counts, so trying several ``k`` is paid for.
        """
        pool = np.vstack([self.observed, self.reference])[:, np.asarray(self.ks) > 1]
        spread = pool.std(axis=0)
        surplus = ((pool - pool.mean(axis=0)) / np.where(spread > 0, spread, 1.0)).max(axis=1)
        return float(np.mean(surplus >= surplus[0] - 1e-12))

    def n_clusters(self, alpha: float = 0.05) -> int:
        """1 unless the test rejects "no groups"; then the ``k`` of the gap statistic.

        That is the smallest ``k`` whose gap is not beaten by the next one by more than the
        standard error of the simulation.
        """
        if self.p_value > alpha:
            return 1
        draws = len(self.reference)
        error = self.reference.std(axis=0, ddof=1) * np.sqrt(1 + 1 / draws)
        gap = self.gap
        for index in range(len(self.ks) - 1):
            if self.ks[index] > 1 and gap[index] >= gap[index + 1] - error[index + 1]:
                return self.ks[index]
        return self.ks[-1]


def compare_with_reference(
    frame: pd.DataFrame,
    numeric: Sequence[str],
    categorical: Sequence[str],
    algorithm: str,
    draw: Draw,
    rng: np.random.Generator,
    draws: int = 200,
    ks: Sequence[int] = range(1, 9),
) -> StructureTest:
    """Compare the clusters of ``frame`` with those of ``draws`` reference data sets."""
    if ks[0] != 1:
        raise ValueError("ks must start at 1")
    return StructureTest(
        ks=tuple(ks),
        observed=explained(frame, numeric, categorical, algorithm, ks),
        reference=np.array(
            [explained(draw(rng), numeric, categorical, algorithm, ks) for _ in range(draws)]
        ),
    )


def agreement_on_subsets(distances: Floats, k: int, subsets: Iterable[NDArray[np.intp]]) -> Floats:
    """Do the same clusters come back when some rows are left out?

    For every subset, the adjusted Rand index between its own k-medoids clusters and those
    of the full data restricted to it: 1 for the same clusters, about 0 for unrelated ones.
    """
    full = k_medoids(distances, k)
    return np.array(
        [
            adjusted_rand_score(full[rows], k_medoids(distances[np.ix_(rows, rows)], k))
            for rows in subsets
        ]
    )
