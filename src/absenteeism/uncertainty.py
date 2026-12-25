"""Uncertainty when many rows belong to the same person.

Twenty absences of one employee are not twenty independent observations. The helpers here
resample whole employees, with all their rows, so an interval reflects how much a result
depends on which employees happen to be in the data.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

Floats = NDArray[np.float64]


def share_of_top(totals: ArrayLike, n: int) -> float:
    """Share of the overall total held by the ``n`` largest values."""
    values = np.sort(np.asarray(totals, dtype=float))[::-1]
    if not 1 <= n <= len(values) or values.sum() <= 0:
        raise ValueError("need 1 <= n <= number of values, and a positive total")
    return float(values[:n].sum() / values.sum())


def fewest_for_share(totals: ArrayLike, share: float = 0.5) -> int:
    """The smallest number of values that together hold at least ``share`` of the total."""
    values = np.sort(np.asarray(totals, dtype=float))[::-1]
    if not 0 < share <= 1 or values.sum() <= 0:
        raise ValueError("need 0 < share <= 1, and a positive total")
    reached = values.cumsum() / values.sum() >= share - 1e-12
    return int(reached.argmax()) + 1


def bootstrap(
    statistic: Callable[[pd.DataFrame], ArrayLike],
    frame: pd.DataFrame,
    rng: np.random.Generator,
    groups: pd.Series | None = None,
    draws: int = 2000,
) -> Floats:
    """The statistic on ``draws`` resamples of the rows, or of whole groups of rows.

    With ``groups``, every resample draws as many groups as there are, with replacement, and
    takes all rows of each. Without, it draws single rows as if they were independent.
    """
    if groups is None:
        rows = [np.array([position]) for position in range(len(frame))]
    else:
        labels = groups.to_numpy()
        rows = [np.flatnonzero(labels == label) for label in pd.unique(labels)]
    results = []
    for _ in range(draws):
        chosen = np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])
        results.append(np.asarray(statistic(frame.iloc[chosen]), dtype=float))
    return np.array(results)


def interval(draws: Floats, confidence: float = 0.95) -> Floats:
    """Percentile interval of bootstrap draws: the lower and the upper bounds."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    tail = (1 - confidence) / 2
    return np.asarray(np.quantile(draws, [tail, 1 - tail], axis=0), dtype=float)
