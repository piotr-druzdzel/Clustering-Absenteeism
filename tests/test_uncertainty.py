from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from absenteeism import bootstrap, fewest_for_share, interval, share_of_top


def test_share_of_top_and_the_fewest_for_a_share_look_at_the_largest_values() -> None:
    totals = [0, 10, 50, 30, 10]

    assert share_of_top(totals, 1) == pytest.approx(0.5)
    assert share_of_top(totals, 2) == pytest.approx(0.8)
    assert fewest_for_share(totals, 0.5) == 1
    assert fewest_for_share(totals, 0.51) == 2
    assert fewest_for_share(totals, 1.0) == 4


@pytest.mark.parametrize("n", [0, 4])
def test_share_of_top_refuses_an_impossible_number(n: int) -> None:
    with pytest.raises(ValueError, match="1 <= n"):
        share_of_top([1, 2, 3], n)


def test_a_share_outside_zero_and_one_is_refused() -> None:
    with pytest.raises(ValueError, match="share"):
        fewest_for_share([1, 2], 1.5)
    with pytest.raises(ValueError, match="confidence"):
        interval(np.arange(10.0), 95)


def test_a_group_is_drawn_with_all_its_rows_or_not_at_all() -> None:
    frame = pd.DataFrame({"group": list("aaab"), "row": range(4)})

    def rows_per_group(table: pd.DataFrame) -> list[int]:
        return [int((table["group"] == name).sum()) for name in "ab"]

    draws = bootstrap(
        rows_per_group, frame, np.random.default_rng(0), groups=frame["group"], draws=200
    )

    assert {tuple(draw) for draw in draws.astype(int)} == {(6, 0), (3, 1), (0, 2)}


def test_resampling_groups_widens_the_interval_when_their_rows_are_alike() -> None:
    rng = np.random.default_rng(1)
    group = np.repeat(np.arange(20), 25)
    frame = pd.DataFrame({"group": group, "value": rng.normal(size=20)[group]})

    def mean(table: pd.DataFrame) -> float:
        return float(table["value"].mean())

    alone = interval(bootstrap(mean, frame, rng, draws=500))
    grouped = interval(bootstrap(mean, frame, rng, groups=frame["group"], draws=500))

    # 500 copies of 20 values hold the information of 20: the honest interval is 5 times wider.
    assert np.ptp(grouped) / np.ptp(alone) == pytest.approx(5, rel=0.25)
