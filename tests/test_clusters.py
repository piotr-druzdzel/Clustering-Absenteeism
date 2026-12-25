from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from absenteeism import (
    K_MEANS,
    K_MEDOIDS,
    WARD,
    CorrelatedReference,
    StructureTest,
    agreement_on_subsets,
    compare_with_reference,
    encode,
    explained,
    gower,
    k_medoids,
    shuffle_columns,
    shuffle_within,
)

ALGORITHMS = [K_MEDOIDS, K_MEANS, WARD]


def two_groups(separation: float, rows: int = 60, seed: int = 0) -> pd.DataFrame:
    """Two groups that differ in two numbers and, mostly, in a category."""
    rng = np.random.default_rng(seed)
    group = np.arange(rows) % 2
    kind = np.where(rng.uniform(size=rows) < (0.95 if separation else 0.5), group, 1 - group)
    return pd.DataFrame(
        {
            "a": rng.normal(size=rows) + separation * group,
            "b": rng.normal(size=rows) - separation * group,
            "kind": np.array(["x", "y"])[kind],
        }
    )


def test_gower_averages_scaled_differences_and_mismatches() -> None:
    frame = pd.DataFrame({"n": [0.0, 5.0, 10.0], "c": ["x", "x", "y"], "same": [1, 1, 1]})

    distances = gower(frame, ["n"], ["c"])

    assert distances == pytest.approx(np.array([[0, 0.25, 1], [0.25, 0, 0.75], [1, 0.75, 0]]))
    # A column without any variation counts as a column in which everybody agrees.
    assert gower(frame, ["n", "same"], []) == pytest.approx(gower(frame, ["n"], []) / 2)


def test_encode_gives_a_number_and_a_yes_no_column_the_same_weight() -> None:
    frame = pd.DataFrame({"n": [1.0, 2.0, 3.0, 4.0], "c": ["x", "x", "x", "y"], "one": [7] * 4})

    points = encode(frame, ["n", "one"], ["c"])

    assert points.mean(axis=0) == pytest.approx(np.zeros(4))
    variances = points.var(axis=0)
    assert variances[0] == pytest.approx(1)  # the number
    assert variances[1] == pytest.approx(0)  # the constant
    assert variances[2:].sum() == pytest.approx(1)  # the two categories together


@pytest.mark.parametrize("seed", range(5))
def test_k_medoids_finds_the_best_medoids_of_three_groups(seed: int) -> None:
    group = np.arange(12) % 3
    points = np.random.default_rng(seed).normal(size=(12, 2)) + 5 * group[:, None]
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=2)

    labels = k_medoids(distances, 3)

    cost = sum(distances[np.ix_(labels == j, labels == j)].sum(axis=0).min() for j in range(3))
    best = min(distances[:, list(m)].min(axis=1).sum() for m in combinations(range(12), 3))
    assert cost == pytest.approx(best)


def test_k_medoids_refuses_an_impossible_number_of_clusters() -> None:
    with pytest.raises(ValueError, match="between 1 and the number of rows"):
        k_medoids(np.zeros((3, 3)), 4)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_explained_runs_from_nothing_to_everything(algorithm: str) -> None:
    frame = two_groups(separation=2, rows=20)

    shares = explained(frame, ["a", "b"], ["kind"], algorithm, [1, 2, 5, 20])

    assert shares[0] == pytest.approx(0)
    assert np.all(np.diff(shares) > 0)
    assert shares[-1] == pytest.approx(1)


def test_explained_refuses_an_unknown_algorithm() -> None:
    with pytest.raises(ValueError, match="unknown algorithm"):
        explained(two_groups(1), ["a"], [], "guessing", [1, 2])


def test_shuffling_keeps_the_values_of_every_column_and_breaks_their_relation() -> None:
    values = np.arange(500)
    frame = pd.DataFrame({"a": values, "b": values})

    shuffled = shuffle_columns(frame, np.random.default_rng(0))

    assert sorted(shuffled["a"]) == sorted(shuffled["b"]) == values.tolist()
    assert abs(shuffled["a"].corr(shuffled["b"])) < 0.2


def test_shuffling_within_groups_keeps_the_values_of_every_group() -> None:
    frame = pd.DataFrame({"a": [1, 2, 3, 10, 20, 30], "b": list("uvwxyz")})
    groups = pd.Series(["first"] * 3 + ["second"] * 3)
    before = frame.copy()
    rng = np.random.default_rng(1)

    draws = [shuffle_within(frame, groups, rng) for _ in range(20)]

    for draw in draws:
        assert sorted(draw["a"][:3]) == [1, 2, 3]
        assert sorted(draw["b"][3:]) == ["x", "y", "z"]
    assert any(not draw.equals(frame) for draw in draws)
    pd.testing.assert_frame_equal(frame, before)  # the input is left as it was


def test_the_correlated_reference_has_the_values_and_the_correlations_of_the_data() -> None:
    rng = np.random.default_rng(2)
    a = rng.normal(size=200)
    frame = pd.DataFrame(
        {"a": a.round(1), "b": (a + rng.normal(size=200)).round(1), "yes": (a > 0.5).astype(int)}
    )

    reference = CorrelatedReference(frame, rng)
    draws = [reference(rng) for _ in range(100)]

    assert reference.largest_error < 0.02
    assert all(set(draw["yes"]) <= {0, 1} for draw in draws)
    assert all(len(draw) == len(frame) for draw in draws)
    average = np.mean([draw.corr("spearman").to_numpy() for draw in draws], axis=0)
    assert average == pytest.approx(frame.corr("spearman").to_numpy(), abs=0.05)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_planted_groups_are_found_and_counted(algorithm: str) -> None:
    frame = two_groups(separation=4)

    test = compare_with_reference(
        frame,
        ["a", "b"],
        ["kind"],
        algorithm,
        lambda rng: shuffle_columns(frame, rng),
        np.random.default_rng(0),
        draws=99,
    )

    assert test.p_value == pytest.approx(0.01)
    assert test.n_clusters() == 2
    assert test.gap[0] == pytest.approx(0)


def test_without_groups_false_alarms_are_about_as_rare_as_promised() -> None:
    rng = np.random.default_rng(3)
    p_values = []
    for seed in range(60):
        frame = two_groups(separation=0, rows=30, seed=seed)
        test = compare_with_reference(
            frame,
            ["a", "b"],
            ["kind"],
            K_MEDOIDS,
            lambda generator, table=frame: shuffle_columns(table, generator),  # type: ignore[misc]
            rng,
            draws=39,
            ks=range(1, 6),
        )
        p_values.append(test.p_value)

    assert np.mean(np.array(p_values) <= 0.05) <= 0.15
    assert 0.35 < np.mean(p_values) < 0.65


def test_correlation_alone_is_not_taken_for_groups() -> None:
    # One long, thin cloud: it beats shuffled columns, but not a single correlated cloud.
    rng = np.random.default_rng(4)
    a = rng.normal(size=80)
    frame = pd.DataFrame({"a": a, "b": a + 0.3 * rng.normal(size=80)})

    shuffled = compare_with_reference(
        frame, ["a", "b"], [], K_MEANS, lambda g: shuffle_columns(frame, g), rng, draws=99
    )
    correlated = compare_with_reference(
        frame, ["a", "b"], [], K_MEANS, CorrelatedReference(frame, rng), rng, draws=99
    )

    assert shuffled.p_value <= 0.05
    assert correlated.p_value > 0.05
    assert correlated.n_clusters() == 1


def test_the_number_of_clusters_is_the_first_that_the_next_one_does_not_beat() -> None:
    rng = np.random.default_rng(5)
    reference = np.array([0, 0.1, 0.2, 0.3]) + rng.normal(scale=0.01, size=(200, 4))
    reference[:, 0] = 0

    test = StructureTest((1, 2, 3, 4), np.array([0, 0.3, 0.6, 0.7]), reference)

    assert test.n_clusters() == 3  # surplus 0.2, 0.4, 0.4


def test_ks_must_start_at_one_cluster() -> None:
    with pytest.raises(ValueError, match="start at 1"):
        compare_with_reference(
            two_groups(1),
            ["a"],
            [],
            K_MEDOIDS,
            lambda rng: two_groups(0),
            np.random.default_rng(0),
            ks=[2, 3],
        )


def test_clear_clusters_come_back_when_rows_are_left_out() -> None:
    frame = two_groups(separation=8)
    rng = np.random.default_rng(6)
    subsets = [rng.choice(len(frame), 45, replace=False) for _ in range(10)]

    agreement = agreement_on_subsets(gower(frame, ["a", "b"], []), 2, subsets)

    assert agreement == pytest.approx(np.ones(10))
