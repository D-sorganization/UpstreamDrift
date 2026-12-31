"""WP6 over synthetic WP5 rows. All objectives use their native units."""

from typing import Any

import pytest
from hypothesis import given, strategies as st

from src.shared.python.club_fitting.fit_pareto import Objective, Tie, pareto_front
from src.shared.python.club_fitting.replay_sweep import ShaftFitRecord

pytestmark = pytest.mark.unit
SPEED = {"speed": Objective("max", "error")}
BOTH = {**SPEED, "spread": Objective("min")}


def row(speed: float, spread: float = 1, error: float = 0) -> ShaftFitRecord:
    return ShaftFitRecord(
        delivery_model="replay",
        parameters={"scale": 1.0},
        metrics={"speed": speed, "spread": spread, "error": error},
        strike=None,
        torque_feasible=None,
        rom_feasible=None,
    )


def test_dominance_tradeoff_and_duplicate() -> None:
    rows = {"b": row(9, 1), "a": row(10, 2), "c": row(9, 2), "d": row(10, 2)}
    result = pareto_front(rows, BOTH)
    assert result.frontier == ("a", "b", "d")
    assert result.ties == (Tie("a", "d", "identical_score"),)
    assert result == pareto_front(dict(reversed(rows.items())), BOTH)
    assert not result.refined


def test_overlaps_are_pairwise_and_do_not_merge_transitively() -> None:
    rows = {"a": row(7, error=1), "b": row(9, error=1), "c": row(11, error=1)}
    result = pareto_front(rows, SPEED)
    assert result.frontier == ("b", "c")
    assert result.ties == (
        Tie("a", "b", "uncertainty_overlap"),
        Tie("b", "c", "uncertainty_overlap"),
    )


def test_refinement_uses_design_ids_and_all_objectives() -> None:
    coarse = {"a": row(10, 1), "b": row(9, 2)}
    fine = {"b": row(9, 1), "a": row(10, 2)}
    result = pareto_front(coarse, BOTH, n12=fine)
    assert result.refined and result.frontier == ("a", "b")
    assert result.ties == (Tie("a", "b", "n12_rank_flip"),)
    fine["a"] = row(10, 1, error=1)
    assert pareto_front(coarse, BOTH, n12=fine).ties == (
        Tie("a", "b", "uncertainty_overlap"),
    )
    assert pareto_front(coarse, BOTH, n12=coarse).frontier == ("a",)


@given(
    st.lists(st.tuples(st.integers(0, 20), st.integers(0, 20)), min_size=1, max_size=12)
)
def test_exact_front_matches_pareto_definition(points: list[tuple[int, int]]) -> None:
    rows = {str(i): row(*p) for i, p in enumerate(points)}
    expected = {
        str(i)
        for i, (s, d) in enumerate(points)
        if not any(x >= s and y <= d and (x, y) != (s, d) for x, y in points)
    }
    assert set(pareto_front(rows, BOTH).frontier) == expected


@given(st.integers(1, 100), st.integers(0, 100))
def test_overlap_and_reversal_never_select_one(gap: int, padding: int) -> None:
    points = {"a": row(0), "b": row(gap)}
    wide = {**points, "a": row(0, error=gap + padding)}
    reverse = {"a": row(gap + padding + 1), "b": row(gap)}
    for result, reason in (
        (pareto_front(wide, SPEED), "uncertainty_overlap"),
        (pareto_front(points, SPEED, n12=reverse), "n12_rank_flip"),
    ):
        assert result.frontier == ("a", "b")
        assert len(result.ties) == 1 and result.ties[0].reason == reason


@pytest.mark.parametrize("bad", [True, "5", None, float("nan"), float("inf"), -1])
def test_invalid_width_even_on_singleton(bad: Any) -> None:
    record = row(1)
    record.metrics["error"] = bad
    with pytest.raises(ValueError):
        pareto_front({"a": record}, SPEED)


def test_invalid_comparisons() -> None:
    rows = {"a": row(1)}
    for objectives in (
        {},
        {"missing": Objective("max")},
        {"speed": Objective("min", "absent")},
    ):
        with pytest.raises(ValueError):
            pareto_front(rows, objectives)
    for fine in (
        {},
        {"b": row(2)},
        {"a": row(2).model_copy(update={"parameters": {"scale": 2}})},
    ):
        with pytest.raises(ValueError):
            pareto_front(rows, SPEED, n12=fine)
    with pytest.raises(ValueError):
        pareto_front(
            {**rows, "b": row(3).model_copy(update={"delivery_model": "adaptive"})},
            SPEED,
        )


def test_refined_equality_prevents_screening_winner() -> None:
    coarse = {"a": row(11), "b": row(10)}
    fine = {"a": row(10), "b": row(10)}
    result = pareto_front(coarse, SPEED, n12=fine)
    assert result.frontier == ("a", "b")
    assert result.ties == (Tie("a", "b", "identical_score"),)


@pytest.mark.parametrize("bad", [True, "5", None, float("nan"), float("inf"), 10**400])
def test_invalid_center_in_refinement(bad: Any) -> None:
    bad_row = row(3)
    bad_row.metrics["speed"] = bad
    with pytest.raises(ValueError):
        pareto_front({"a": row(3)}, SPEED, n12={"a": bad_row})


@pytest.mark.parametrize("bad", [["a"], 7, "bad"])
def test_malformed_sweep_rejected_at_boundary(bad: Any) -> None:
    with pytest.raises(ValueError):
        pareto_front({"a": row(1)}, SPEED, n12=bad)
