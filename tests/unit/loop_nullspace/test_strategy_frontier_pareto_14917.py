"""Null-space strategy frontier Pareto oracle (#14917, slice 2).

The oracle is an independent, solver-free reference: it admits only feasible,
non-abstained strategy points, extracts a deterministic non-dominated front
(all objectives minimised) and checks that relaxing a constraint never makes
the front worse. It must not reuse the epsilon-constraint solver it audits.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from src.shared.python.loop_nullspace.strategy_frontier_oracle import (
    FrontierOracleError,
    FrontierPoint,
    admitted_points,
    check_relaxation_monotone,
    nondominated_front,
    require_relaxation_monotone,
)

pytestmark = pytest.mark.unit


def _pt(
    label: str, *objectives: float, feasible: bool = True, abstained: bool = False
) -> FrontierPoint:
    return FrontierPoint(
        label, tuple(objectives), feasible=feasible, abstained=abstained
    )


TIGHT = (
    _pt("a", 1.0, 5.0),
    _pt("b", 2.0, 3.0),
    _pt("c", 3.0, 3.5),  # dominated by b
    _pt("d", 4.0, 1.0),
    _pt("e", 0.5, 0.5, feasible=False),  # would dominate everything
    _pt("f", 0.1, 9.0, abstained=True),  # would join the front
)


def _labels(points: tuple[FrontierPoint, ...]) -> list[str]:
    return [p.label for p in points]


def test_infeasible_and_abstained_points_never_reach_the_front() -> None:
    assert _labels(admitted_points(TIGHT)) == ["a", "b", "c", "d"]
    assert _labels(nondominated_front(TIGHT)) == ["a", "b", "d"]
    assert (
        nondominated_front(
            [_pt("x", 1.0, feasible=False), _pt("y", 2.0, abstained=True)]
        )
        == ()
    )


def test_front_is_deterministic_under_any_input_order() -> None:
    expected = _labels(nondominated_front(TIGHT))
    for perm in itertools.permutations(TIGHT):
        assert _labels(nondominated_front(perm)) == expected


def test_three_objective_front_and_equal_vectors_tie_break_by_label() -> None:
    points = [
        _pt("q", 1.0, 2.0, 3.0),
        _pt("p", 1.0, 2.0, 3.0),  # equal vector: neither dominates
        _pt("r", 3.0, 2.0, 1.0),
        _pt("s", 2.0, 2.0, 3.0),  # dominated by p and q
        _pt("t", 1.0, 2.0, 4.0),  # dominated by p and q
    ]
    assert _labels(nondominated_front(points)) == ["p", "q", "r"]


def test_front_members_are_mutually_non_dominated_on_random_clouds() -> None:
    rng = np.random.default_rng(14917)
    cloud = [_pt(f"s{i:03d}", *rng.random(3)) for i in range(120)]
    front = nondominated_front(cloud)
    for x, y in itertools.permutations(front, 2):
        assert not (
            all(a <= b for a, b in zip(x.objectives, y.objectives, strict=True))
            and x.objectives != y.objectives
        )
    for out in set(cloud) - set(front):
        assert any(
            all(a <= b for a, b in zip(f.objectives, out.objectives, strict=True))
            for f in front
        )


def test_relaxing_a_constraint_never_makes_the_front_worse() -> None:
    still_held = tuple(p for p in TIGHT if p.label != "e")
    relaxed = (*still_held, _pt("g", 1.5, 2.0), _pt("e", 0.5, 0.5))  # e now feasible
    report = check_relaxation_monotone(TIGHT, relaxed)
    assert report.holds and report.violations == ()
    require_relaxation_monotone(TIGHT, relaxed)
    assert check_relaxation_monotone((), relaxed).holds


def test_planted_regression_after_relaxation_is_caught() -> None:
    worse = (_pt("a", 1.0, 5.0), _pt("b", 2.5, 3.0), _pt("d", 4.0, 1.0))
    report = check_relaxation_monotone(TIGHT, worse)
    assert not report.holds
    assert report.violations == ("b",)
    with pytest.raises(FrontierOracleError, match="'b'"):
        require_relaxation_monotone(TIGHT, worse)
    assert check_relaxation_monotone(TIGHT, ()).violations == ("a", "b", "d")


def test_relaxation_tolerance_absorbs_only_declared_solver_noise() -> None:
    noisy = (_pt("a", 1.0 + 1e-10, 5.0), _pt("b", 2.0, 3.0), _pt("d", 4.0, 1.0))
    assert not check_relaxation_monotone(TIGHT, noisy).holds
    assert check_relaxation_monotone(TIGHT, noisy, atol=1e-9).holds
    for bad in (-1e-9, math.nan, math.inf, True, "0"):
        with pytest.raises((TypeError, ValueError), match="atol"):
            check_relaxation_monotone(TIGHT, noisy, atol=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (True, TypeError),
        (np.bool_(False), TypeError),
        (math.nan, ValueError),
        (math.inf, ValueError),
        (-math.inf, ValueError),
        (np.float64("nan"), ValueError),
        ("1.0", TypeError),
        (None, TypeError),
    ],
)
def test_objective_values_reject_bool_nan_inf_before_conversion(
    value: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match="objectives"):
        FrontierPoint("x", (1.0, value))  # type: ignore[arg-type]


def test_numpy_reals_are_accepted_and_stored_as_float() -> None:
    point = FrontierPoint("x", (np.float32(1.5), np.int64(2)))  # type: ignore[arg-type]
    assert point.objectives == (1.5, 2.0)
    assert all(type(v) is float for v in point.objectives)


def test_point_and_front_preconditions_fail_closed() -> None:
    with pytest.raises(ValueError, match="label"):
        FrontierPoint("", (1.0,))
    with pytest.raises(ValueError, match="objectives"):
        FrontierPoint("x", ())
    with pytest.raises(TypeError, match="feasible"):
        FrontierPoint("x", (1.0,), feasible=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="abstained"):
        FrontierPoint("x", (1.0,), abstained=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dimension"):
        nondominated_front([_pt("x", 1.0), _pt("y", 1.0, 2.0)])
    with pytest.raises(ValueError, match="duplicate"):
        nondominated_front([_pt("x", 1.0), _pt("x", 2.0)])
    with pytest.raises(TypeError, match="FrontierPoint"):
        nondominated_front([(1.0, 2.0)])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="dimension"):
        check_relaxation_monotone([_pt("x", 1.0)], [_pt("y", 1.0, 2.0)])


def test_integers_too_large_for_float_fail_closed_as_value_error() -> None:
    # math.isfinite/float() raise OverflowError (not a ValueError) on such ints.
    huge = 10**400
    with pytest.raises(ValueError, match="objectives"):
        FrontierPoint("x", (1.0, huge))
    with pytest.raises(ValueError, match="atol"):
        check_relaxation_monotone(TIGHT, TIGHT, atol=huge)
