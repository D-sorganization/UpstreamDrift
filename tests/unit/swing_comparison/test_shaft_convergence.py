"""Timestep-halving admission for flexible-shaft solves (#17890)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.core.error_utils import SimulationStepError
from src.shared.python.swing_comparison.shaft_convergence import (
    CLUB_TOLERANCES,
    SwingOutcome,
    reference_solver,
    step_limit_s,
    timestep_halving,
)

pytestmark = pytest.mark.unit

FINE = SwingOutcome(100.0, 0.01, (200.0, 50.0), 100.0)
STEP = 1e-4


def _solver(coarse: SwingOutcome, fine: SwingOutcome = FINE) -> Callable:
    return lambda step: coarse if step == STEP else fine


def test_step_limit_resolves_thirty_points_per_cycle() -> None:
    assert step_limit_s(100.0) == pytest.approx(1 / 3000)


@pytest.mark.parametrize("club", ["driver", "iron7"])
def test_reference_club_converges_below_its_step_limit(club: str) -> None:
    solve = reference_solver(club)
    limit = timestep_halving(club, solve, 0.0002).step_limit_s
    report = timestep_halving(club, solve, 0.25 / math.ceil(0.25 / limit))
    assert report.passed, report
    assert report.step_s <= report.step_limit_s


def test_reference_club_is_rejected_at_an_unresolved_step() -> None:
    report = timestep_halving("driver", reference_solver("driver"), 0.025)
    assert not report.passed
    assert "step" in report.failures
    assert "speed" in report.failures


@pytest.mark.parametrize(
    "change,failure",
    [
        ({"head_speed_mph": 100.06}, "speed"),
        ({"peak_strain": 0.01021}, "strain"),
        ({"peak_joint_loads_nm": (200.0, 51.6)}, "load"),
        ({"max_frequency_hz": 1000.0}, "step"),
    ],
)
def test_each_criterion_fails_alone(change: dict, failure: str) -> None:
    report = timestep_halving("driver", _solver(replace(FINE, **change)), STEP)
    assert report.failures == (failure,)


def test_changes_inside_every_tolerance_pass() -> None:
    near = replace(
        FINE,
        head_speed_mph=99.96,
        peak_strain=0.01019,
        peak_joint_loads_nm=(205.0, 49.0),
    )
    report = timestep_halving("iron7", _solver(near), STEP)
    assert report.passed
    assert report.load_changes == pytest.approx((0.025, 0.02))


def test_clubs_use_their_own_tolerances(monkeypatch: pytest.MonkeyPatch) -> None:
    tight = replace(CLUB_TOLERANCES["iron7"], speed_mph=0.01)
    monkeypatch.setitem(CLUB_TOLERANCES, "iron7", tight)
    solve = _solver(replace(FINE, head_speed_mph=100.03))
    assert timestep_halving("driver", solve, STEP).passed
    assert timestep_halving("iron7", solve, STEP).failures == ("speed",)


def test_load_that_appears_only_at_the_coarse_step_fails() -> None:
    fine = replace(FINE, peak_joint_loads_nm=(200.0, 0.0))
    assert timestep_halving("driver", _solver(FINE, fine), STEP).failures == ("load",)
    assert timestep_halving("driver", _solver(fine, fine), STEP).passed


def test_mismatched_joint_channels_are_an_error() -> None:
    coarse = replace(FINE, peak_joint_loads_nm=(200.0,))
    with pytest.raises(ValueError, match="joint"):
        timestep_halving("driver", _solver(coarse), STEP)


def test_failed_solve_propagates() -> None:
    def solve(step: float) -> SwingOutcome:
        raise SimulationStepError(3, "diverged")

    with pytest.raises(SimulationStepError):
        timestep_halving("driver", solve, STEP)


@pytest.mark.parametrize("step", [0.0, -1.0, math.nan, math.inf, True])
def test_invalid_steps_are_refused(step: float) -> None:
    with pytest.raises((TypeError, ValueError)):
        timestep_halving("driver", _solver(FINE), step)


@pytest.mark.parametrize(
    "call", [reference_solver, lambda c: timestep_halving(c, _solver(FINE), STEP)]
)
def test_unknown_club_is_refused(call: Callable) -> None:
    with pytest.raises(ValueError, match="club"):
        call("putter")


@pytest.mark.parametrize(
    "change",
    [
        {"head_speed_mph": math.nan},
        {"peak_strain": -0.1},
        {"peak_joint_loads_nm": ()},
        {"peak_joint_loads_nm": (math.inf,)},
        {"max_frequency_hz": 0.0},
        {"head_speed_mph": True},
    ],
)
def test_invalid_outcomes_are_refused(change: dict) -> None:
    with pytest.raises((TypeError, ValueError)):
        replace(FINE, **change)


@pytest.mark.parametrize(
    "scalar", [float, int, np.int64, np.uint8, np.uint16, np.uint32, np.uint64]
)
@pytest.mark.parametrize(
    "coarse_value,fine_value", [(1, 255), (255, 1)], ids=["below", "above"]
)
def test_equivalent_scalars_give_the_same_decision(
    scalar: type, coarse_value: int, fine_value: int
) -> None:
    def outcome(value: int) -> SwingOutcome:
        return SwingOutcome(
            scalar(value), scalar(value), (scalar(value),), scalar(value)
        )

    solve = _solver(outcome(coarse_value), outcome(fine_value))
    report = timestep_halving("driver", solve, STEP)
    relative = abs(coarse_value - fine_value) / fine_value

    assert report.failures == ("speed", "strain", "load")
    assert report.speed_change_mph == 254.0
    assert report.strain_change == relative
    assert report.load_changes == (relative,)


def test_outcomes_hold_python_floats() -> None:
    outcome = SwingOutcome(
        np.uint8(100), np.uint8(0), np.array([200, 0], np.uint8), np.float32(100)
    )
    scalars = (
        outcome.head_speed_mph,
        outcome.peak_strain,
        *outcome.peak_joint_loads_nm,
        outcome.max_frequency_hz,
    )
    assert isinstance(outcome.peak_joint_loads_nm, tuple)
    assert [type(value) for value in scalars] == [float] * 5


@pytest.mark.skipif(
    np.finfo(np.longdouble).max <= np.finfo(float).max,
    reason="long double is no wider than float here",
)
def test_scalar_too_large_for_a_float_is_refused() -> None:
    with pytest.raises(ValueError, match="finite"):
        replace(FINE, head_speed_mph=np.finfo(np.longdouble).max)


@pytest.mark.parametrize(
    "fine_change,coarse_change,failures",
    [
        ({"head_speed_mph": 130.0}, {"head_speed_mph": 130.05}, ()),
        ({"head_speed_mph": 130.0}, {"head_speed_mph": 129.95}, ()),
        ({"head_speed_mph": 130.0}, {"head_speed_mph": 130.050001}, ("speed",)),
        ({"head_speed_mph": 130.0}, {"head_speed_mph": 129.949999}, ("speed",)),
        ({}, {"peak_strain": 0.0102}, ()),
        ({}, {"peak_strain": 0.0098}, ()),
        ({}, {"peak_strain": 0.010200001}, ("strain",)),
        ({}, {"peak_strain": 0.009799999}, ("strain",)),
        (
            {"peak_joint_loads_nm": (1.0, 1.0)},
            {"peak_joint_loads_nm": (1.03, 0.97)},
            (),
        ),
        (
            {"peak_joint_loads_nm": (1.0, 1.0)},
            {"peak_joint_loads_nm": (1.030001, 1.0)},
            ("load",),
        ),
        (
            {"peak_joint_loads_nm": (1.0, 1.0)},
            {"peak_joint_loads_nm": (1.0, 0.969999)},
            ("load",),
        ),
    ],
)
def test_limits_are_inclusive(
    fine_change: dict, coarse_change: dict, failures: tuple[str, ...]
) -> None:
    fine = replace(FINE, **fine_change)
    solve = _solver(replace(fine, **coarse_change), fine)
    assert timestep_halving("driver", solve, STEP).failures == failures


@pytest.mark.parametrize("step,passed", [(0.001, True), (0.001000001, False)])
def test_step_limit_is_inclusive(step: float, passed: bool) -> None:
    outcome = replace(FINE, max_frequency_hz=100 / 3)
    report = timestep_halving("driver", lambda _: outcome, step)
    assert report.passed is passed
