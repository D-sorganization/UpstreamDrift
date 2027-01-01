"""SHOW-C5 (#14561): the continuation report states the max feasible speed.

Acceptance item 2: the ladder either reaches the top target, or stops at the
max feasible speed with the binding constraints named. The per-rung table shows
each status, but no line said where the ladder stopped and why. The summary is a
staged checkpoint only: the owner rule (2026-11-04) keeps the top target firm.
"""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace

import pytest

from src.shared.python.contracts import (
    ContractLevel,
    PreconditionError,
    get_contract_level,
    set_contract_level,
)
from src.shared.python.impact_optimization.continuation_report import (
    max_feasible_line,
    render_continuation_report,
)
from src.shared.python.impact_optimization.kinematic_binding import KinematicBinding
from src.shared.python.impact_optimization.speed_continuation import (
    ContinuationPoint,
    ContinuationResult,
)

pytestmark = pytest.mark.unit

#: Ladder rungs used by every case (mph); the last is the firm top target.
RUNGS_MPH = (115.0, 120.0, 125.0)
#: Shortfall of an achieved speed below its rung on a failed solve (mph).
SHORTFALL_MPH = 2.5
ROM_HIT = KinematicBinding("SpineInputZ", "ROM", 50.2, 50.0, 1.004)


def _point(
    speed: float, feasible: bool, torque: tuple[str, ...] = ()
) -> ContinuationPoint:
    achieved = speed if feasible else speed - SHORTFALL_MPH
    sol = SimpleNamespace(
        achieved_speed_mph=achieved,
        binding_joints=torque,
        face_to_path_deg=0.0,
        face_error_deg=0.0,
        path_error_deg=0.0,
        aoa_error_deg=0.0,
        deviation=0.0,
    )
    return ContinuationPoint(speed, sol, feasible)  # type: ignore[arg-type]


def _result(
    *feasible: bool, torque_at: dict[float, tuple[str, ...]] | None = None
) -> ContinuationResult:
    torque_at = torque_at or {}
    points = tuple(
        _point(speed, ok, torque_at.get(speed, ()))
        for speed, ok in zip(RUNGS_MPH, feasible, strict=True)
    )
    reached = max((p.speed_target_mph for p in points if p.feasible), default=0.0)
    return ContinuationResult(points, reached)


def test_reaching_the_top_target_says_so() -> None:
    line = max_feasible_line(_result(True, True, True), [[], [], []])
    assert line == f"Max feasible: {RUNGS_MPH[-1]:.0f} mph target reached"


def test_a_stop_names_reached_speed_stop_rung_and_every_binding() -> None:
    result = _result(True, True, False, torque_at={RUNGS_MPH[2]: ("LeftShoulderZ",)})
    line = max_feasible_line(result, [[], [], [ROM_HIT]])
    assert line.startswith(
        f"Max feasible: {RUNGS_MPH[1]:.0f} mph, a checkpoint below the "
        f"{RUNGS_MPH[2]:.0f} mph target; stopped at {RUNGS_MPH[2]:.0f} mph"
    )
    assert "LeftShoulderZ torque" in line
    assert "SpineInputZ ROM" in line


def test_the_stop_rung_is_the_first_failure_above_the_reached_speed() -> None:
    # A rejected rung below the reached speed is not where the ladder stopped.
    result = _result(False, True, False, torque_at={RUNGS_MPH[0]: ("RightElbowY",)})
    line = max_feasible_line(result, [[], [], []])
    assert f"stopped at {RUNGS_MPH[2]:.0f} mph" in line
    assert "RightElbowY" not in line


def test_a_stop_with_no_named_binding_says_so_instead_of_inventing_one() -> None:
    line = max_feasible_line(_result(True, False, False), [[], [], []])
    assert f"stopped at {RUNGS_MPH[1]:.0f} mph" in line
    assert "no binding constraint named" in line


def test_no_accepted_rung_reports_none_reached() -> None:
    line = max_feasible_line(_result(False, False, False), [[], [], []])
    assert line.startswith("Max feasible: no rung accepted")
    assert f"stopped at {RUNGS_MPH[0]:.0f} mph" in line


def test_the_rendered_report_carries_the_summary_once() -> None:
    result = _result(True, True, False)
    text = render_continuation_report(result, [[], [], [ROM_HIT]], {})
    assert text.count("Max feasible:") == 1
    assert max_feasible_line(result, [[], [], [ROM_HIT]]) in text.splitlines()


@pytest.fixture
def contracts_off() -> Iterator[None]:
    """Disable ``require``/``ensure`` as ``python -O`` does; restore afterwards."""
    previous = get_contract_level()
    set_contract_level(ContractLevel.OFF)
    try:
        yield
    finally:
        set_contract_level(previous)


@pytest.mark.usefixtures("contracts_off")
def test_preconditions_hold_with_contracts_off() -> None:
    with pytest.raises(PreconditionError, match="one kinematic-binding list per rung"):
        max_feasible_line(_result(True, True, True), [[], []])
    with pytest.raises(PreconditionError, match="at least one rung"):
        max_feasible_line(ContinuationResult((), 0.0), [])


@pytest.mark.usefixtures("contracts_off")
@pytest.mark.parametrize("reached", [float("nan"), float("inf"), True, "120"])
def test_a_non_finite_or_non_real_reached_speed_fails_closed(reached: object) -> None:
    points = _result(True, True, False).points
    bad = ContinuationResult(points, reached)  # type: ignore[arg-type]
    with pytest.raises(PreconditionError, match="reached_mph"):
        max_feasible_line(bad, [[], [], []])


@pytest.mark.usefixtures("contracts_off")
@pytest.mark.parametrize("target", [float("nan"), float("-inf"), True])
def test_a_non_finite_or_non_real_rung_target_fails_closed(target: object) -> None:
    good = _result(True, True, False)
    points = (*good.points[:-1], _point(target, False))  # type: ignore[arg-type]
    with pytest.raises(PreconditionError, match="speed_target_mph"):
        max_feasible_line(ContinuationResult(points, good.reached_mph), [[], [], []])


@pytest.mark.usefixtures("contracts_off")
def test_a_shortfall_with_no_infeasible_rung_above_it_fails_closed() -> None:
    # Inconsistent: reached is below the top target, yet every rung above it
    # is feasible, so there is no stop rung to name.
    points = _result(True, True, True).points
    inconsistent = ContinuationResult(points, RUNGS_MPH[0])
    with pytest.raises(PreconditionError, match="no infeasible rung above"):
        max_feasible_line(inconsistent, [[], [], []])
