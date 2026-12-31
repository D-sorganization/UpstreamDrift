"""Callers must not use a mid-air end point as a landing (#15443).

``max_flight_time`` can stop a flight before the ball comes down. The shot-model
landing simulator must refuse such a flight and the swing optimizer must not
report it as a solution.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest

from src.shared.python.physics.ball_launch_conditions import TrajectoryPoint
from src.shared.python.physics.swing_ball_flight_pipeline import SwingBallFlightPipeline
from src.shared.python.physics.swing_optimizer import (
    ClubPreset,
    FlightTarget,
    OptimizationControls,
    SwingOptimizer,
)
from src.shared.python.sg_optimizer.shot_model import physics_simulator

pytestmark = pytest.mark.unit

_CARRY_M = 200.0
_DRIVER_ROW = np.array([[100.0, 0.0, 0.0, -2.0, 0.0, 0.0]])


class _FixedFlight:
    """Flight simulator stub: one prescribed path ending at ``end_height_m``."""

    def __init__(self, end_height_m: float, end_x_m: float = _CARRY_M) -> None:
        self._path = np.array(
            [[0.0, 0.0, 0.0], [100.0, 0.0, 30.0], [end_x_m, 0.0, end_height_m]]
        )

    def simulate_trajectory(self, launch, max_time=10.0, dt=0.01):
        return [
            TrajectoryPoint(
                time=float(i),
                position=position,
                velocity=np.array([50.0, 0.0, -5.0]),
                acceleration=np.zeros(3),
                forces={},
            )
            for i, position in enumerate(self._path)
        ]


def _landing_simulator(
    monkeypatch: pytest.MonkeyPatch, flight: _FixedFlight
) -> physics_simulator.PipelineLandingSimulator:
    monkeypatch.setattr(
        physics_simulator,
        "SwingBallFlightPipeline",
        functools.partial(SwingBallFlightPipeline, flight_simulator=flight),
    )
    return physics_simulator.PipelineLandingSimulator()


def _solve(end_height_m: float):
    pipeline = SwingBallFlightPipeline(flight_simulator=_FixedFlight(end_height_m))
    return SwingOptimizer(pipeline=pipeline).solve(
        FlightTarget(carry_m=_CARRY_M),
        ClubPreset.driver(),
        controls=OptimizationControls(max_iterations=2, timeout_s=30.0),
    )


def test_landing_simulator_refuses_a_flight_still_in_the_air(monkeypatch) -> None:
    simulate = _landing_simulator(monkeypatch, _FixedFlight(12.0))
    with pytest.raises(ValueError, match="driver.*before landing"):
        simulate(_DRIVER_ROW, "driver", (0.0, 0.0))


@pytest.mark.parametrize("end_x_m", [_CARRY_M, 90.0])
def test_landing_simulator_keeps_a_flight_that_lands(monkeypatch, end_x_m) -> None:
    """A ball blown back by the wind (90 m after 100 m) still has a landing point."""
    simulate = _landing_simulator(monkeypatch, _FixedFlight(0.0, end_x_m))
    landing = simulate(_DRIVER_ROW, "driver", (0.0, 0.0))
    np.testing.assert_allclose(landing, [[end_x_m / 0.9144, 0.0]])


def test_optimizer_does_not_converge_on_a_flight_still_in_the_air() -> None:
    diagnostics = _solve(12.0).diagnostics
    assert not diagnostics.converged
    assert "before landing" in diagnostics.message


def test_optimizer_converges_on_a_flight_that_lands() -> None:
    assert _solve(0.0).diagnostics.converged


def test_optimizer_prefers_a_valid_flight_over_a_closer_invalid_one() -> None:
    """The first swing misses the target but lands; later ones only look exact."""

    class _FirstLands:
        def __init__(self) -> None:
            self.calls = 0

        def run(self, swing):
            self.calls += 1
            first = self.calls == 1
            flight = _FixedFlight(0.0, 150.0) if first else _FixedFlight(12.0)
            return SwingBallFlightPipeline(flight_simulator=flight).run(swing)

    pipeline = _FirstLands()
    result = SwingOptimizer(pipeline=pipeline).solve(
        FlightTarget(carry_m=_CARRY_M), ClubPreset.driver()
    )
    assert pipeline.calls > 1
    assert result.pipeline_result is not None
    assert result.pipeline_result.carry_m == pytest.approx(150.0)
    assert not result.diagnostics.converged
