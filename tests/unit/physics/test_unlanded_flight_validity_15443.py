"""A flight cut off in the air has no carry and must not read as valid (#15443).

The flight integration stops at ``max_flight_time`` even when the ball has not
come down. Its last point is then a mid-air position, not a landing.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.shared.python.physics.ball_flight_validity import assess_trajectory_validity
from src.shared.python.physics.ball_launch_conditions import TrajectoryPoint
from src.shared.python.physics.swing_ball_flight_pipeline import (
    SwingBallFlightPipeline,
    SwingState,
)

pytestmark = pytest.mark.unit


def _path(end_height_m: float) -> np.ndarray:
    return np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 30.0], [200.0, 0.0, end_height_m]])


class _FixedFlight:
    """Flight simulator stub that returns one prescribed path."""

    def __init__(self, path: np.ndarray) -> None:
        self._path = path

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


def _driver_swing() -> SwingState:
    loft = math.radians(10.5)
    return SwingState(
        clubhead_velocity=np.array([49.2, 0.0, 0.0]),
        clubhead_angular_velocity=np.zeros(3),
        clubhead_orientation=np.array([math.cos(loft), 0.0, math.sin(loft)]),
    )


@pytest.mark.parametrize("end_height_m", [12.0, 0.01, math.nan])
def test_path_that_never_lands_is_invalid(end_height_m: float) -> None:
    verdict = assess_trajectory_validity(_path(end_height_m))
    assert not verdict.valid
    assert "before landing" in verdict.invalid_reason


@pytest.mark.parametrize("end_height_m", [0.0, 1e-12, -0.05])
def test_path_that_reaches_the_ground_is_valid(end_height_m: float) -> None:
    """Interpolated landings and the kernel's last step below ground both pass."""
    assert assess_trajectory_validity(_path(end_height_m)).valid


def test_pipeline_flags_a_flight_cut_off_in_the_air() -> None:
    simulator = _FixedFlight(_path(12.0))
    result = SwingBallFlightPipeline(flight_simulator=simulator).run(_driver_swing())
    assert result.metadata["flight_valid"] is False
    assert "before landing" in result.metadata["flight_invalid_reason"]
