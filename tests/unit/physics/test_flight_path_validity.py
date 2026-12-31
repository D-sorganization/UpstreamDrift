"""Synthetic flight paths at the landing validity boundary."""

import math

import numpy as np
import pytest

from src.shared.python.physics.ball_flight_validity import (
    assess_trajectory_validity,
    ends_on_ground,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("row", [0, 1, 2])
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_nonfinite_coordinates_never_qualify_a_landing(
    row: int, axis: int, value: float
) -> None:
    path = np.array([[0.0, 0, 0], [5.0, 0, 2], [10.0, 0, 0]])
    path[row, axis] = value
    verdict = assess_trajectory_validity(path)
    assert not verdict.valid
    assert "before landing" in verdict.invalid_reason
    if row == 2:
        assert not ends_on_ground(path)


@pytest.mark.parametrize("distance", [10, 2**54])
def test_unsigned_coordinates_cannot_hide_reversals(distance: int) -> None:
    path = np.array(
        [[0, 0, 0], [distance, 0, 2], [distance - 1, 0, 0]], dtype=np.uint64
    )
    verdict = assess_trajectory_validity(path)
    assert not verdict.valid
    assert "down-range reverses" in verdict.invalid_reason


@pytest.mark.parametrize("bad_limit", [True, math.inf, math.nan, 10**400, -1])
def test_azimuth_limit_must_be_a_real_finite_angle(bad_limit: float) -> None:
    with pytest.raises(ValueError, match="azimuth"):
        assess_trajectory_validity(
            np.array([[0, 0, 0], [1, 8, 0]]), max_landing_azimuth_deg=bad_limit
        )


def test_preserves_ground_and_reversal_roundoff_allowances() -> None:
    path = np.array([[0, 0, 0], [10.0, 0, 5], [10.0 - 0.5e-6, 0, 0.5e-6]])
    assert ends_on_ground(path)
    assert assess_trajectory_validity(path).valid
    path[-1, 2] = -0.05
    assert assess_trajectory_validity(path).valid
