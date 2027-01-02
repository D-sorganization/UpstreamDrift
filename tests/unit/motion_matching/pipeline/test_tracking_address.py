"""Address regression for the iron tracking reference (#13757)."""

import numpy as np
import pytest

from src.shared.python.model_appearance.ball import (
    BALL_RADIUS_M,
    MAX_TEE_HEIGHT_M,
    address_tee_height_m,
    teed_ball_at_address,
)
from src.shared.python.motion_matching.pipeline.address_club import ground_floating_iron
from src.shared.python.motion_matching.pipeline.constants import TRACKING_CUTOFF_HZ

pytestmark = pytest.mark.unit


def _tee(q: np.ndarray) -> float:
    return address_tee_height_m(q, 0.0)


@pytest.mark.parametrize("calibrated", [0.002, -0.003])
def test_floating_iron_returns_to_address_without_moving_later_swing(
    calibrated: float,
) -> None:
    times = np.linspace(0, 1, 101)
    track = np.tile([1.0, 0.0, BALL_RADIUS_M + 0.1044], (len(times), 1))
    address = np.array([1.0, 0.0, BALL_RADIUS_M + calibrated])
    normal = np.array([1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="floating"):
        teed_ball_at_address(track[0], normal, ground_height_m=0.0)
    fixed = ground_floating_iron(track, times, address, _tee)
    teed_ball_at_address(fixed[0], normal, ground_height_m=0.0)
    assert _tee(fixed[0]) == pytest.approx(max(calibrated, 0.0))
    assert fixed[1, 2] < fixed[2, 2] < track[0, 2]
    later = times >= 1 / TRACKING_CUTOFF_HZ
    np.testing.assert_array_equal(fixed[later], track[later])
    assert _tee(track[0]) == pytest.approx(0.1044)


@pytest.mark.parametrize("height", [-0.005, 0, 0.05, MAX_TEE_HEIGHT_M])
def test_legal_or_buried_address_is_untouched(height: float) -> None:
    track = np.tile([0, 0, BALL_RADIUS_M + height], (2, 1))
    assert ground_floating_iron(track, np.arange(2), np.zeros(3), _tee) is track
