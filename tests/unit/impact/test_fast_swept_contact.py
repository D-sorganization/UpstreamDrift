"""Analytic strikes shorter than one sweep subdivision."""

import math

import numpy as np
import pytest

from src.shared.python.impact import (
    FaceSample,
    impact_event_from_samples,
    sweep_face_ball_contact,
)
from src.shared.python.model_appearance.ball import BALL_RADIUS_M

pytestmark = pytest.mark.unit
FACE_RADIUS = 0.045
BALL = np.zeros(3)


def _pose(t: float, x: float, y: float = 0, yaw: float = 0) -> FaceSample:
    return FaceSample(
        t,
        np.array([x, y, 0.0]),
        np.array([math.cos(yaw), math.sin(yaw), 0.0]),
        FACE_RADIUS,
    )


@pytest.mark.parametrize("substeps", [1, 16, 64])
@pytest.mark.parametrize("offset", [0.0, FACE_RADIUS + 0.020])
def test_fast_strike_locates_the_entry_instead_of_missing_both_crossings(
    offset: float, substeps: int
) -> None:
    before, after = _pose(0, -0.425, offset), _pose(0.016, 0.375, offset)
    hit = sweep_face_ball_contact(before, after, ball_centre_m=BALL, substeps=substeps)
    assert hit is not None
    lateral_gap = max(0, offset - FACE_RADIUS)
    entry = (0.425 - math.sqrt(BALL_RADIUS_M**2 - lateral_gap**2)) / 0.8
    assert abs(hit.fraction_in_interval - entry) <= 1e-9
    assert abs(hit.time_s - entry * 0.016) < 2e-11
    assert abs(np.linalg.norm(hit.contact_point_m) - BALL_RADIUS_M) < 1e-9
    assert hit.closing_speed_mps > 0


def test_interpolated_normal_also_detects_a_between_probe_strike() -> None:
    before, after = _pose(0, -0.425, yaw=-0.1), _pose(0.016, 0.375, yaw=0.1)
    hit = sweep_face_ball_contact(before, after, ball_centre_m=BALL)
    assert hit is not None
    assert 0.5 < hit.fraction_in_interval < 0.425 / 0.8
    assert abs(np.linalg.norm(hit.contact_point_m) - BALL_RADIUS_M) < 1e-9


def test_fast_miss_just_past_the_rim_remains_a_miss() -> None:
    offset = FACE_RADIUS + BALL_RADIUS_M + 1e-7
    before, after = _pose(0, -0.425, offset), _pose(0.016, 0.375, offset)
    assert sweep_face_ball_contact(before, after, ball_centre_m=BALL) is None


def test_fast_centre_strike_reaches_the_impulse_and_launch_checks() -> None:
    event = impact_event_from_samples(_pose(0, -0.425), _pose(0.016, 0.375), BALL)
    assert event is not None
    assert event.contact.closing_speed_mps == pytest.approx(50.0)
    assert event.launch.verified


def test_boolean_is_not_a_subdivision_count() -> None:
    with pytest.raises(ValueError, match="substeps"):
        sweep_face_ball_contact(
            _pose(0, -0.425), _pose(0.016, 0.375), ball_centre_m=BALL, substeps=True
        )


def test_tilted_rim_connects_before_the_nearest_centre_passes() -> None:
    # At x=0 the perpendicular distance to the plane is 40/sqrt(2) mm,
    # outside the ball. The leading rim reached the ball earlier.
    y, yaw = 0.04, math.pi / 4
    hit = sweep_face_ball_contact(
        _pose(0, -0.4, y, yaw),
        _pose(0.016, 0.4, y, yaw),
        ball_centre_m=BALL,
        substeps=1,
    )
    rim = FACE_RADIUS / math.sqrt(2)
    entry_x = -rim - math.sqrt(BALL_RADIUS_M**2 - (y - rim) ** 2)
    assert hit is not None
    assert abs(hit.fraction_in_interval - (entry_x + 0.4) / 0.8) <= 1e-9
