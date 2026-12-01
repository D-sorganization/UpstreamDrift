"""#16120: the replay ball rests on the ground or a legal tee, never buried.

``ImpactForce.at_address`` centres the ball at the address face-centre height.
Its tee height (face-centre z minus ball radius minus the lane's ground) must
lie in ``[0, MAX_TEE_HEIGHT_M]``: below zero the ball is in the ground, above
the Rules of Golf 4 in tee no legal tee holds it. Out of range fails closed,
naming the measured height; the ball is never moved to fit.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.model_appearance.ball import BALL_RADIUS_M, MAX_TEE_HEIGHT_M
from src.shared.python.motion_matching.impact_force import ImpactForce

pytestmark = pytest.mark.unit

GROUND_M = 0.00026  # driver capture lane ground


def _plan() -> ImpactForce:
    return ImpactForce(
        frame="face",
        point_in_frame=np.zeros(3),
        axis_in_frame=np.array([0.0, -1.0, 0.0]),
        t_start_s=1.0,
        swing_span_s=(0.0, 2.0),
    )


def _poses(face_z_m: float):  # noqa: ANN202
    pose = np.eye(4)
    pose[:3, 3] = (0.15, 0.03, face_z_m)
    return lambda _q: {"face": pose}


def test_max_tee_is_the_rules_of_golf_four_inches() -> None:
    assert abs(MAX_TEE_HEIGHT_M - 0.1016) < 1e-12


@pytest.mark.parametrize(
    "face_z_m",
    [GROUND_M + BALL_RADIUS_M, 0.04, 0.1099, GROUND_M + BALL_RADIUS_M + 0.1016],
)
def test_teed_ball_keeps_the_face_height_and_clears_the_ground(face_z_m: float) -> None:
    plan = _plan().at_address(np.zeros(1), _poses(face_z_m), ground_height_m=GROUND_M)
    ball = np.asarray(plan.ball_centre_m)
    assert ball[2] == pytest.approx(face_z_m)
    assert ball[2] - BALL_RADIUS_M >= GROUND_M - 1e-12


def test_a_face_below_the_resting_ball_fails_closed() -> None:
    """The driver run without --fix-club-markers: face centre at -5.6 mm."""
    with pytest.raises(ValueError, match="below the ground"):
        _plan().at_address(np.zeros(1), _poses(-0.0056), ground_height_m=GROUND_M)


@pytest.mark.parametrize(
    "face_z_m",
    [
        0.1279,  # committed anthro_driver_seeds Capture-A receipt: 106.3 mm tee
        0.1704,  # canonical rerun at 832f01c9e2: 148.8 mm tee
    ],
)
def test_a_ball_above_a_legal_tee_fails_closed(face_z_m: float) -> None:
    with pytest.raises(ValueError, match="Rules of Golf"):
        _plan().at_address(np.zeros(1), _poses(face_z_m), ground_height_m=GROUND_M)
