"""#16120: the replay ball rests on the ground or a legal tee, never buried.

The address ball is centred at the face-centre height (the ``capture_impact``
convention), so its bottom sits ``tee = face-centre z - R - ground`` above the
lane's calibrated ground. A legal replay needs 0 <= tee <= MAX_TEE_HEIGHT_M
(the Rules of Golf maximum tee length, 4 in); below zero the ball is buried,
above it no legal tee holds it. The guard names the measured tee height and
never moves the ball.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.model_appearance.ball import (
    BALL_RADIUS_M,
    MAX_TEE_HEIGHT_M,
    address_tee_height_m,
    ball_position_at_address,
    teed_ball_at_address,
)

pytestmark = pytest.mark.unit

GROUND_M = 0.00026  # driver-capture lane ground (+0.26 mm, #16120)
NORMAL = np.array([1.0, 0.0, 0.0])


def _face(z_m: float) -> np.ndarray:
    return np.array([0.0, 0.0, z_m])


def test_max_tee_height_is_the_rules_of_golf_four_inches() -> None:
    assert pytest.approx(0.1016) == MAX_TEE_HEIGHT_M


def test_address_tee_height_is_the_ball_bottom_clearance() -> None:
    tee = address_tee_height_m(_face(0.05), GROUND_M)
    assert tee == pytest.approx(0.05 - BALL_RADIUS_M - GROUND_M)


@pytest.mark.parametrize(
    ("face_z_m", "ground_m", "expected_m"),
    [
        (0.0, 0.0, -BALL_RADIUS_M),
        (GROUND_M + BALL_RADIUS_M, GROUND_M, 0.0),
        (0.1099, GROUND_M, 0.1099 - BALL_RADIUS_M - GROUND_M),
    ],
)
def test_address_tee_height_uses_the_given_ground_plane(
    face_z_m: float, ground_m: float, expected_m: float
) -> None:
    assert address_tee_height_m(_face(face_z_m), ground_m) == pytest.approx(expected_m)


@pytest.mark.parametrize("face, ground", [([0, 0], 0.0), ([0, 0, np.nan], 0.0)])
def test_address_tee_height_rejects_bad_inputs(face, ground) -> None:
    with pytest.raises(ValueError):
        address_tee_height_m(face, ground)


def test_address_tee_height_rejects_a_non_finite_ground() -> None:
    with pytest.raises(ValueError, match="ground_height_m"):
        address_tee_height_m(_face(0.05), float("nan"))


def test_teed_ball_keeps_the_face_centre_height_and_never_moves() -> None:
    for face_z in (GROUND_M + BALL_RADIUS_M, 0.05, 0.1099):
        ball = teed_ball_at_address(_face(face_z), NORMAL, ground_height_m=GROUND_M)
        assert ball[2] == pytest.approx(face_z)
        np.testing.assert_allclose(
            ball,
            ball_position_at_address(
                _face(face_z), NORMAL, ground_height_m=face_z - BALL_RADIUS_M
            ),
        )


def test_a_buried_ball_raises_and_names_the_measured_tee() -> None:
    """Driver run without the club-marker calibration: centre at -5.6 mm."""
    with pytest.raises(ValueError, match=r"-27\.2 mm.*buried"):
        teed_ball_at_address(_face(-0.0056), NORMAL, ground_height_m=GROUND_M)


def test_a_floating_ball_raises_and_names_the_measured_tee() -> None:
    """Driver run at 832f01c9e2: centre at +170.4 mm, no legal tee holds it."""
    with pytest.raises(ValueError, match=r"\+148\.8 mm.*legal tee"):
        teed_ball_at_address(_face(0.1704), NORMAL, ground_height_m=GROUND_M)


def test_the_bounds_are_inclusive() -> None:
    on_ground = teed_ball_at_address(
        _face(GROUND_M + BALL_RADIUS_M), NORMAL, ground_height_m=GROUND_M
    )
    assert on_ground[2] == pytest.approx(GROUND_M + BALL_RADIUS_M)
    at_limit = teed_ball_at_address(
        _face(GROUND_M + BALL_RADIUS_M + MAX_TEE_HEIGHT_M),
        NORMAL,
        ground_height_m=GROUND_M,
    )
    assert at_limit[2] == pytest.approx(GROUND_M + BALL_RADIUS_M + MAX_TEE_HEIGHT_M)


@pytest.mark.parametrize("offset_m", [-1e-4, MAX_TEE_HEIGHT_M + 1e-4])
def test_just_outside_the_bounds_raises(offset_m: float) -> None:
    rest_m = GROUND_M + BALL_RADIUS_M
    with pytest.raises(ValueError, match="tee height"):
        teed_ball_at_address(_face(rest_m + offset_m), NORMAL, ground_height_m=GROUND_M)


def test_rejects_a_non_finite_ground() -> None:
    with pytest.raises(ValueError, match="ground_height_m"):
        teed_ball_at_address(_face(0.05), NORMAL, ground_height_m=float("inf"))
