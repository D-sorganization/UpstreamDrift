"""Unit tests for the Tiger 2000 broadcast-facing authority (#16056).

The shipped #15837 showcase put the MuJoCo golfer's back to a broadcast that
shows his front, because the camera azimuth came from a sign note measured
backwards. These tests bind the convention to the azimuth table measured from
MuJoCo's own free camera and to the facing read off the pinned observation.
"""

from __future__ import annotations

import math

import pytest

from src.shared.python.shadow_tracker import tiger_facing as tf

pytestmark = pytest.mark.unit

#: measured unit forward-lean axis of the pinned sized/tiger_woods address pose
AXIS = (-0.99936, 0.03648)


@pytest.mark.parametrize(
    ("az", "right", "view"),
    [
        (0.0, (0.0, -1.0), (1.0, 0.0)),
        (90.0, (1.0, 0.0), (0.0, 1.0)),
        (180.0, (0.0, 1.0), (-1.0, 0.0)),
        (-90.0, (-1.0, 0.0), (0.0, -1.0)),
    ],
)
def test_axes_match_the_measured_free_camera(
    az: float, right: tuple[float, float], view: tuple[float, float]
) -> None:
    """right = (sin az, -cos az) and view = (cos az, sin az), as measured."""
    assert tf.screen_right_xy(az) == pytest.approx(right, abs=1e-12)
    assert tf.camera_view_xy(az) == pytest.approx(view, abs=1e-12)


def test_camera_basis_is_orthonormal() -> None:
    """The projection basis is orthonormal and agrees with the measured axes."""
    rows = tf.camera_basis_deg(37.5, -12.0)
    for i, row in enumerate(rows):
        for j, other in enumerate(rows):
            overlap = sum(a * b for a, b in zip(row, other, strict=True))
            assert overlap == pytest.approx(1.0 if i == j else 0.0, abs=1e-12)
    assert rows[2][:2] == pytest.approx(
        [math.cos(math.radians(-12.0)) * v for v in tf.camera_view_xy(37.5)], abs=1e-12
    )
    assert rows[0] == pytest.approx(tf.screen_right_xy(37.5) + (0.0,), abs=1e-12)


@pytest.mark.parametrize("facing", ("left", "right"))
def test_selected_azimuth_shows_the_front_on_the_requested_side(facing: str) -> None:
    """Each selection satisfies both broadcast predicates, never either alone."""
    az = tf.facing_camera_azimuth_deg(AXIS, facing)
    assert tf.screen_facing(AXIS, az) == facing
    assert tf.shows_face(AXIS, az) is True
    tf.assert_matches_source(AXIS, az, facing)
    assert -1.0 < math.cos(math.radians(az - tf.facing_azimuth_deg(AXIS))) < 0.0


def test_a_half_turn_shows_the_back_and_is_rejected() -> None:
    """The #15837 defect class: half a turn keeps an edge but loses the front."""
    az = tf.facing_camera_azimuth_deg(AXIS, "right")
    reversed_az = (az + 180.0) % 360.0
    assert tf.shows_face(AXIS, reversed_az) is False
    assert tf.screen_facing(AXIS, reversed_az) == "left"
    with pytest.raises(ValueError, match="back"):
        tf.assert_matches_source(AXIS, reversed_az, "right")
    with pytest.raises(ValueError, match="faces screen left"):
        tf.assert_matches_source(AXIS, az, "left")


def test_source_facing_comes_from_the_measured_forward_lean() -> None:
    """At address the head sits ahead of the pelvis, in the facing direction."""
    assert tf.source_facing_from_forward_lean((668.5, 217.6), (525.0, 358.4)) == "right"
    assert tf.source_facing_from_forward_lean((525.0, 217.6), (668.5, 358.4)) == "left"
    with pytest.raises(ValueError, match="no horizontal offset"):
        tf.source_facing_from_forward_lean((600.0, 217.6), (600.4, 358.4))


def test_pinned_address_observation_faces_screen_right() -> None:
    """The frozen MediaPipe observation for frame-1081080 is the facing evidence."""
    nose = 0.5222476124763489 * 1280.0
    hips = (0.40840840339660645 + 0.41183581948280334) / 2.0 * 1280.0
    facing = tf.source_facing_from_forward_lean((nose, 0.0), (hips, 0.0))
    assert facing == "right"
    az = tf.facing_camera_azimuth_deg(AXIS, facing)
    assert az == pytest.approx(312.91, abs=0.05)
    tf.assert_matches_source(AXIS, az, facing)


@pytest.mark.parametrize("bad", [(0.0, 0.0), (float("nan"), 1.0), (1e-12, 0.0)])
def test_degenerate_facing_axis_fails_closed(bad: tuple[float, float]) -> None:
    """A facing axis with no horizontal extent cannot select a camera side."""
    with pytest.raises(ValueError, match="must be finite|horizontal facing axis"):
        tf.facing_azimuth_deg(bad)
