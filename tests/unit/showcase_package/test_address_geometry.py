"""Ball, tee and clubhead at address (#18407)."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.showcase_package import address_geometry as ag

pytestmark = pytest.mark.unit

RB = ag.BALL_RADIUS_M


def box(lo, hi):
    return np.array(
        [
            [x, y, z]
            for x in (lo[0], hi[0])
            for y in (lo[1], hi[1])
            for z in (lo[2], hi[2])
        ]
    )


DRIVER = box((-0.065, -0.044, 0.035), (0.098, 0.088, 0.109))
IRON = box((-0.058, 0.136, 0.002), (0.060, 0.176, 0.074))


def test_old_driver_ball_on_turf_under_the_head_fails() -> None:
    problems = ag.check_address_geometry("driver", (0.0, 0.0, RB), DRIVER)
    assert any("overlap" in p for p in problems)
    assert any("tee" in p for p in problems)


def test_placed_driver_ball_is_teed_ahead_of_the_face() -> None:
    ball = ag.address_ball("driver", DRIVER)
    assert ag.check_address_geometry("driver", ball.tolist(), DRIVER) == []
    assert ball[1] < DRIVER[:, 1].min() - RB  # target is -y
    assert 0.035 <= ball[2] - RB <= 0.055


def test_iron_ball_stays_on_turf_with_face_behind() -> None:
    assert ag.check_address_geometry("iron", (0.0, 0.0, RB), IRON) == []
    assert ag.check_address_geometry("iron", (0.0, 0.0, 0.07), IRON)


def test_clubhead_too_far_or_beside_the_ball_fails() -> None:
    far = IRON + [0.0, 0.2, 0.0]
    assert any(
        "behind" in p for p in ag.check_address_geometry("iron", (0, 0, RB), far)
    )
    beside = IRON + [0.3, 0.0, 0.0]
    assert any(
        "beside" in p for p in ag.check_address_geometry("iron", (0, 0, RB), beside)
    )


def test_unknown_club_and_empty_head_are_rejected() -> None:
    with pytest.raises(ValueError):
        ag.address_ball("putter", IRON)
    with pytest.raises(ValueError):
        ag.check_address_geometry("iron", (0, 0, RB), np.empty((0, 3)))


def test_clubhead_is_read_from_the_export_and_a_bad_address_raises() -> None:
    static = {"geoms": [{"name": ag.HEAD_GEOM, "verts": IRON.tolist()}]}
    turn = np.eye(3).reshape(1, 9)
    head = ag.clubhead_at(static, np.array([[0.0, 0.01, 0.0]]), turn)
    np.testing.assert_allclose(head, IRON + [0.0, 0.01, 0.0])
    with pytest.raises(ValueError, match="no clubhead"):
        ag.clubhead_at({"geoms": []}, np.empty((0, 3)), np.empty((0, 9)))
    ag.require_address_geometry("iron", (0.0, 0.0, RB), head)
    with pytest.raises(ValueError, match="overlaps"):
        ag.require_address_geometry("driver", (0.0, 0.0, RB), DRIVER)
