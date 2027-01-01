"""Tests for the momentum overlays (synthetic data only)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.momentum.overlays import (
    CONNECTOR_PAIRS,
    SegmentVisibility,
    SteeringWheel,
    joint_connectors,
    moment_arc,
    shoulder_board,
    shoulder_series,
)

pytestmark = pytest.mark.unit


def _rot_z(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array(
        [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]]
    )


def test_visibility_alpha_levels_and_immutability():
    base = SegmentVisibility()
    assert base.alpha("torso") == 1.0
    picked = base.highlight("arm", "club").hide("head")
    assert (picked.alpha("arm"), picked.alpha("torso")) == (1.0, 0.2)
    assert picked.alpha("head") == 0.0
    assert base.alpha("head") == 1.0
    assert picked.show("head").alpha("head") == 0.2


def test_visibility_rejects_bad_input():
    with pytest.raises(ValueError):
        SegmentVisibility(dim_alpha=1.5)
    with pytest.raises(ValueError):
        SegmentVisibility().highlight("")


def test_board_passes_both_shoulders_and_lies_in_shoulder_plane():
    left, right, base = (-0.2, 0, 1.4), (0.2, 0, 1.4), (0, 0, 0.9)
    board = shoulder_board(left, right, base)
    np.testing.assert_allclose(board.center, (0, 0, 1.4))
    np.testing.assert_allclose(board.normal, (0, 0, 1), atol=1e-12)
    assert np.linalg.norm(board.outline - board.center, axis=1).max() > 0.2
    np.testing.assert_allclose(
        (board.outline - board.center) @ board.normal, 0, atol=1e-12
    )
    assert board.faces.shape == (len(board.outline), 3)
    assert board.vertices.shape == (len(board.outline) + 1, 3)


def test_board_rejects_degenerate_geometry():
    with pytest.raises(ValueError):
        shoulder_board((0, 0, 1), (0, 0, 1), (0, 0, 0))
    with pytest.raises(ValueError):
        shoulder_board((-1, 0, 0), (1, 0, 0), (0, 0, 0))
    with pytest.raises(ValueError):
        shoulder_board((-1, 0, 1), (1, 0, 1), (0, 0, 0), overhang=np.nan)


def test_shoulder_series_turn_is_unwrapped_and_relative_to_address():
    angles = np.linspace(0, 270, 10)
    lead = np.array([_rot_z(a) @ (0.2, 0, 0) for a in angles])
    trail = -lead
    series = shoulder_series(lead, trail)
    np.testing.assert_allclose(series.turn_deg, angles, atol=1e-9)
    np.testing.assert_allclose(series.tilt_deg, 0, atol=1e-9)
    raised = shoulder_series(lead + (0, 0, 0.2), trail)
    assert raised.tilt_deg[0] == pytest.approx(np.degrees(np.arctan2(0.2, 0.4)))


def test_connectors_cover_five_left_right_pairs():
    joints = {
        f"{s}_{j}": (i, k, 0.0)
        for i, j in enumerate(CONNECTOR_PAIRS)
        for k, s in enumerate(("left", "right"))
    }
    assert [c.name for c in joint_connectors(joints)] == list(CONNECTOR_PAIRS)
    assert len(joint_connectors(joints, ["hips"])) == 1
    with pytest.raises(ValueError):
        joint_connectors({}, ["hips"])
    with pytest.raises(ValueError):
        joint_connectors(joints, ["ankles"])


def _wheel(**kwargs: float) -> SteeringWheel:
    return SteeringWheel.at_address(
        wrist_mid=(0, 0, 1.0),
        wrist_rotation=np.eye(3),
        grip_center=(0, 0.05, 0.95),
        shaft_axis=(0, 0, -1),
        **kwargs,
    )


def test_wheel_is_rigid_to_the_wrists():
    wheel, rot = _wheel(), _rot_z(40)
    at_address = wheel.pose((0, 0, 1.0), np.eye(3))
    np.testing.assert_allclose(at_address.center, (0, 0.05, 0.95))
    assert at_address.steer_deg == pytest.approx(0)
    moved = wheel.pose((1, 2, 3), rot)
    np.testing.assert_allclose(moved.center, (1, 2, 3) + rot @ (0, 0.05, -0.05))
    # Wheel axis points down the shaft, so +z rotation steers negatively.
    assert moved.steer_deg == pytest.approx(-40)
    assert moved.tilt_deg == pytest.approx(0, abs=1e-6)
    radii = np.linalg.norm(moved.rim - moved.center, axis=1)
    np.testing.assert_allclose(radii, wheel.radius)
    np.testing.assert_allclose((moved.rim - moved.center) @ moved.axis, 0, atol=1e-12)
    assert moved.spokes.shape == (3, 2, 3)


def test_wheel_rejects_non_rotation():
    with pytest.raises(ValueError):
        _wheel().pose((0, 0, 0), 2 * np.eye(3))
    with pytest.raises(ValueError):
        _wheel(radius=np.inf)


def test_moment_arc_follows_right_hand_rule_and_handles_missing():
    arc = moment_arc((0, 0, 1), (0, 0, 20.0), reference=40.0)
    assert arc.label == "both hands combined: 20 N·m"
    first, second = arc.points[0] - (0, 0, 1), arc.points[1] - (0, 0, 1)
    assert np.cross(first, second)[2] > 0
    assert moment_arc((0, 0, 1), None, reference=40.0) is None
    assert moment_arc((0, 0, 1), (0, 0, 0), reference=40.0) is None
    with pytest.raises(ValueError):
        moment_arc((0, 0, 1), (0, 0, 1), reference=np.inf)
