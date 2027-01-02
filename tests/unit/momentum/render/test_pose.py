"""Tests for avatar poses (synthetic only)."""

import numpy as np
import pytest

from src.shared.python.momentum.render.pose import (
    BUTT_BEYOND_LEAD_HAND_M,
    EVENTS,
    GRIP_RADIUS_M,
    group_of,
    load_pose,
    radius_of,
    synthetic_pose,
)

pytestmark = pytest.mark.unit


def test_synthetic_pose_covers_every_group_and_event() -> None:
    pose = synthetic_pose(61)
    assert {group_of(name) for name in pose.segments} == {
        "legs",
        "hips",
        "torso",
        "arms",
        "club",
    }
    assert list(EVENTS) == list(pose.events)
    assert pose.ends("pelvis", 0)[0].shape == (3,)


def test_unknown_body_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown"):
        group_of("tail")


def test_archive_round_trip(tmp_path) -> None:
    joints = np.array(["pelvis", "thorax", "head"])
    path = tmp_path / "a.npz"
    np.savez(
        path,
        joint_child=joints,
        joint_parent=np.array(["ground", "pelvis", "thorax"]),
        joint_pos=np.zeros((4, 3, 3)) + np.arange(3)[None, :, None],
        body_names=joints,
        body_com=np.ones((4, 3, 3)) * 5,
        t=np.linspace(-1, 0, 4),
        face_pos=np.zeros((4, 3)),
        ev_names=np.array(EVENTS),
        ev_frames=np.array([1.0, 2.2, 3.0]),
    )
    pose = load_pose(path)
    start, end = pose.ends("pelvis", 1)
    assert start[0] == 0 and end[0] == 1
    assert pose.ends("head", 1)[1][0] == 5
    assert pose.events["delivery"] == 2


def test_clubhead_body_is_club_not_head() -> None:
    assert group_of("shaft_4_head") == "club"


def _grip_archive(path, **extra) -> None:
    children = ["l_forearm", "hands_grip", "shaft_1", "r_forearm", "r_wrist_link"]
    parents = ["ground", "l_forearm", "hands_grip", "ground", "r_forearm"]
    # joint heights along z: lead wrist 0.80, flexible shaft from 0.50
    heights = np.array([0.95, 0.80, 0.50, 0.90, 0.72])
    positions = np.zeros((4, 5, 3))
    positions[:, :, 2] = heights
    np.savez(
        path,
        joint_child=np.array(children),
        joint_parent=np.array(parents),
        joint_pos=positions,
        body_names=np.array(children),
        body_com=np.zeros((4, 5, 3)),
        t=np.linspace(-1, 0, 4),
        face_pos=np.zeros((4, 3)),
        ev_names=np.array(EVENTS),
        ev_frames=np.array([1.0, 2.0, 3.0]),
        **extra,
    )


def test_hands_grip_body_is_drawn_as_two_hands_and_a_rigid_grip(tmp_path) -> None:
    path = tmp_path / "g.npz"
    hand = {
        "lead_hand_com": np.tile([0.0, 0.0, 0.75], (4, 1)),
        "trail_hand_com": np.tile([0.0, 0.0, 0.69], (4, 1)),
    }
    _grip_archive(path, **hand)
    pose = load_pose(path)
    assert not {"hands_grip", "r_wrist_link"} & set(pose.segments)
    # each hand runs from its own wrist to its own centre, not to the shaft
    for name, wrist, centre in (
        ("lead_hand", 0.80, 0.75),
        ("trail_hand", 0.72, 0.69),
    ):
        start, end = pose.ends(name, 0)
        assert (start[2], end[2]) == pytest.approx((wrist, centre))
        assert group_of(name) == "arms"
    start, butt = pose.ends("club_grip", 0)
    assert start[2] == pytest.approx(0.50)
    assert butt[2] == pytest.approx(0.75 + BUTT_BEYOND_LEAD_HAND_M)
    assert group_of("club_grip") == "club"
    assert radius_of("club_grip") == GRIP_RADIUS_M < radius_of("lead_hand")
    assert radius_of("lead_hand") < radius_of("l_forearm")
    # the shaft stays the first club segment (the steering wheel reads it)
    assert next(n for n in pose.segments if group_of(n) == "club") == "shaft_1"


def test_grip_body_without_hand_centres_is_rejected(tmp_path) -> None:
    path = tmp_path / "g.npz"
    _grip_archive(path)
    with pytest.raises(ValueError, match="lead_hand_com"):
        load_pose(path)
