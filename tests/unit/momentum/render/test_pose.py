"""Tests for avatar poses (synthetic only)."""

import numpy as np
import pytest

from src.shared.python.momentum.render.pose import (
    EVENTS,
    group_of,
    load_pose,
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
