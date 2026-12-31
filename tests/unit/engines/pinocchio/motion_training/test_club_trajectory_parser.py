"""Sampling a synthetic club path with irregularly spaced observations."""

import numpy as np
import pytest

from src.engines.physics_engines.pinocchio.python.motion_training.club_trajectory_parser import (
    ClubFrame,
    ClubTrajectory,
    SwingEventMarkers,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def trajectory() -> ClubTrajectory:
    frames = []
    for i, time in enumerate((-0.25, 0.0, 0.5)):
        rotation = np.roll(np.eye(3), i, axis=0)
        grip = np.array([2 * time, 0.0, 1.0])
        frames.append(
            ClubFrame(
                time=time,
                sample_index=40 + i,
                grip_position=grip,
                grip_rotation=rotation,
                club_face_position=grip + [0.0, 0.0, -1.0],
                club_face_rotation=rotation.T,
            )
        )
    return ClubTrajectory(frames, SwingEventMarkers(impact=41))


def test_exact_impact_matches_recorded_event(trajectory: ClubTrajectory) -> None:
    impact = trajectory.get_event_frame("impact")
    assert impact is not None
    sampled = trajectory.get_frame_at_time(impact.time)
    assert sampled.sample_index == impact.sample_index
    np.testing.assert_array_equal(sampled.grip_rotation, impact.grip_rotation)
    np.testing.assert_array_equal(sampled.club_face_rotation, impact.club_face_rotation)


@pytest.mark.parametrize(
    ("time", "nearest"), [(-0.0625, 1), (0.125, 1), (0.25, 1), (0.375, 2)]
)
def test_linear_positions_and_nearest_recorded_orientations(
    trajectory: ClubTrajectory, time: float, nearest: int
) -> None:
    sampled = trajectory.get_frame_at_time(time)
    observed = trajectory.frames[nearest]
    assert sampled.time == time
    np.testing.assert_allclose(sampled.grip_position, [2 * time, 0, 1])
    np.testing.assert_allclose(sampled.club_face_position, [2 * time, 0, 0])
    np.testing.assert_array_equal(sampled.grip_rotation, observed.grip_rotation)
    np.testing.assert_array_equal(
        sampled.club_face_rotation, observed.club_face_rotation
    )
    assert sampled.sample_index == observed.sample_index


def test_outside_range_clamps_to_endpoint_even_for_one_frame(
    trajectory: ClubTrajectory,
) -> None:
    assert trajectory.get_frame_at_time(-1.0) is trajectory.frames[0]
    assert trajectory.get_frame_at_time(1.0) is trajectory.frames[-1]
    single = ClubTrajectory(trajectory.frames[1:2])
    assert single.get_frame_at_time(1.0) is trajectory.frames[1]


@pytest.mark.parametrize("bad", [True, np.nan, np.inf, -np.inf, 10**400])
def test_invalid_query_time(trajectory: ClubTrajectory, bad: float) -> None:
    with pytest.raises(ValueError, match="time"):
        trajectory.get_frame_at_time(bad)


def test_empty_trajectory_has_no_sample() -> None:
    with pytest.raises(ValueError, match="frame"):
        ClubTrajectory().get_frame_at_time(0.0)


@pytest.mark.parametrize("bad", [-0.25, -0.5, np.nan])
def test_invalid_recorded_clock(trajectory: ClubTrajectory, bad: float) -> None:
    trajectory.frames[1].time = bad
    with pytest.raises(ValueError, match="time"):
        trajectory.get_frame_at_time(0.125)
