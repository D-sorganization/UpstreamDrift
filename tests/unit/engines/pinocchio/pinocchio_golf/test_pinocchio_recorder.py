"""Pinocchio time series must survive reuse of live simulation buffers."""

import numpy as np
import pytest

from src.engines.physics_engines.pinocchio.python.pinocchio_golf.pinocchio_recorder import (
    PinocchioRecorder,
)

pytestmark = pytest.mark.unit


def test_club_speed_and_positions_follow_recorded_buffers() -> None:
    recorder = PinocchioRecorder()
    recorder.start_recording()
    work = np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 0.0]])
    for t in (0.0, 0.5):
        recorder.record_frame(
            t,
            np.zeros(2),
            np.zeros(2),
            club_head_position=work[0],
            club_head_velocity=work[1],
        )
        work.fill(0)
    recorder.stop_recording()
    work.fill(99)
    times, positions = recorder.get_time_series("club_head_position")
    _, velocities = recorder.get_time_series("club_head_velocity")
    _, speeds = recorder.get_time_series("club_head_speed")
    np.testing.assert_array_equal(times, [0, 0.5])
    np.testing.assert_array_equal(positions, [[1, 2, 3], [0, 0, 0]])
    np.testing.assert_array_equal(velocities, [[3, 4, 0], [0, 0, 0]])
    np.testing.assert_array_equal(speeds, np.linalg.norm(velocities, axis=1))


@pytest.mark.parametrize("clear_mapping", [True, False])
def test_recorded_analysis_survives_reuse_and_export(clear_mapping: bool) -> None:
    recorder = PinocchioRecorder()
    recorder.start_recording()
    induced = {"gravity": np.array([1.0, 2.0])}
    counterfactuals = {"ztcf_accel": np.array([3.0, 4.0])}
    for i in range(2):
        recorder.record_frame(
            i / 10,
            np.zeros(2),
            np.zeros(2),
            induced_accelerations=induced,
            counterfactuals=counterfactuals,
        )
        induced["gravity"] += 10
        counterfactuals["ztcf_accel"] += 20
    if clear_mapping:
        induced.clear()
        counterfactuals.clear()
    exported = recorder.export_to_dict()
    times, gravity = recorder.get_induced_acceleration_series("gravity")
    cf_times, drift = recorder.get_counterfactual_series("ztcf_accel")
    np.testing.assert_array_equal(times, [0, 0.1])
    np.testing.assert_array_equal(cf_times, times)
    np.testing.assert_array_equal(gravity, [[1, 2], [11, 12]])
    np.testing.assert_array_equal(drift, [[3, 4], [23, 24]])
    np.testing.assert_array_equal(exported["induced_gravity"], gravity)
    np.testing.assert_array_equal(exported["cf_ztcf_accel"], drift)


def test_absent_club_samples_and_recording_lifecycle() -> None:
    recorder = PinocchioRecorder()
    q = np.ones(2)
    recorder.record_frame(0, q, q)
    assert recorder.get_num_frames() == 0
    recorder.start_recording()
    recorder.record_frame(1, q, q)
    recorder.record_frame(2, q, q, club_head_position=np.ones(3))
    recorder.stop_recording()
    recorder.record_frame(3, q, q)
    assert recorder.get_num_frames() == 2
    times, positions = recorder.get_time_series("club_head_position")
    np.testing.assert_array_equal(times, [2])
    np.testing.assert_array_equal(positions, [[1, 1, 1]])
    recorder.reset()
    assert recorder.export_to_dict() == {}
