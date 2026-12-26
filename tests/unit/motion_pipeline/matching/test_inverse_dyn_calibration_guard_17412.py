"""Unit tests for the fail-closed lossy-import calibration guard (#17412)."""

from __future__ import annotations

import pytest

from src.shared.python.motion_pipeline.matching.inverse_dyn_pinocchio import (
    PinocchioInverseDynMatchingSolver,
    require_lossy_import_calibration,
)

from ._local_fixtures import make_pendulum_reference_trajectory, make_simple_rig

pytestmark = pytest.mark.unit


def test_non_lossy_trajectory_passes_calibration_guard() -> None:
    traj = make_pendulum_reference_trajectory(num_frames=5)
    assert require_lossy_import_calibration(traj) is None


@pytest.mark.parametrize(
    "lossy_meta",
    [
        {"lossy": True},
        {"lossy_import": True},
        {"conversion_lossy": True},
        {"dropped_channels": ["club_quaternion"]},
    ],
)
def test_lossy_import_without_calibration_fails_closed(
    lossy_meta: dict[str, object],
) -> None:
    traj = make_pendulum_reference_trajectory(num_frames=5).model_copy(
        update={"metadata": lossy_meta}
    )
    with pytest.raises(ValueError, match="sensor-to-segment calibration"):
        require_lossy_import_calibration(traj)


@pytest.mark.parametrize(
    "bad_cal",
    [
        {},
        {"  ": {"qw": 1.0}},
        {123: {"qw": 1.0}},
        ["pelvis"],
        "pelvis",
        None,
    ],
)
def test_lossy_import_rejects_empty_or_malformed_calibration(bad_cal: object) -> None:
    traj = make_pendulum_reference_trajectory(num_frames=5).model_copy(
        update={"metadata": {"lossy": True, "sensor_to_segment_calibration": bad_cal}}
    )
    with pytest.raises(ValueError, match="sensor-to-segment calibration"):
        require_lossy_import_calibration(traj)


def test_lossy_import_with_valid_calibration_passes() -> None:
    cal = {"pelvis": {"qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0}}
    traj = make_pendulum_reference_trajectory(num_frames=5).model_copy(
        update={"metadata": {"lossy": True, "sensor_to_segment_calibration": cal}}
    )
    assert require_lossy_import_calibration(traj) is None


def test_solver_match_fails_closed_before_pinocchio_on_lossy_uncalibrated() -> None:
    rig = make_simple_rig(num_joints=1)
    traj = make_pendulum_reference_trajectory(num_frames=5).model_copy(
        update={"metadata": {"lossy_import": True}}
    )
    solver = PinocchioInverseDynMatchingSolver()
    with pytest.raises(ValueError, match="sensor-to-segment calibration"):
        solver.match(traj, rig)


def test_solver_match_ignores_false_lossy_flags() -> None:
    traj = make_pendulum_reference_trajectory(num_frames=5).model_copy(
        update={
            "metadata": {
                "lossy": False,
                "lossy_import": False,
                "conversion_lossy": False,
                "dropped_channels": [],
            }
        }
    )
    assert require_lossy_import_calibration(traj) is None
