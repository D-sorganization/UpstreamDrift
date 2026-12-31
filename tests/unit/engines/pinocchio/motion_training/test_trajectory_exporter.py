"""Round-trip synthetic IK samples through the motion training exporters."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.engines.physics_engines.pinocchio.python.motion_training.dual_hand_ik_solver import (
    TrajectoryIKResult,
)
from src.engines.physics_engines.pinocchio.python.motion_training.trajectory_exporter import (
    TrajectoryExporter,
    load_trajectory_from_mujoco_json,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def ik() -> TrajectoryIKResult:
    return TrajectoryIKResult(
        configurations=[np.array([0.0, 0.5]), np.array([0.25, -0.5])],
        times=[0.0, 0.125],
        left_hand_errors=[0.1, 0.2],
        right_hand_errors=[0.3, 0.4],
    )


@pytest.mark.parametrize("name", ["trajectory", "trial.v2"])
def test_batch_export_keeps_every_format(
    tmp_path: Path, ik: TrajectoryIKResult, name: str
) -> None:
    paths = TrajectoryExporter(ik).export_all(tmp_path, name)
    assert set(paths) == {"mujoco", "json", "drake", "csv", "opensim", "npz"}
    assert len(set(paths.values())) == len(paths)
    assert all(p.is_file() and p.name.startswith(f"{name}.") for p in paths.values())

    generic = json.loads(paths["json"].read_text())
    assert generic["metadata"]["export_format"] == "json"
    assert generic["trajectory"]["joint_positions"] == ik.q_trajectory.tolist()

    mujoco = json.loads(paths["mujoco"].read_text())
    assert mujoco["metadata"]["export_format"] == "mujoco"
    assert mujoco["keyframes"][1]["qvel"] == [2.0, -8.0]
    times, positions = load_trajectory_from_mujoco_json(paths["mujoco"])
    np.testing.assert_array_equal(times, ik.times)
    np.testing.assert_array_equal(positions, ik.q_trajectory)


def test_batch_preserves_time_and_joint_order(
    tmp_path: Path, ik: TrajectoryIKResult
) -> None:
    paths = TrajectoryExporter(ik).export_all(tmp_path)
    with np.load(paths["npz"]) as archive:
        np.testing.assert_array_equal(archive["times"], ik.times)
        np.testing.assert_array_equal(archive["q"], ik.q_trajectory)
    drake = yaml.safe_load(paths["drake"].read_text())["trajectory"]
    np.testing.assert_array_equal(drake["values"], ik.q_trajectory.T)
    csv = np.loadtxt(paths["csv"], delimiter=",", skiprows=1)
    np.testing.assert_array_equal(csv[:, 1:3], ik.q_trajectory)
    sto = np.loadtxt(paths["opensim"], skiprows=7)
    np.testing.assert_array_equal(sto[:, 0], ik.times)
    np.testing.assert_allclose(sto[:, 1:], np.rad2deg(ik.q_trajectory), atol=5e-7)


def test_single_export_preserves_custom_name(
    tmp_path: Path, ik: TrajectoryIKResult
) -> None:
    exporter = TrajectoryExporter(ik)
    output = exporter.export(tmp_path / "single.json", format="MuJoCo")
    assert output == tmp_path / "single.json"
    assert "keyframes" in json.loads(output.read_text())
    with pytest.raises(ValueError, match="Unsupported format"):
        exporter.export(tmp_path / "invalid", format="unknown")
