"""Regression tests for the weekly heavy engines-shard failures (#17077)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import defusedxml.ElementTree as ET
import mujoco
import numpy as np
import pytest

from src.engines.physics_engines.mujoco.python.motion_matching.torque_driver import (
    PolynomialTorqueDriver,
)
from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf import cli_runner
from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.urdf_io import (
    export_model_to_urdf,
)
from src.engines.physics_engines.mujoco.python.simulate_with_coefficients import (
    DEFAULT_GOLFER_XML,
    SimOptions,
    simulate_with_coefficients,
)

pytestmark = [pytest.mark.unit]

_MUJOCO_TESTS = Path(__file__).resolve().parent / "mujoco"

#: Tests that open a real ``mujoco.Renderer``. The coverage shard has no GL
#: context, so they belong to the GL worker (``-m requires_gl``).
_RENDERER_TESTS = {
    "test_ke_globe_overlay.py": {"test_ke_globe_overlay_renders_on_synthetic_swing"},
    "humanoid_golf/test_recorded_video_export.py": {
        "test_recorded_swing_exports_a_decodable_mp4",
        "test_export_video_action_writes_the_chosen_file",
        "test_export_renders_from_the_given_camera",
        "test_export_without_a_camera_keeps_the_default_view",
        "test_export_is_h264_when_ffmpeg_is_available",
    },
}


@pytest.mark.parametrize("relative", sorted(_RENDERER_TESTS))
def test_renderer_tests_run_on_the_gl_worker(relative: str) -> None:
    tree = ast.parse((_MUJOCO_TESTS / relative).read_text(encoding="utf-8"))
    marked = {
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and "pytest.mark.requires_gl" in map(ast.unparse, node.decorator_list)
    }
    assert marked == _RENDERER_TESTS[relative]


def test_recorded_torque_matches_the_recorded_state_time() -> None:
    """``tau[i]`` is the torque at ``time[i]``, not at the previous step."""
    nu = int(mujoco.MjModel.from_xml_path(str(DEFAULT_GOLFER_XML)).nu)
    theta = np.zeros((nu, 7))
    theta[0, :2] = 1.0, 100.0  # 1 + 100 t [N*m]

    out = simulate_with_coefficients(
        theta.ravel(),
        SimOptions(xml_path=DEFAULT_GOLFER_XML, T_s=0.02, dt=0.001),
    )

    np.testing.assert_allclose(out.tau[:, 0], 1.0 + 100.0 * out.time, atol=1e-9)


def test_control_at_applies_the_actuator_range() -> None:
    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body><joint name='j'/><geom size='.1'/></body>"
        "</worldbody><actuator><motor joint='j' ctrllimited='true'"
        " ctrlrange='-2 2'/></actuator></mujoco>"
    )
    theta = np.array([[0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0]])

    assert PolynomialTorqueDriver(model, theta).control_at(1.0) == pytest.approx(2.0)
    unclipped = PolynomialTorqueDriver(model, theta, clip_to_ctrlrange=False)
    assert unclipped.control_at(1.0) == pytest.approx(10.0)


def test_urdf_export_keeps_the_joint_between_world_and_root(tmp_path: Path) -> None:
    model, _ = cli_runner.load_model("double_pendulum")

    root = ET.fromstring(export_model_to_urdf(model, tmp_path / "pendulum.urdf"))

    assert [link.get("name") for link in root.findall("link")][0] == "world"
    joints = {
        joint.get("name"): (
            joint.get("type"),
            joint.find("parent").get("link"),
            joint.find("child").get("link"),
        )
        for joint in root.findall("joint")
    }
    assert joints == {
        "shoulder": ("continuous", "world", "shoulder_body"),
        "wrist": ("continuous", "shoulder_body", "club_body"),
    }


@pytest.mark.parametrize("joint", ["<freejoint/>", ""])
def test_urdf_export_has_no_world_link_without_a_root_joint(
    tmp_path: Path, joint: str
) -> None:
    model = mujoco.MjModel.from_xml_string(
        f"<mujoco><worldbody><body name='base'>{joint}<geom size='.1'/></body>"
        "</worldbody></mujoco>"
    )

    root = ET.fromstring(export_model_to_urdf(model, tmp_path / "base.urdf"))

    assert [link.get("name") for link in root.findall("link")] == ["base"]
    assert root.findall("joint") == []


@pytest.mark.parametrize("model", ["chaotic_pendulum", "double_pendulum"])
def test_cli_runs_a_clubless_model_without_inventing_a_club_speed(
    tmp_path: Path, model: str
) -> None:
    telemetry = tmp_path / "telemetry.json"

    summary = cli_runner.execute_run(
        model=model,
        duration=0.01,
        timestep=0.001,
        control_config=None,
        output_json=telemetry,
        output_csv=None,
        show_summary=True,
    )

    assert summary is not None
    assert "peak_total_energy_j" in summary
    assert "max_club_speed_mps" not in summary
    assert "club_head_speed" not in json.loads(telemetry.read_text(encoding="utf-8"))


def test_cli_still_reports_club_speed_when_the_model_has_a_club_head() -> None:
    summary = cli_runner.execute_run(
        model="upper_body",
        duration=0.01,
        timestep=0.001,
        control_config=None,
        output_json=None,
        output_csv=None,
        show_summary=True,
    )

    assert summary is not None
    assert "max_club_speed_mps" in summary
