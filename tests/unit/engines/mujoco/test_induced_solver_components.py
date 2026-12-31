"""Induced joint accelerations on synthetic, contact-free MuJoCo models."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.inverse_dynamics import (
    InverseDynamicsSolver,
)

pytestmark = pytest.mark.unit

_SLIDER = """
<mujoco>
  <option gravity="0 0 -9.81"/>
  <worldbody><body>
    <joint name="z" type="slide" axis="0 0 1"/>
    <geom type="sphere" size=".1" mass="2"/>
  </body></worldbody>
  <actuator><motor joint="z" gear="2"/></actuator>
</mujoco>
"""


def test_vertical_motor_uses_transmission_without_changing_live_state() -> None:
    model = mujoco.MjModel.from_xml_string(_SLIDER)
    data = mujoco.MjData(model)
    data.qpos[:] = 2
    data.qvel[:] = 4
    data.ctrl[:] = 9
    solver = InverseDynamicsSolver(model, data)
    result = solver.compute_induced_accelerations(
        np.zeros(1), np.zeros(1), np.array([3.0])
    )
    np.testing.assert_allclose(result.gravity, [-9.81])
    np.testing.assert_allclose(result.velocity, [0.0], atol=1e-12)
    np.testing.assert_allclose(result.control, [3.0])
    np.testing.assert_allclose(result.total, [-6.81])
    np.testing.assert_array_equal(data.qpos, [2])
    np.testing.assert_array_equal(data.qvel, [4])
    np.testing.assert_array_equal(data.ctrl, [9])


def test_repeated_calls_refresh_pose_and_separate_velocity_bias() -> None:
    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody><body>
          <joint type="hinge" axis="0 1 0"/>
          <geom type="sphere" size=".1" pos=".5 0 0" mass="1"/>
          <body pos="1 0 0">
            <joint type="hinge" axis="0 1 0"/>
            <geom type="sphere" size=".1" pos=".5 0 0" mass="1"/>
          </body>
        </body></worldbody></mujoco>
    """)
    ref = mujoco.MjData(model)
    solver = InverseDynamicsSolver(model, mujoco.MjData(model))
    for pose in ([0.0, 0.0], [np.pi / 2, 0.0], [0.4, -0.8]):
        ref.qpos[:] = pose
        ref.qvel[:] = 0
        mujoco.mj_forward(model, ref)
        expected_gravity = ref.qacc.copy()
        ref.qvel[:] = [1.0, 2.0]
        mujoco.mj_forward(model, ref)
        result = solver.compute_induced_accelerations(ref.qpos, ref.qvel, np.empty(0))
        np.testing.assert_allclose(result.gravity, expected_gravity, atol=1e-12)
        np.testing.assert_allclose(
            result.velocity, ref.qacc - expected_gravity, atol=1e-12
        )
        np.testing.assert_allclose(result.total, ref.qacc, atol=1e-12)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("qpos", np.array([np.nan])),
        ("qvel", np.array([np.inf])),
        ("ctrl", np.array([True])),
        ("ctrl", np.array([np.nan])),
        ("ctrl", np.array([1.0, 2.0])),
        ("qvel", np.zeros((1, 1))),
    ],
)
def test_bad_state_or_controls_rejected_before_dynamics(
    field: str, value: np.ndarray
) -> None:
    model = mujoco.MjModel.from_xml_string(_SLIDER)
    solver = InverseDynamicsSolver(model, mujoco.MjData(model))
    inputs = {name: np.zeros(1) for name in ("qpos", "qvel", "ctrl")}
    inputs[field] = value
    with pytest.raises(ValueError, match=field):
        solver.compute_induced_accelerations(**inputs)
