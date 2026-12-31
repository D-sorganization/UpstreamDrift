"""Task-space decomposition must use the body origin for every term."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.rigid_body_dynamics.induced_acceleration import (
    MuJoCoInducedAccelerationAnalyzer,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("radius", [0.0, 0.5])
@pytest.mark.parametrize("angle", [0.0, np.pi / 2])
def test_off_axis_mass_does_not_shift_the_task_point(
    radius: float, angle: float
) -> None:
    model = mujoco.MjModel.from_xml_string(f"""
        <mujoco><option gravity="0 0 0"/>
          <worldbody><body name="arm" pos="{radius} 0 0">
            <joint name="pivot" type="hinge" pos="{-radius} 0 0" axis="0 0 1"/>
            <geom type="sphere" pos="1 0 0" size=".1" mass="2"/>
          </body></worldbody>
          <actuator><motor joint="pivot"/></actuator>
        </mujoco>
    """)
    data = mujoco.MjData(model)
    data.qpos[:] = angle
    data.qvel[:] = 2.0
    data.ctrl[:] = 3.0
    mujoco.mj_forward(model, data)
    radial = np.array([np.cos(angle), np.sin(angle), 0.0])
    tangent = np.array([-np.sin(angle), np.cos(angle), 0.0])
    velocity = -4.0 * radius * radial
    control = data.qacc[0] * radius * tangent

    result = MuJoCoInducedAccelerationAnalyzer(
        model, data
    ).compute_task_space_components("arm")
    assert result is not None
    np.testing.assert_allclose(result["control"], control, atol=1e-12)
    np.testing.assert_allclose(result["velocity"], velocity, atol=1e-12)
    np.testing.assert_allclose(result["total"], velocity + control, atol=1e-12)
