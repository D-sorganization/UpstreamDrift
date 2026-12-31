"""Native pose interpolation without a viewer or render context."""

import math

import numpy as np
import pytest

mj = pytest.importorskip("mujoco")

from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.interactive_manipulation import (
    InteractiveManipulator,
)

pytestmark = pytest.mark.unit


def _manipulator(joint: str) -> InteractiveManipulator:
    model = mj.MjModel.from_xml_string(f"""
        <mujoco><worldbody><body>
            <joint type="{joint}"/>
            <geom type="sphere" size="0.1"/>
        </body></worldbody></mujoco>
    """)
    return InteractiveManipulator(model, mj.MjData(model))


def _yaw(degrees: float) -> np.ndarray:
    half = math.radians(degrees) / 2
    return np.array([math.cos(half), 0, 0, math.sin(half)])


@pytest.mark.parametrize("joint", ["ball", "free"])
def test_antipodal_pose_encodings_preserve_the_rotation(joint: str) -> None:
    manip = _manipulator(joint)
    manip.data.qpos[-4:] = _yaw(90)
    a = manip.save_pose("a")
    manip.data.qpos[-4:] *= -1
    b = manip.save_pose("b")
    assert manip.interpolate_poses("a", "b", 0.5)
    np.testing.assert_allclose(manip.data.qpos[-4:], _yaw(90), atol=1e-14)
    np.testing.assert_allclose(a.qpos[-4:], _yaw(90))
    np.testing.assert_allclose(b.qpos[-4:], -_yaw(90))


@pytest.mark.parametrize("alpha", [-0.5, 0, 0.25, 0.75, 1, 1.5])
def test_translation_and_angle_advance_by_the_same_fraction(alpha: float) -> None:
    manip = _manipulator("free")
    manip.save_pose("start")
    target = np.array([4, -2, 1])
    manip.data.qpos[:3] = target
    manip.data.qpos[3:] = _yaw(120)
    manip.data.qvel[:] = 3
    manip.save_pose("end")
    assert manip.interpolate_poses("start", "end", alpha)
    fraction = min(1, max(0, alpha))
    np.testing.assert_allclose(manip.data.qpos[:3], fraction * target)
    np.testing.assert_allclose(manip.data.qpos[3:], _yaw(120 * fraction), atol=1e-14)
    np.testing.assert_array_equal(manip.data.qvel, np.zeros(6))


@pytest.mark.parametrize("alpha", [True, math.nan, math.inf, -math.inf, 10**400])
def test_invalid_fraction_leaves_live_state_intact(alpha: float) -> None:
    manip = _manipulator("hinge")
    manip.save_pose("a")
    manip.data.qpos[:] = 0.5
    manip.data.qvel[:] = 2
    manip.save_pose("b")
    with pytest.raises(ValueError, match="alpha"):
        manip.interpolate_poses("a", "b", alpha)
    np.testing.assert_array_equal(manip.data.qpos, [0.5])
    np.testing.assert_array_equal(manip.data.qvel, [2])
