"""World-frame point velocities on a hinge with an eccentric mass."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.screw_kinematics import (
    ScrewKinematicsAnalyzer,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def analyzer() -> ScrewKinematicsAnalyzer:
    return ScrewKinematicsAnalyzer(
        mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><body name="rotor" pos="1 2 0">
        <joint type="hinge" axis="0 0 1"/>
        <geom type="sphere" pos="1 0 0" size=".1" mass="1"/>
    </body></worldbody></mujoco>
    """)
    )


def test_default_velocity_and_axis_use_the_rotated_com(
    analyzer: ScrewKinematicsAnalyzer,
) -> None:
    twist, screw = analyzer.analyze_key_points(
        np.array([np.pi / 2]), np.array([2.0]), ["rotor"]
    )["rotor"]
    np.testing.assert_allclose(twist.linear, [-2.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(twist.reference_point, [1.0, 3.0, 0.0])
    np.testing.assert_allclose(screw.axis_point, [1.0, 2.0, 0.0])


@pytest.mark.parametrize("offset", [0.0, -1.0, 2.0])
def test_custom_point_velocity_and_snapshot(
    analyzer: ScrewKinematicsAnalyzer, offset: float
) -> None:
    point = np.array([1.0, 2.0 + offset, 0.0])
    twist = analyzer.compute_twist(np.zeros(1), np.array([2.0]), 1, point)
    point[:] = -10.0
    np.testing.assert_allclose(twist.linear, [-2.0 * offset, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(twist.angular, [0.0, 0.0, 2.0])
    np.testing.assert_allclose(twist.reference_point, [1.0, 2.0 + offset, 0.0])
    np.testing.assert_allclose(
        analyzer.compute_screw_axis(twist).axis_point, [1.0, 2.0, 0.0]
    )


@pytest.mark.parametrize(
    ("point", "error"),
    [
        (np.array([np.nan, 0.0, 0.0]), ValueError),
        (np.full(3, np.inf), ValueError),
        (np.zeros((3, 1)), ValueError),
        (np.ones(3, dtype=bool), TypeError),
    ],
)
def test_bad_world_points_fail_before_native_call(
    analyzer: ScrewKinematicsAnalyzer, point: np.ndarray, error: type[Exception]
) -> None:
    with pytest.raises(error, match="reference_point"):
        analyzer.compute_twist(np.zeros(1), np.ones(1), 1, point)
