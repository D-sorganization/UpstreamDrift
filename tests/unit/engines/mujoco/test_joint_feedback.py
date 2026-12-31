"""Native joint feedback on synthetic fully actuated MuJoCo plants."""

import math

import numpy as np
import pytest

mj = pytest.importorskip("mujoco")

from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.advanced_control import (
    AdvancedController,
    ControlMode,
    ImpedanceParameters,
)

pytestmark = pytest.mark.unit


def _controller(joints: str, motors: str, mode: ControlMode) -> AdvancedController:
    model = mj.MjModel.from_xml_string(f"""
        <mujoco>
            <option gravity="0 0 0"/>
            <worldbody><body>
                {joints}
                <geom type="sphere" size="0.5" mass="1"/>
            </body></worldbody>
            <actuator>{motors}</actuator>
        </mujoco>
    """)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    controller = AdvancedController(model, data)
    controller.set_control_mode(mode)
    return controller


def _slides() -> AdvancedController:
    return _controller(
        '<joint name="x" type="slide" axis="1 0 0"/><joint name="y" type="slide" axis="0 1 0"/>',
        '<motor joint="x"/><motor joint="y"/>',
        ControlMode.COMPUTED_TORQUE,
    )


@pytest.mark.parametrize("matrix_k", [True, False])
@pytest.mark.parametrize("matrix_d", [True, False])
def test_computed_torque_gains_are_independently_diagonal_or_dense(
    matrix_k: bool, matrix_d: bool
) -> None:
    controller = _slides()
    k, d = np.array([2.0, 3.0]), np.array([4.0, 5.0])
    controller.set_impedance_parameters(
        ImpedanceParameters(
            np.diag(k) if matrix_k else k, np.diag(d) if matrix_d else d
        )
    )
    tau = controller.compute_control(np.ones(2), np.array([1.0, 2.0]))
    np.testing.assert_allclose(tau, [6.0, 13.0])


@pytest.mark.parametrize(
    "mode", [ControlMode.IMPEDANCE, ControlMode.HYBRID, ControlMode.COMPUTED_TORQUE]
)
@pytest.mark.parametrize("sign", [-1, 1])
def test_ball_joint_uses_the_shortest_rotation_in_velocity_coordinates(
    mode: ControlMode, sign: int
) -> None:
    controller = _controller(
        '<joint name="joint" type="ball"/>',
        '<motor joint="joint" gear="1 0 0"/><motor joint="joint" gear="0 1 0"/><motor joint="joint" gear="0 0 1"/>',
        mode,
    )
    controller.set_impedance_parameters(ImpedanceParameters(np.ones(3), np.ones(3)))
    target = sign * np.array([math.cos(0.2), 0, 0, math.sin(0.2)])
    tau = controller.compute_control(target_position=target)
    inertia = 0.1 if mode == ControlMode.COMPUTED_TORQUE else 1.0
    np.testing.assert_allclose(tau, [0, 0, 0.4 * inertia], atol=1e-14)
    np.testing.assert_array_equal(controller.data.qpos, [1, 0, 0, 0])


@pytest.mark.parametrize(
    "bad", [np.ones(1), np.array([0, np.nan]), np.array([np.inf, 0])]
)
def test_targets_must_be_finite_and_match_the_joint_layout(bad: np.ndarray) -> None:
    controller = _slides()
    with pytest.raises(ValueError, match="target_velocity"):
        controller.compute_control(target_velocity=bad)
    with pytest.raises(ValueError, match="target_position"):
        controller.compute_control(target_position=bad)
