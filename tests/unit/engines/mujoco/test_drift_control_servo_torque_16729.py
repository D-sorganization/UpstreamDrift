"""#16729: the drift path must carry zero actuator torque, not merely ctrl=0.

A MuJoCo position/velocity servo emits ``kp*(ctrl - (q - q0)) - kv*qdot``, so at a
displaced state ``ctrl = 0`` still applies torque. Guideline F defines the drift
term as purely passive, so that holding torque must not enter it.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from mujoco_humanoid_golf.drift_control import DriftControlDecomposer
from src.shared.python.engine_core.mujoco_compat import full_mass_matrix

pytestmark = pytest.mark.unit

QPOS = np.array([0.4, -0.3])
QVEL = np.array([0.3, 0.5])
CTRL = np.array([1.0, -0.5])

_TEMPLATE = """
<mujoco>
  <option gravity="0 0 -9.80665" timestep="0.01"/>
  <worldbody>
    <body name="upper" pos="0 0 0">
      <joint name="j1" type="hinge" axis="0 1 0" damping="{damping}"/>
      <geom type="box" size="0.01 0.01 0.01" mass="1.0" pos="0 0 -0.4"/>
      <body name="lower" pos="0 0 -0.8">
        <joint name="j2" type="hinge" axis="0 1 0" damping="{damping}"/>
        <geom type="box" size="0.01 0.01 0.01" mass="0.6" pos="0 0 -0.3"/>
      </body>
    </body>
  </worldbody>
  <actuator>
{actuators}
  </actuator>
</mujoco>
"""

_SERVOS = """    <position joint="j1" kp="40" kv="2" ctrlrange="-10 10" forcerange="-200 200"/>
    <position joint="j2" kp="25" kv="1" ctrlrange="-10 10" forcerange="-200 200"/>"""

_SOFT_SERVOS = """    <position joint="j1" kp="0.4" kv="0.02" ctrlrange="-10 10" forcerange="-200 200"/>
    <position joint="j2" kp="0.25" kv="0.01" ctrlrange="-10 10" forcerange="-200 200"/>"""

_MOTORS = """    <motor joint="j1" gear="1" ctrlrange="-10 10" forcerange="-200 200"/>
    <motor joint="j2" gear="1" ctrlrange="-10 10" forcerange="-200 200"/>"""


def _model(actuators: str, damping: str = "0") -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(
        _TEMPLATE.format(actuators=actuators, damping=damping)
    )


@pytest.fixture
def servo_model() -> mujoco.MjModel:
    """Two-link pendulum held by position servos (kp > 0, kv > 0)."""
    return _model(_SERVOS)


def _passive_acceleration(model: mujoco.MjModel) -> np.ndarray:
    """Oracle ``M(q)^-1 (qfrc_passive - qfrc_bias)`` at the reference state.

    Both arrays are assembled before actuation is applied, so this is the
    inertial response of the passive dynamics for any commanded ctrl.
    """
    ref = mujoco.MjData(model)
    ref.qpos[:] = QPOS
    ref.qvel[:] = QVEL
    ref.ctrl[:] = CTRL
    mujoco.mj_forward(model, ref)
    mass = full_mass_matrix(mujoco, model, ref)
    return np.linalg.solve(mass, ref.qfrc_passive - ref.qfrc_bias)


def _actuated_acceleration_parts(
    model: mujoco.MjModel,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(qacc, M^-1 qfrc_actuator)`` from a normal forward pass."""
    ref = mujoco.MjData(model)
    ref.qpos[:] = QPOS
    ref.qvel[:] = QVEL
    ref.ctrl[:] = CTRL
    mujoco.mj_forward(model, ref)
    mass = full_mass_matrix(mujoco, model, ref)
    return ref.qacc.copy(), np.linalg.solve(mass, ref.qfrc_actuator.copy())


class TestDriftExcludesServoHoldingTorque:
    def test_drift_equals_passive_oracle(self, servo_model: mujoco.MjModel) -> None:
        result = DriftControlDecomposer(servo_model).decompose(QPOS, QVEL, CTRL)

        assert np.allclose(
            result.drift_acceleration, _passive_acceleration(servo_model), atol=1e-9
        ), f"drift={result.drift_acceleration} is not the passive acceleration"

    def test_drift_does_not_depend_on_servo_gains(self) -> None:
        stiff = DriftControlDecomposer(_model(_SERVOS)).decompose(QPOS, QVEL, CTRL)
        soft = DriftControlDecomposer(_model(_SOFT_SERVOS)).decompose(QPOS, QVEL, CTRL)

        assert np.allclose(
            stiff.drift_acceleration, soft.drift_acceleration, atol=1e-9
        ), (
            f"drift changed with the servo gains: {stiff.drift_acceleration} vs "
            f"{soft.drift_acceleration}"
        )

    def test_drift_breakdown_sums_to_drift(self, servo_model: mujoco.MjModel) -> None:
        result = DriftControlDecomposer(servo_model).decompose(QPOS, QVEL, CTRL)

        breakdown = result.drift_gravity_component + result.drift_velocity_component
        assert np.allclose(breakdown, result.drift_acceleration, atol=1e-9), (
            f"gravity+velocity breakdown {breakdown} != drift {result.drift_acceleration}"
        )

    def test_drift_of_damped_servo_model_is_passive_only(self) -> None:
        model = _model(_SERVOS, damping="0.5")
        result = DriftControlDecomposer(model).decompose(QPOS, QVEL, CTRL)

        assert np.allclose(
            result.drift_acceleration, _passive_acceleration(model), atol=1e-9
        ), (
            f"drift={result.drift_acceleration} is not the damped passive "
            f"acceleration {_passive_acceleration(model)}"
        )

    def test_superposition_holds_for_position_servos(
        self, servo_model: mujoco.MjModel
    ) -> None:
        result = DriftControlDecomposer(servo_model).decompose(QPOS, QVEL, CTRL)

        assert result.residual < 1e-5, (
            f"Guideline F superposition residual {result.residual:.3e} > 1e-5"
        )
        assert np.allclose(
            result.full_acceleration,
            result.drift_acceleration + result.control_acceleration,
            atol=1e-6,
        )


class TestActuationStillAppliesOutsideDrift:
    def test_control_component_keeps_servo_torque(
        self, servo_model: mujoco.MjModel
    ) -> None:
        decomposer = DriftControlDecomposer(servo_model)
        result = decomposer.decompose(QPOS, QVEL, CTRL)
        oracle_qacc, oracle_actuation = _actuated_acceleration_parts(servo_model)

        assert np.allclose(result.control_acceleration, oracle_actuation, atol=1e-9)
        assert np.allclose(result.full_acceleration, oracle_qacc, atol=1e-9)
        assert np.linalg.norm(oracle_actuation) > 1.0

    def test_model_disableflags_are_restored(self, servo_model: mujoco.MjModel) -> None:
        before = int(servo_model.opt.disableflags)
        DriftControlDecomposer(servo_model).decompose(QPOS, QVEL, CTRL)

        assert int(servo_model.opt.disableflags) == before
        decomposer = DriftControlDecomposer(servo_model)
        first = decomposer.decompose(QPOS, QVEL, CTRL)
        second = decomposer.decompose(QPOS, QVEL, CTRL)

        assert np.allclose(
            first.drift_acceleration, second.drift_acceleration, atol=1e-12
        )
        assert np.allclose(
            first.full_acceleration, second.full_acceleration, atol=1e-12
        )
        assert abs(first.residual - second.residual) < 1e-12


class TestMotorActuatorsAreUnaffected:
    def test_motor_drift_still_matches_zero_control(self) -> None:
        model = _model(_MOTORS)
        result = DriftControlDecomposer(model).decompose(QPOS, QVEL, CTRL)

        ref = mujoco.MjData(model)
        ref.qpos[:] = QPOS
        ref.qvel[:] = QVEL
        ref.ctrl[:] = 0.0
        mujoco.mj_forward(model, ref)

        assert np.allclose(result.drift_acceleration, ref.qacc, atol=1e-9)
        assert result.residual < 1e-5
