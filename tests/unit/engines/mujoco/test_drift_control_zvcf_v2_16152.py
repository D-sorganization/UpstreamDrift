"""``DriftControlDecomposer`` publishes ADR-0062 ``zvcf/2`` (#16152, P2).

``M^-1 qfrc_actuator`` omits the constraint response, so ``drift + control``
misses the full acceleration on a closed loop. The oracle below reads ``M``,
``J``, ``D`` and the actuator force from MuJoCo and solves the system itself.
"""

from __future__ import annotations

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.counterfactuals import (  # noqa: E402, E501
    CounterfactualAnalyzer,
)
from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.drift_control import (  # noqa: E402, E501
    DriftControlDecomposer,
)
from src.shared.python.engine_core.mujoco_compat import (  # noqa: E402
    full_mass_matrix,
)
from src.shared.python.simulation_backends.zvcf_v2 import (  # noqa: E402
    UnsupportedCounterfactualError,
)

pytestmark = pytest.mark.unit

_CLOSED_LOOP = """
<mujoco>
  <option gravity="0 0 -9.81" solver="Newton"/>
  <worldbody>
    <body name="a" pos="0 0 1">
      <joint name="j1" type="hinge" axis="0 1 0" damping="0.3"/>
      <geom type="capsule" fromto="0 0 0 .5 0 0" size=".03" mass="1.3"/>
      <body name="b" pos=".5 0 0">
        <joint name="j2" type="hinge" axis="0 1 0" stiffness="4" springref="0.2"/>
        <geom type="capsule" fromto="0 0 0 .4 0 0" size=".03" mass=".7"/>
        <body name="c" pos=".4 0 0">
          <joint name="j3" type="hinge" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 .3 0 0" size=".03" mass=".4"/>
        </body>
      </body>
    </body>
  </worldbody>
  <equality><connect body1="c" body2="world" anchor=".3 0 0"/></equality>
  <actuator>{actuators}</actuator>
</mujoco>
"""
_MOTORS = "".join(f'<motor joint="j{i}"/>' for i in (1, 2, 3))
_SERVOS = "".join(f'<position joint="j{i}" kp="50" kv="5"/>' for i in (1, 2, 3))

_BALL_ON_FLOOR = """
<mujoco>
  <option gravity="0 0 -9.81" solver="Newton"/>
  <worldbody>
    <geom type="plane" size="2 2 .1"/>
    <body name="ball" pos="0 0 .0995">
      <joint name="lift" type="slide" axis="0 0 1"/>
      <geom type="sphere" size=".1" mass="1"/>
    </body>
  </worldbody>
  <actuator><motor joint="lift"/></actuator>
</mujoco>
"""

Q = np.array([0.3, -0.9, 0.5])
V = np.array([0.4, -1.1, 2.0])
CTRL = np.array([1.5, -2.0, 0.7])


def _oracle(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """``((M + J^T D J)^-1 tau, M^-1 tau)`` with ``tau`` read at ``(Q, V)``."""
    data = mujoco.MjData(model)
    data.qpos[:], data.qvel[:], data.ctrl[:] = Q, V, CTRL
    mujoco.mj_forward(model, data)
    assert data.nefc > 0, "the loop constraint must be active"
    mass = full_mass_matrix(mujoco, model, data)
    jac = np.asarray(data.efc_J).reshape(data.nefc, model.nv)
    stiffness = mass + jac.T @ (np.asarray(data.efc_D)[:, None] * jac)
    tau = data.qfrc_actuator.copy()
    return np.linalg.solve(stiffness, tau), np.linalg.solve(mass, tau)


@pytest.mark.parametrize("actuators", [_MOTORS, _SERVOS], ids=["motors", "servos"])
def test_closed_loop_drift_plus_control_is_the_full_acceleration(
    actuators: str,
) -> None:
    model = mujoco.MjModel.from_xml_string(_CLOSED_LOOP.format(actuators=actuators))
    control, unconstrained = _oracle(model)

    result = DriftControlDecomposer(model).decompose(Q, V, CTRL)

    np.testing.assert_allclose(result.control_acceleration, control, rtol=1e-8)
    np.testing.assert_allclose(
        result.drift_acceleration + result.control_acceleration,
        result.full_acceleration,
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        result.control_actuation_component, unconstrained, rtol=1e-8
    )
    np.testing.assert_allclose(
        result.control_constraint_component, control - unconstrained, rtol=1e-8
    )


def test_control_component_matches_the_counterfactual_analyzer() -> None:
    model = mujoco.MjModel.from_xml_string(_CLOSED_LOOP.format(actuators=_SERVOS))

    result = DriftControlDecomposer(model).decompose(Q, V, CTRL)
    zvcf = CounterfactualAnalyzer(model).zvcf(Q, V, CTRL)

    np.testing.assert_allclose(
        result.control_acceleration, zvcf.counterfactual_acceleration, rtol=1e-12
    )


def test_decompose_refuses_a_changed_contact_branch() -> None:
    """A push that lifts the ball off the floor has no single affine response."""
    model = mujoco.MjModel.from_xml_string(_BALL_ON_FLOOR)

    with pytest.raises(UnsupportedCounterfactualError, match="branch changed"):
        DriftControlDecomposer(model).decompose(
            np.zeros(1), np.zeros(1), np.array([60.0])
        )
