"""``CounterfactualAnalyzer.zvcf`` publishes ADR-0062 ``zvcf/2`` (#16152, P2).

``M^-1 tau`` omits the constraint response, and an actuator law re-evaluated at
``v = 0`` is not the torque applied at the observed state. Either error breaks
``a_ZTCF + a_ZVCF = a_full``. The oracles below read ``M``, ``J``, ``D`` and the
actuator force from MuJoCo and solve the linear system themselves.
"""

from __future__ import annotations

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.counterfactuals import (  # noqa: E402, E501
    CounterfactualAnalyzer,
)
from src.shared.python.engine_core.mujoco_compat import (  # noqa: E402
    full_mass_matrix,
)
from src.shared.python.simulation_backends.zvcf_v2 import (  # noqa: E402
    UnsupportedCounterfactualError,
)

pytestmark = pytest.mark.unit

_CHAIN = """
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
  {equality}
  <actuator>{actuators}</actuator>
</mujoco>
"""
_LOOP = '<equality><connect body1="c" body2="world" anchor=".3 0 0"/></equality>'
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


def _soft_plant_response(model: mujoco.MjModel) -> np.ndarray:
    """``(M + J^T D J)^-1 tau`` with ``tau`` the actuator force at ``(Q, V)``."""
    data = mujoco.MjData(model)
    data.qpos[:], data.qvel[:], data.ctrl[:] = Q, V, CTRL
    mujoco.mj_forward(model, data)
    stiffness = full_mass_matrix(mujoco, model, data)
    if data.nefc:
        jac = np.asarray(data.efc_J).reshape(data.nefc, model.nv)
        stiffness = stiffness + jac.T @ (np.asarray(data.efc_D)[:, None] * jac)
    return np.linalg.solve(stiffness, data.qfrc_actuator)


@pytest.mark.parametrize(
    ("equality", "actuators"),
    [(_LOOP, _MOTORS), ("", _SERVOS), (_LOOP, _SERVOS)],
    ids=["closed-loop-motors", "tree-velocity-servos", "closed-loop-servos"],
)
def test_zvcf_is_the_control_component_and_closes_the_affine_identity(
    equality: str, actuators: str
) -> None:
    model = mujoco.MjModel.from_xml_string(
        _CHAIN.format(equality=equality, actuators=actuators)
    )
    analyzer = CounterfactualAnalyzer(model)

    ztcf = analyzer.ztcf(Q, V, CTRL)
    zvcf = analyzer.zvcf(Q, V, CTRL)

    np.testing.assert_allclose(
        zvcf.counterfactual_acceleration, _soft_plant_response(model), rtol=1e-8
    )
    np.testing.assert_allclose(
        ztcf.counterfactual_acceleration + zvcf.counterfactual_acceleration,
        ztcf.observed_acceleration,
        rtol=1e-8,
    )


def test_zvcf_refuses_a_changed_contact_branch() -> None:
    """A push that lifts the ball off the floor has no single affine response."""
    model = mujoco.MjModel.from_xml_string(_BALL_ON_FLOOR)
    analyzer = CounterfactualAnalyzer(model)

    with pytest.raises(UnsupportedCounterfactualError, match="branch changed"):
        analyzer.zvcf(np.zeros(1), np.zeros(1), np.array([60.0]))
