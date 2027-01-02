"""``validate_solution`` must respect active weld and contact constraints (#18074)."""

import mujoco
import numpy as np
import pytest
from mujoco_humanoid_golf.inverse_dynamics import InverseDynamicsSolver

from src.shared.python.engine_core.mujoco_compat import full_mass_matrix

pytestmark = pytest.mark.unit

TOL = 1e-6

WELD_XML = """
<mujoco>
  <worldbody>
    <body name="a" pos="0 0 1">
      <joint name="ja" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.03" mass="1"/>
      <body name="b" pos="0.4 0 0">
        <joint name="jb" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02" mass="0.5"/>
      </body>
    </body>
  </worldbody>
  <equality><weld body1="b" body2="world"/></equality>
  <actuator><motor joint="ja" gear="5"/></actuator>
</mujoco>
"""

CONTACT_XML = """
<mujoco>
  <worldbody>
    <geom type="plane" size="2 2 0.1"/>
    <body name="foot" pos="0 0 0.049">
      <joint type="slide" axis="1 0 0"/>
      <joint type="slide" axis="0 0 1"/>
      <geom type="sphere" size="0.05" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""


def _reference(xml: str):
    """Return a solver plus a constrained reference state, acceleration and torque."""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    tau = np.linspace(0.7, -0.4, model.nv)
    data.qvel[:] = 0.05
    qpos, qvel = data.qpos.copy(), data.qvel.copy()
    data.qfrc_applied[:] = tau
    mujoco.mj_forward(model, data)
    assert data.nefc > 0, "fixture must have an active constraint"
    qacc = data.qacc.copy()
    data.qfrc_applied[:] = 0
    return InverseDynamicsSolver(model, data), qpos, qvel, qacc, tau


def _snapshot(model, data) -> np.ndarray:
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.zeros(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, state, spec)
    return np.concatenate([state, data.qacc, data.qfrc_constraint])


@pytest.fixture(params=[WELD_XML, CONTACT_XML], ids=["weld", "contact"])
def reference(request):
    return _reference(request.param)


def test_unconstrained_formula_reports_false_error(reference) -> None:
    solver, qpos, qvel, qacc, tau = reference
    bias = solver.data.qfrc_bias
    mass = full_mass_matrix(mujoco, solver.model, solver.data)
    assert np.linalg.norm(np.linalg.solve(mass, tau - bias) - qacc) > 1.0


def test_validate_solution_matches_constrained_reference(reference) -> None:
    solver, qpos, qvel, qacc, tau = reference
    before = _snapshot(solver.model, solver.data)

    metrics = solver.validate_solution(qpos, qvel, qacc, tau)

    assert metrics["acceleration_error"] <= TOL + TOL * np.linalg.norm(qacc)
    np.testing.assert_array_equal(_snapshot(solver.model, solver.data), before)


def test_inverse_dynamics_round_trip_under_constraint(reference) -> None:
    solver, qpos, qvel, qacc, _ = reference
    tau = solver.compute_required_torques(qpos, qvel, qacc).joint_torques

    metrics = solver.validate_solution(qpos, qvel, qacc, tau)

    assert metrics["acceleration_error"] <= TOL + TOL * np.linalg.norm(qacc)


def test_validate_solution_still_detects_wrong_torque(reference) -> None:
    solver, qpos, qvel, qacc, tau = reference
    metrics = solver.validate_solution(qpos, qvel, qacc, tau + 5.0)
    assert metrics["acceleration_error"] > 1e-3


@pytest.mark.parametrize(
    ("argument", "value"),
    [
        ("qpos", np.zeros(5)),
        ("qpos", np.zeros((2, 1))),
        ("qpos", np.array([True, False])),
        ("qpos", [True, False]),
        ("qpos", [True, 1.0]),
        ("qvel", np.zeros(5)),
        ("qvel", np.array([True, False])),
        ("qacc", np.array([0.0, np.nan])),
        ("qacc", np.array([True, False])),
        ("computed_torques", np.zeros(5)),
        ("computed_torques", np.array([np.inf, 0.0])),
        ("computed_torques", np.array([True, False])),
        ("computed_torques", np.array(["a", "b"])),
        ("computed_torques", None),
    ],
)
def test_validate_solution_rejects_bad_input(argument, value) -> None:
    solver, qpos, qvel, qacc, tau = _reference(WELD_XML)
    kwargs = {"qpos": qpos, "qvel": qvel, "qacc": qacc, "computed_torques": tau}
    kwargs[argument] = value
    with pytest.raises(ValueError, match=argument):
        solver.validate_solution(**kwargs)
