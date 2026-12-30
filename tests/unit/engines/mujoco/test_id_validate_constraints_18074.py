"""``validate_solution`` must respect active weld and contact constraints (#18074)."""

import mujoco
import numpy as np
import pytest
from mujoco_humanoid_golf.inverse_dynamics import InverseDynamicsSolver

from src.shared.python.core.contracts import PostconditionError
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


MUSCLE_XML = """
<mujoco>
  <worldbody>
    <body pos="0 0 1">
      <joint name="j" type="hinge" axis="0 1 0" limited="true" range="-90 90"/>
      <geom type="capsule" size="0.05 0.3" mass="1"/>
    </body>
  </worldbody>
  <actuator><muscle joint="j" force="100"/></actuator>
</mujoco>
"""

QUATERNION_XML = """
<mujoco>
  <worldbody>
    <body pos="0 0 1">
      <freejoint/>
      <geom type="box" size="0.1 0.2 0.3" mass="1"/>
      <body pos="0.5 0 0">
        <joint type="ball"/>
        <geom type="box" size="0.1 0.1 0.2" mass="1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def _zero_state(xml: str) -> tuple[InverseDynamicsSolver, dict[str, np.ndarray]]:
    """Return a solver and a valid rest state with zero acceleration and torque."""
    model = mujoco.MjModel.from_xml_string(xml)
    solver = InverseDynamicsSolver(model, mujoco.MjData(model))
    state = {"qpos": model.qpos0.copy()}
    state |= {k: np.zeros(model.nv) for k in ("qvel", "qacc", "computed_torques")}
    return solver, state


@pytest.mark.parametrize("activation", [0.8, np.nan])
def test_replay_ignores_caller_activation(activation) -> None:
    solver, state = _zero_state(MUSCLE_XML)
    expected = solver.validate_solution(**state)
    solver.data.act[:] = activation

    metrics = solver.validate_solution(**state)

    assert metrics == pytest.approx(expected)
    np.testing.assert_array_equal(solver.data.act, [activation])


def test_large_finite_acceleration_has_finite_metrics() -> None:
    solver, state = _zero_state(MUSCLE_XML)
    state["qacc"] = np.array([1e200])

    metrics = solver.validate_solution(**state)

    assert metrics["acceleration_error"] == pytest.approx(1e200)
    assert metrics["relative_error"] == pytest.approx(1.0)


def test_unrepresentable_metric_raises_postcondition() -> None:
    solver, state = _zero_state(QUATERNION_XML)
    state["qacc"] = np.full(solver.model.nv, 1.7e308)
    with pytest.raises(PostconditionError, match="acceleration_error"):
        solver.validate_solution(**state)


@pytest.mark.parametrize("start", [3, 7], ids=["free", "ball"])
@pytest.mark.parametrize("scale", [0.0, 1.01])
def test_non_unit_quaternion_is_rejected(start, scale) -> None:
    solver, state = _zero_state(QUATERNION_XML)
    solver.validate_solution(**state)
    state["qpos"][start : start + 4] *= scale
    with pytest.raises(ValueError, match="unit quaternion"):
        solver.validate_solution(**state)


def test_model_without_degrees_of_freedom_is_rejected() -> None:
    solver, state = _zero_state("<mujoco><worldbody/></mujoco>")
    with pytest.raises(ValueError, match="nv"):
        solver.validate_solution(**state)


@pytest.mark.parametrize("argument", ["qpos", "qvel", "qacc"])
@pytest.mark.parametrize("bad", [[True], [[0.0]], [np.nan], [np.inf]])
def test_required_torques_rejects_bad_state(argument, bad) -> None:
    solver, state = _zero_state(MUSCLE_XML)
    del state["computed_torques"]
    state[argument] = np.array(bad)
    with pytest.raises(ValueError, match=argument):
        solver.compute_required_torques(**state)


def test_cyclic_and_oversized_inputs_raise_value_error() -> None:
    solver, state = _zero_state(MUSCLE_XML)
    cyclic: list = []
    cyclic.append(cyclic)
    for bad in (cyclic, [10**400]):
        with pytest.raises(ValueError):
            solver.validate_solution(**(state | {"qacc": bad}))
