"""ADR-0062 ``same_branch`` zvcf/2 for the MuJoCo adapter (#16152, P2 MuJoCo row).

MuJoCo solves equality constraints and contacts as soft constraints. On a
frozen constraint branch whose rows are all quadratic, the Gauss principle
gives ``(M + J^T D J) a = M a_u + J^T D a_ref`` with ``a_ref`` independent of
the applied input, so the declared soft plant has the exact control operator

    zvcf/2 = a(q, v, tau) - a(q, v, 0) = (M + J^T D J)^-1 tau      (B = I).

The oracle reads ``M``, ``J`` and ``D`` from MuJoCo and solves that linear
system itself; it never calls the adapter's difference. The bound is the
backward-stable linear-solve bound ``64 eps cond(K) |ref|``, never widened.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.physics_engine import (  # noqa: E402, E501
    MuJoCoPhysicsEngine,
)
from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.zvcf_same_branch import (  # noqa: E402, E501
    ConstraintBranch,
)
from src.shared.python.simulation_backends.zvcf_v2 import (  # noqa: E402
    AdapterCapability,
    UnsupportedCounterfactualError,
)

pytestmark = pytest.mark.unit

_EPS = float(np.finfo(float).eps)
_GOLFER = (
    Path(__file__).resolve().parents[4]
    / "src/engines/physics_engines/mujoco/models/generated/golfer.xml"
)

# Three-link chain closed to the world by a connect constraint, with joint
# damping and a preloaded spring so ZTCF carries terms ZVCF must exclude.
_CLOSED_CHAIN = """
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
</mujoco>
"""

# A ball resting on the floor: an upward push large enough to lift it moves
# its contact rows off the active branch.
_BALL_ON_FLOOR = """
<mujoco>
  <option gravity="0 0 -9.81" solver="{solver}"/>
  <worldbody>
    <geom type="plane" size="2 2 .1"/>
    <body name="ball" pos="0 0 .0995">
      <freejoint/>
      <geom type="sphere" size=".1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""

Q = np.array([0.3, -0.9, 0.5])
V = np.array([0.4, -1.1, 2.0])
TAU = np.array([1.5, -2.0, 0.7])


def _engine(xml: str) -> MuJoCoPhysicsEngine:
    engine = MuJoCoPhysicsEngine()
    engine.load_from_string(xml)
    return engine


def _golfer() -> MuJoCoPhysicsEngine:
    engine = MuJoCoPhysicsEngine()
    engine.load_from_path(str(_GOLFER))
    return engine


def _model(engine: MuJoCoPhysicsEngine) -> Any:
    assert engine.model is not None
    return engine.model


def _data(engine: MuJoCoPhysicsEngine) -> Any:
    assert engine.data is not None
    return engine.data


def _soft_operator_reference(
    engine: MuJoCoPhysicsEngine, q: np.ndarray, v: np.ndarray, tau: np.ndarray
) -> tuple[np.ndarray, float]:
    """``(M + J_a^T D_a J_a)^-1 tau`` over the rows active at ``a(q, v, tau)``.

    Equality rows are always quadratic; a pyramidal contact row is active when
    ``J a - a_ref < 0``. Returns the reference and ``cond(K)``.
    """
    model = _model(engine)
    data = mujoco.MjData(model)
    data.qpos[:] = q
    data.qvel[:] = v
    data.qfrc_applied[:] = tau
    mujoco.mj_forward(model, data)
    rows = data.nefc
    jac = np.asarray(data.efc_J[: rows * model.nv]).reshape(rows, model.nv)
    jar = jac @ data.qacc - data.efc_aref[:rows]
    equality = data.efc_type[:rows] == mujoco.mjtConstraint.mjCNSTR_EQUALITY
    contact = data.efc_type[:rows] == mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL
    assert np.all(equality | contact)
    active = equality | (jar < 0.0)
    mass = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, mass, data.qM)
    weights = np.diag(data.efc_D[:rows][active])
    stiff = mass + jac[active].T @ weights @ jac[active]
    return np.linalg.solve(stiff, tau), float(np.linalg.cond(stiff))


def _assert_machine_precision(
    actual: np.ndarray, reference: np.ndarray, cond: float
) -> None:
    bound = 64.0 * _EPS * cond * float(np.max(np.abs(reference)))
    assert float(np.max(np.abs(actual - reference))) <= bound


def test_mujoco_declares_same_branch_capability() -> None:
    engine = _engine(_CLOSED_CHAIN)
    assert engine.counterfactual_capability() is AdapterCapability.SAME_BRANCH


def test_zvcf_v2_equals_exact_soft_operator_under_closure() -> None:
    engine = _engine(_CLOSED_CHAIN)
    reference, cond = _soft_operator_reference(engine, Q, V, TAU)
    _assert_machine_precision(engine.compute_zvcf_v2(Q, V, TAU), reference, cond)


def test_zvcf_v2_is_not_the_unprojected_m_inverse_tau() -> None:
    engine = _engine(_CLOSED_CHAIN)
    data = mujoco.MjData(_model(engine))
    data.qpos[:] = Q
    mujoco.mj_forward(_model(engine), data)
    mass = np.zeros((3, 3))
    mujoco.mj_fullM(_model(engine), mass, data.qM)
    unprojected = np.linalg.solve(mass, TAU)
    gap = np.max(np.abs(engine.compute_zvcf_v2(Q, V, TAU) - unprojected))
    assert gap > 1.0


def test_zvcf_v2_is_velocity_independent_and_superposes() -> None:
    engine = _engine(_CLOSED_CHAIN)
    reference, cond = _soft_operator_reference(engine, Q, np.zeros(3), TAU)
    _assert_machine_precision(
        engine.compute_zvcf_v2(Q, np.zeros(3), TAU), reference, cond
    )
    _assert_machine_precision(engine.compute_zvcf_v2(Q, V, TAU), reference, cond)
    tau_2 = np.array([-0.4, 0.9, 3.1])
    summed = engine.compute_zvcf_v2(Q, V, TAU) + engine.compute_zvcf_v2(Q, V, tau_2)
    reference_sum, cond_sum = _soft_operator_reference(engine, Q, V, TAU + tau_2)
    _assert_machine_precision(summed, reference_sum, cond_sum)


def test_branch_change_fails_closed_and_restores_state() -> None:
    engine = _engine(_BALL_ON_FLOOR.format(solver="Newton"))
    data = _data(engine)
    q = data.qpos.copy()
    v = np.zeros(6)
    data.ctrl[:] = 0.0
    data.qfrc_applied[:] = np.arange(6.0)
    mujoco.mj_forward(_model(engine), data)
    small = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    assert np.all(np.isfinite(engine.compute_zvcf_v2(q, v, small)))
    lift = np.array([0.0, 0.0, 500.0, 0.0, 0.0, 0.0])
    with pytest.raises(UnsupportedCounterfactualError, match="branch"):
        engine.compute_zvcf_v2(q, v, lift)
    np.testing.assert_array_equal(data.qfrc_applied, np.arange(6.0))
    np.testing.assert_array_equal(data.qpos, q)


def test_iterative_solver_without_exact_branch_fails_closed() -> None:
    engine = _engine(_BALL_ON_FLOOR.format(solver="PGS"))
    q = _data(engine).qpos.copy()
    with pytest.raises(UnsupportedCounterfactualError, match="Newton"):
        engine.compute_zvcf_v2(q, np.zeros(6), np.ones(6))


@pytest.mark.parametrize(
    "tau", [np.ones(2), np.array([np.nan, 0.0, 0.0]), np.array([np.inf, 0, 0])]
)
def test_tau_precondition(tau: np.ndarray) -> None:
    engine = _engine(_CLOSED_CHAIN)
    with pytest.raises(ValueError, match="tau"):
        engine.compute_zvcf_v2(Q, V, tau)


def test_golfer_grip_weld_and_ground_contacts_match_soft_operator() -> None:
    engine = _golfer()
    rng = np.random.default_rng(1)
    nv = _model(engine).nv
    tau = rng.normal(size=nv)
    v = 0.5 * rng.normal(size=nv)
    q = _model(engine).qpos0.copy()
    reference, cond = _soft_operator_reference(engine, q, v, tau)
    zvcf = engine.compute_zvcf_v2(q, v, tau)
    _assert_machine_precision(zvcf, reference, cond)
    data = mujoco.MjData(_model(engine))
    mujoco.mj_forward(_model(engine), data)
    mass = np.zeros((nv, nv))
    mujoco.mj_fullM(_model(engine), mass, data.qM)
    assert np.max(np.abs(zvcf - np.linalg.solve(mass, tau))) > 1.0


def test_branch_states_agree_with_converged_row_forces() -> None:
    engine = _golfer()
    data = mujoco.MjData(_model(engine))
    data.qvel[:] = 0.5 * np.random.default_rng(1).normal(size=_model(engine).nv)
    mujoco.mj_forward(_model(engine), data)
    states = np.array(ConstraintBranch.of(_model(engine), data).efc_state)
    satisfied = states == mujoco.mjtConstraintState.mjCNSTRSTATE_SATISFIED
    assert not np.any(data.efc_force[: data.nefc][satisfied])
