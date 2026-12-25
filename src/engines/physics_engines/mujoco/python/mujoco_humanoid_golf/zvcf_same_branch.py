"""ADR-0062 D5 ``same_branch`` zvcf/2 for the MuJoCo adapter (#16152, P2).

MuJoCo resolves equality constraints and contacts with a convex soft-constraint
solve, so no hard projector ``H = M^-1 P_c`` exists. The adapter evaluates the
declared plant as a black box instead:

    zvcf/2 = a(q, v, tau) - a(q, v, 0)

with ``tau`` a generalized force (``B = I``, applied through ``qfrc_applied``)
and actuator controls and Cartesian loads held at zero in both solves, exactly
as :meth:`MuJoCoPhysicsEngine.compute_ztcf` does.

The difference is certified only when it is the exact affine response of one
constraint branch. MuJoCo's Gauss cost is piecewise quadratic in ``qacc`` with
a linear dependence on ``tau``; on a fixed set of row states the minimiser is
affine in ``tau`` and that set's parameter region is convex, so equal row
types, ids and states at ``0`` and ``tau`` place the whole segment on one
branch. On it, quadratic rows give ``(M + J^T D J)^-1 tau`` exactly.

Fail-closed preconditions (``UnsupportedCounterfactualError``, never a
fallback value):

- the Newton solver, which is exact on a fixed quadratic branch (PGS and CG
  stop at a tolerance), with no noslip post-process;
- both solves converge before ``opt.iterations``;
- no elliptic-cone rows, whose cost is not quadratic on a branch;
- identical constraint rows and row states in both solves.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from src.shared.python.core.contracts import check_finite, require
from src.shared.python.engine_core.mujoco_compat import (
    actuation_disabled,
    require_strict_float64_vector,
)
from src.shared.python.simulation_backends.zvcf_v2 import (
    UnsupportedCounterfactualError,
)

__all__ = ["ConstraintBranch", "actuator_zvcf", "same_branch_zvcf"]

# Inputs a solve overwrites; restored afterwards so the caller's state is intact.
_SAVED_FIELDS = ("qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied")
_CONE_STATE = int(mujoco.mjtConstraintState.mjCNSTRSTATE_CONE)


@dataclass(frozen=True)
class ConstraintBranch:
    """Constraint rows and their solver states after one ``mj_forward``."""

    efc_type: tuple[int, ...]
    efc_id: tuple[int, ...]
    efc_state: tuple[int, ...]

    @classmethod
    def of(cls, model: mujoco.MjModel, data: mujoco.MjData) -> ConstraintBranch:
        """Branch of the converged ``qacc`` held in ``data`` after ``mj_forward``.

        ``mj_forward`` leaves ``efc_state`` from an intermediate Newton iterate
        (rows reported satisfied can still carry quadratic force), so the
        states are re-derived with MuJoCo's own ``mj_constraintUpdate`` at
        ``jar = J qacc - a_ref``.
        """
        rows = int(data.nefc)
        jar = np.zeros(rows)
        mujoco.mj_mulJacVec(model, data, jar, data.qacc)
        jar -= data.efc_aref[:rows]
        mujoco.mj_constraintUpdate(model, data, jar, np.zeros(1), 0)
        return cls(
            tuple(int(x) for x in data.efc_type[:rows]),
            tuple(int(x) for x in data.efc_id[:rows]),
            tuple(int(x) for x in data.efc_state[:rows]),
        )


def _require_exact_solver(model: mujoco.MjModel) -> None:
    """Fail closed unless the solve is exact on a fixed branch."""
    if model.opt.solver != mujoco.mjtSolver.mjSOL_NEWTON:
        raise UnsupportedCounterfactualError(
            "same_branch zvcf/2 needs the Newton solver; PGS and CG stop at a "
            "tolerance, so their difference is not the exact affine response"
        )
    if model.opt.noslip_iterations > 0:
        raise UnsupportedCounterfactualError(
            "same_branch zvcf/2 refuses the noslip post-process (not affine)"
        )


def _solve(
    model: mujoco.MjModel, data: mujoco.MjData, generalized_force: np.ndarray
) -> tuple[np.ndarray, ConstraintBranch]:
    """``qacc`` and its branch for one applied generalized force."""
    data.qfrc_applied[:] = generalized_force
    mujoco.mj_forward(model, data)
    islands = max(int(data.nisland), 1)
    if int(np.max(data.solver_niter[:islands])) >= model.opt.iterations:
        raise UnsupportedCounterfactualError(
            "same_branch zvcf/2: the constraint solve did not converge"
        )
    branch = ConstraintBranch.of(model, data)
    if _CONE_STATE in branch.efc_state:
        raise UnsupportedCounterfactualError(
            "same_branch zvcf/2 refuses elliptic-cone rows (not quadratic)"
        )
    return data.qacc.copy(), branch


def _require_state(model: mujoco.MjModel, q: np.ndarray, v: np.ndarray) -> None:
    require(q.shape == (model.nq,), f"q must have shape ({model.nq},)", q.shape)
    require(v.shape == (model.nv,), f"v must have shape ({model.nv},)", v.shape)
    require(check_finite(q) and check_finite(v), "q and v must be finite")


def same_branch_zvcf(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    q: np.ndarray,
    v: np.ndarray,
    tau: np.ndarray,
) -> np.ndarray:
    """ADR-0062 ``zvcf/2 = a(q, v, tau) - a(q, v, 0)`` on one frozen branch.

    Preconditions (``ValueError``): finite ``q`` ``(nq,)``, ``v`` and ``tau``
    ``(nv,)``. Raises ``UnsupportedCounterfactualError`` when the module's
    fail-closed conditions are not met.

    Postconditions: returns a finite ``(nv,)`` array; ``data``'s ``qpos``,
    ``qvel``, ``ctrl``, ``qfrc_applied`` and ``xfrc_applied`` are restored and
    re-forwarded, also on failure.
    """
    q_arr = np.asarray(q, dtype=float).reshape(-1)
    v_arr = np.asarray(v, dtype=float).reshape(-1)
    tau_arr = np.asarray(tau, dtype=float).reshape(-1)
    _require_state(model, q_arr, v_arr)
    require(tau_arr.shape == (model.nv,), f"tau must have shape ({model.nv},)")
    require(check_finite(tau_arr), "tau must be finite", value=tau_arr)
    _require_exact_solver(model)
    saved = {name: getattr(data, name).copy() for name in _SAVED_FIELDS}
    try:
        data.qpos[:] = q_arr
        data.qvel[:] = v_arr
        data.ctrl[:] = 0.0
        data.xfrc_applied[:] = 0.0
        a_zero, branch_zero = _solve(model, data, np.zeros(model.nv))
        a_tau, branch_tau = _solve(model, data, tau_arr)
    finally:
        for name, value in saved.items():
            getattr(data, name)[:] = value
        mujoco.mj_forward(model, data)
    if branch_tau != branch_zero:
        raise UnsupportedCounterfactualError(
            "same_branch zvcf/2: the constraint branch changed between "
            "a(q, v, 0) and a(q, v, tau)"
        )
    result = a_tau - a_zero
    if not (check_finite(a_zero) and check_finite(a_tau) and check_finite(result)):
        raise UnsupportedCounterfactualError(
            "same_branch zvcf/2: non-finite acceleration encountered (fail-closed)"
        )
    return result


def actuator_zvcf(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    qpos: np.ndarray,
    qvel: np.ndarray,
    ctrl: np.ndarray,
) -> np.ndarray:
    """``zvcf/2`` for the actuator torque applied at ``(qpos, qvel, ctrl)``.

    The torque is read at the observed state, because servo and damper forces
    depend on velocity. Actuation is then disabled, so the zero-torque solve is
    exactly the ZTCF drift and ``ztcf + zvcf`` is the observed acceleration.

    ``data`` is scratch: it is left at the given state with actuation disabled.
    Raises ``UnsupportedCounterfactualError`` as :func:`same_branch_zvcf` does.
    """
    qpos_v = require_strict_float64_vector(qpos, "qpos", length=model.nq)
    qvel_v = require_strict_float64_vector(qvel, "qvel", length=model.nv)
    ctrl_v = require_strict_float64_vector(ctrl, "ctrl", length=model.nu)
    data.qpos[:] = qpos_v
    data.qvel[:] = qvel_v
    data.ctrl[:] = ctrl_v
    mujoco.mj_forward(model, data)
    tau = data.qfrc_actuator.copy()
    with actuation_disabled(model, int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)):
        return same_branch_zvcf(model, data, qpos_v, qvel_v, tau)
