"""Foot forces and joint torques for a solved flexible swing (#17860).

The two-hand weld is internal, so only the feet can supply the six root rows of
M a + b. Solve those first, without any root actuator. What unilateral,
friction-limited feet cannot supply is returned as the root residual. The weld
load then follows from minimum joint effort. The split between feet and between
hands is therefore model dependent.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from src.shared.python.loop_nullspace.qp_core import (
    QPConstraints,
    friction_cone_rows,
    solve_qp,
)
from src.shared.python.motion_matching.multi_engine_torque_allocator import (
    MujocoForceAdapter,
)
from src.shared.python.motion_matching.pipeline.weld_projection import WELD_TOL

Array = NDArray[np.float64]
ROOT_DOF = 6
#: Largest unbalanced root load (N and N m), the WP-21 admission tolerance.
ROOT_TOLERANCE = 1e-6
_FORCE_SCALE_N = 100.0


class FrameLoads(NamedTuple):
    """Actuator torques in N m and the unsupplied root load in N and N m."""

    torque_nm: Array
    root: Array


def foot_forces(jacobian: Array, demand: Array, mu: float) -> tuple[Array, Array]:
    """Return contact forces and the root demand they leave unbalanced.

    jacobian holds three world rows per touching contact (Z up) by six root
    columns. Prefer the smallest forces that balance exactly. If none exist,
    return the feasible forces with the least squared residual.
    """
    count = jacobian.shape[0]
    if jacobian.shape != (count, ROOT_DOF) or count % 3 or demand.shape != (ROOT_DOF,):
        raise ValueError("Expected three rows per contact and six root columns")
    if not np.isfinite(demand).all() or not np.isfinite(mu) or mu <= 0:
        raise ValueError("Expected finite demand and positive friction")
    if not count:
        return np.zeros(0), demand.copy()
    rows = jacobian.T
    target = demand / _FORCE_SCALE_N
    parts = [
        friction_cone_rows(count, (i, i + 1, i + 2), np.eye(3), mu)
        for i in range(0, count, 3)
    ]
    cones = [cone for cone, _, _ in parts]
    lift = np.vstack([row.toarray() for _, row, _ in parts])
    floor = np.zeros(len(lift))
    exact = solve_qp(
        np.eye(count),
        np.zeros(count),
        QPConstraints(rows, target, lift, floor, cones=cones),
    ).x
    if exact is not None:
        force = np.asarray(exact) * _FORCE_SCALE_N
        residual = demand - rows @ force
        if np.abs(residual).max() <= ROOT_TOLERANCE:
            return force, residual
    # A free residual variable keeps this problem well conditioned.
    size = count + ROOT_DOF
    padded = [
        friction_cone_rows(size, (i, i + 1, i + 2), np.eye(3), mu)[0]
        for i in range(0, count, 3)
    ]
    weights = np.concatenate((np.full(count, 1e-9), np.ones(ROOT_DOF)))
    nearest = solve_qp(
        np.diag(weights),
        np.zeros(size),
        QPConstraints(
            A_eq=np.hstack((rows, np.eye(ROOT_DOF))),
            b_eq=target,
            A_ub=np.hstack((lift, np.zeros((len(lift), ROOT_DOF)))),
            b_ub=floor,
            cones=padded,
        ),
    ).x
    if nearest is None:
        raise ValueError("The foot force problem did not solve")
    force = np.asarray(nearest)[:count] * _FORCE_SCALE_N
    return force, demand - rows @ force


def frame_loads(
    model: MujocoForceAdapter,
    state: tuple[Array, Array, Array],
    touching: NDArray[np.bool_],
    mu: float,
) -> FrameLoads:
    """Allocate one frame of native-order position, rate and acceleration."""
    q, v, a = state
    demand = model.compute_inverse_dynamics(q, v, a)
    ground = model.compute_contact_jacobian(q)[np.repeat(touching, 3)]
    grip = model.compute_grip_jacobian(q)
    # Both weld sites ride on the root, so only the closure gap remains here.
    if np.abs(grip[:, :ROOT_DOF]).max() > WELD_TOL:
        raise ValueError("The grip weld must be internal to the body")
    force, root = foot_forces(ground[:, :ROOT_DOF], demand[:ROOT_DOF], mu)
    joints = list(model.actuated_indices)
    torque = (demand - ground.T @ force)[joints]
    weld = grip[:, joints].T
    multiplier = np.linalg.lstsq(weld, torque, rcond=None)[0]
    return FrameLoads(torque - weld @ multiplier, root)
