"""Closed-loop dual-grip projection wiring for native_viewer_export (#16082)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.shared.python.biomechanics.load_audit import (
    ProjectorAuditResult,
    audit_velocity_vs_grasp_kernel,
)
from src.shared.python.loop_nullspace.grip_projection import (
    DEFAULT_CLOSURE_SITE_A,
    DEFAULT_CLOSURE_SITE_B,
    DEFAULT_ORI_TOL_RAD,
    DEFAULT_POS_TOL_M,
    DEFAULT_RIGHT_ARM_DOFS,
    GripProjectionConfig,
    compute_closure_jacobian,
    project_grip_pose,
)


class ClosedLoopGripError(RuntimeError):
    """Raised when closed-loop dual-grip projection fails to converge."""


def project_bundle_q_for_worker(
    model: Any,
    data: Any,
    q_bundle: ArrayLike,
    coordinate_order: Sequence[str],
    *,
    active_dof_names: Sequence[str] = DEFAULT_RIGHT_ARM_DOFS,
    config: GripProjectionConfig | None = None,
) -> NDArray[np.float64]:
    """Project bundle-ordered ``q`` onto the dual-grip closure manifold before ``mj_forward``.

    Raises :class:`ClosedLoopGripError` if closure does not converge within
    ``DEFAULT_POS_TOL_M`` / ``DEFAULT_ORI_TOL_RAD`` (fail closed).
    """
    q_arr = np.asarray(q_bundle, dtype=np.float64)
    if q_arr.shape != (len(coordinate_order),) or not bool(np.isfinite(q_arr).all()):
        raise ValueError(
            f"q_bundle must be finite with shape ({len(coordinate_order)},), got {q_arr.shape}"
        )
    adr = [int(model.joint(name).qposadr[0]) for name in coordinate_order]
    q_full = np.asarray(data.qpos, dtype=np.float64).copy()
    q_full[adr] = q_arr
    cfg = config or GripProjectionConfig(
        pos_tol_m=DEFAULT_POS_TOL_M,
        ori_tol_rad=DEFAULT_ORI_TOL_RAD,
    )
    projected = project_grip_pose(
        model,
        data,
        q_full,
        active_dof_names=active_dof_names,
        site_a=DEFAULT_CLOSURE_SITE_A,
        site_b=DEFAULT_CLOSURE_SITE_B,
        config=cfg,
    )
    if not projected.converged:
        raise ClosedLoopGripError(
            "Closed-loop grip projection failed to converge: "
            f"pos_error_m={projected.residual.pos_error_m:.3e}, "
            f"ori_error_rad={projected.residual.ori_error_rad:.3e}"
        )
    return np.asarray(projected.qpos[adr], dtype=np.float64)


def audit_closure_projector(
    model: Any,
    data: Any,
    grasp_map_g: ArrayLike,
) -> ProjectorAuditResult:
    """Audit the closure velocity null-space projector against ``grasp_map_g``."""
    j_c, _ = compute_closure_jacobian(
        model,
        data,
        site_a=DEFAULT_CLOSURE_SITE_A,
        site_b=DEFAULT_CLOSURE_SITE_B,
    )
    return audit_velocity_vs_grasp_kernel(j_c, grasp_map_g)
