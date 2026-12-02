"""Closed-loop dual-grip projection wiring for native_viewer_export (#16082).

Every export runs :func:`seat_grip_closure` after the hands are posed (panel
th_c1d77e90703a): the modern grip moves the trail weld onto the skinned wrist
without refitting the bundle's arms, leaving the trail forearm 47.7 mm off.
"""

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


def closure_chain_dofs(
    model: Any,
    site_a: str = DEFAULT_CLOSURE_SITE_A,
    site_b: str = DEFAULT_CLOSURE_SITE_B,
) -> tuple[str, ...]:
    """Joints on ``site_a``'s branch below its common ancestor with ``site_b``:
    the trail arm, whichever hand leads, so seating never moves the club.
    Raises ``ValueError`` for a missing site or a branch without a joint."""
    import mujoco

    chains = []
    for site in (site_a, site_b):
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site)
        if index < 0:
            raise ValueError(f"model has no closure site {site!r}")
        chain: list[int] = []
        body = int(model.site_bodyid[index])
        while body > 0:
            chain, body = [*chain, body], int(model.body_parentid[body])
        chains.append(chain)
    branch = set(chains[0]) - set(chains[1])
    names = tuple(
        model.joint(j).name for j in range(model.njnt) if model.jnt_bodyid[j] in branch
    )
    if not names:
        raise ValueError(f"no joint between {site_a!r} and {site_b!r}")
    return names


def seat_grip_closure(
    model: Any, data: Any, q_bundle: ArrayLike, coordinate_order: Sequence[str]
) -> NDArray[np.float64]:
    """Bundle ``q`` with the trail hand seated on the club, for every export.

    A model without both closure sites gets a copy of ``q`` back; otherwise the
    trail arm (:func:`closure_chain_dofs`) is projected onto the closure, and
    :class:`ClosedLoopGripError` is raised when that does not converge.
    """
    import mujoco

    sites = (DEFAULT_CLOSURE_SITE_A, DEFAULT_CLOSURE_SITE_B)
    if any(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) < 0 for s in sites):
        return np.array(q_bundle, dtype=np.float64)
    dofs = closure_chain_dofs(model)
    return project_bundle_q_for_worker(
        model, data, q_bundle, coordinate_order, active_dof_names=dofs
    )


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
