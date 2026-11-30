"""Closed-loop MuJoCo grip projection and velocity/acceleration null-space tools (#16082 PR-A1)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.shared.python.loop_nullspace.evidence import check_shape, readonly_float

Array = NDArray[np.float64]

MAX_PLAYBACK_DT_S: float = 1.0 / 60.0
DEFAULT_POS_TOL_M: float = 5e-3
DEFAULT_ORI_TOL_RAD: float = 5e-3
DEFAULT_VEL_TOL_MPS: float = 1e-6
DEFAULT_ACC_TOL_MPS2: float = 1e-6
DEFAULT_PROJ_TOL: float = 1e-10
DEFAULT_CLOSURE_SITE_A: str = "native_closure_a"
DEFAULT_CLOSURE_SITE_B: str = "native_closure_b"
DEFAULT_RIGHT_ARM_DOFS: tuple[str, ...] = (
    "RScapInputX",
    "RScapInputY",
    "RSInputX",
    "RSInputY",
    "RSInputZ",
    "REInput",
    "RFInput",
    "RWInputX",
    "RWInputY",
)


def _freeze(obj: object, **fields: Any) -> None:
    for k, v in fields.items():
        object.__setattr__(obj, k, v)


@dataclass(frozen=True)
class GripClosureResidual:
    """World-frame 6-D dual-grip closure residual between hand and club sites."""

    pos_error_vec_m: Array
    ori_error_vec_rad: Array
    pos_error_m: float
    ori_error_rad: float

    def __post_init__(self) -> None:
        pv = readonly_float(self.pos_error_vec_m, "pos_error_vec_m")
        ov = readonly_float(self.ori_error_vec_rad, "ori_error_vec_rad")
        check_shape(pv, (3,), "pos_error_vec_m")
        check_shape(ov, (3,), "ori_error_vec_rad")
        pe, oe = float(self.pos_error_m), float(self.ori_error_rad)
        if not np.isfinite(pe) or pe < 0.0 or not np.isfinite(oe) or oe < 0.0:
            raise ValueError("pos_error_m and ori_error_rad must be finite and >= 0")
        object.__setattr__(self, "pos_error_vec_m", pv)
        object.__setattr__(self, "ori_error_vec_rad", ov)
        object.__setattr__(self, "pos_error_m", pe)
        object.__setattr__(self, "ori_error_rad", oe)


@dataclass(frozen=True)
class ProjectedSwingPose:
    """Result of projecting a single configuration onto the grip weld manifold."""

    qpos: Array
    residual: GripClosureResidual
    iterations: int
    converged: bool
    active_dof_names: tuple[str, ...]

    def __post_init__(self) -> None:
        q = readonly_float(self.qpos, "qpos")
        if q.ndim != 1 or q.size == 0 or self.iterations < 0:
            raise ValueError("Invalid qpos or iterations")
        if not self.active_dof_names or not isinstance(
            self.residual, GripClosureResidual
        ):
            raise ValueError("Invalid active_dof_names or residual")
        _freeze(self, qpos=q, active_dof_names=tuple(self.active_dof_names))


@dataclass(frozen=True)
class ProjectedSwingTrajectory:
    """Sub-stepped (>= 60 fps) trajectory with closed-loop grip projection."""

    times_s: Array
    qpos: Array
    residuals: tuple[GripClosureResidual, ...]
    dt_s: float
    fps: float
    max_pos_error_m: float
    max_ori_error_rad: float
    all_converged: bool

    def __post_init__(self) -> None:
        t = readonly_float(self.times_s, "times_s")
        q = readonly_float(self.qpos, "qpos")
        if t.ndim != 1 or t.size < 2 or np.any(np.diff(t) <= 0.0):
            raise ValueError("times_s must be strictly increasing 1-D with >= 2 points")
        if q.ndim != 2 or q.shape[0] != t.size or q.shape[1] == 0:
            raise ValueError("qpos shape mismatch with times_s")
        if len(self.residuals) != t.size:
            raise ValueError("residuals length mismatch with times_s")
        dt = float(self.dt_s)
        if not np.isfinite(dt) or dt <= 0.0 or dt > MAX_PLAYBACK_DT_S + 1e-12:
            raise ValueError(f"dt_s={dt} must be in (0, {MAX_PLAYBACK_DT_S}]")
        object.__setattr__(self, "times_s", t)
        object.__setattr__(self, "qpos", q)
        object.__setattr__(self, "residuals", tuple(self.residuals))


def _site_error_6d(mj_data: Any, id_a: int, id_b: int) -> tuple[Array, Array]:
    pv = np.asarray(mj_data.site_xpos[id_a] - mj_data.site_xpos[id_b], dtype=float)
    ra = np.asarray(mj_data.site_xmat[id_a], dtype=float).reshape(3, 3)
    rb = np.asarray(mj_data.site_xmat[id_b], dtype=float).reshape(3, 3)
    return pv, np.asarray(Rotation.from_matrix(ra @ rb.T).as_rotvec(), dtype=float)


def measure_grip_closure_residual(
    mj_model: Any,
    mj_data: Any,
    qpos: Array | None = None,
    site_a: str = DEFAULT_CLOSURE_SITE_A,
    site_b: str = DEFAULT_CLOSURE_SITE_B,
) -> GripClosureResidual:
    """Evaluate 6-D dual-grip closure residual after ``mj_forward``."""
    import mujoco

    if qpos is not None:
        q_arr = np.asarray(qpos, dtype=float)
        check_shape(q_arr, (mj_model.nq,), "qpos")
        mj_data.qpos[:] = q_arr
    mujoco.mj_forward(mj_model, mj_data)
    pv, ov = _site_error_6d(
        mj_data, int(mj_model.site(site_a).id), int(mj_model.site(site_b).id)
    )
    return GripClosureResidual(
        pv, ov, float(np.linalg.norm(pv)), float(np.linalg.norm(ov))
    )


def compute_closure_jacobian(
    mj_model: Any,
    mj_data: Any,
    site_a: str = DEFAULT_CLOSURE_SITE_A,
    site_b: str = DEFAULT_CLOSURE_SITE_B,
) -> tuple[Array, Array]:
    """Compute world-frame 6 x nv closure Jacobian ``J_c`` and ``J_dot_c``."""
    import mujoco

    nv = int(mj_model.nv)
    jacs, ddots = [], []
    for sid in (int(mj_model.site(site_a).id), int(mj_model.site(site_b).id)):
        jac, jdot = np.zeros((6, nv), dtype=float), np.zeros((6, nv), dtype=float)
        mujoco.mj_jacSite(mj_model, mj_data, jac[:3], jac[3:], sid)
        mujoco.mj_jacDot(
            mj_model,
            mj_data,
            jdot[:3],
            jdot[3:],
            mj_data.site_xpos[sid],
            int(mj_model.site_bodyid[sid]),
        )
        jacs.append(jac)
        ddots.append(jdot)
    return jacs[0] - jacs[1], ddots[0] - ddots[1]


def project_grip_pose(
    mj_model: Any,
    mj_data: Any,
    qpos: Array,
    *,
    active_dof_names: Sequence[str] = DEFAULT_RIGHT_ARM_DOFS,
    site_a: str = DEFAULT_CLOSURE_SITE_A,
    site_b: str = DEFAULT_CLOSURE_SITE_B,
    pos_tol_m: float = DEFAULT_POS_TOL_M,
    ori_tol_rad: float = DEFAULT_ORI_TOL_RAD,
    max_iters: int = 50,
    damping: float = 1e-4,
    max_step_rad: float = 0.5,
) -> ProjectedSwingPose:
    """Project ``qpos`` onto the dual-grip weld manifold BEFORE ``mj_forward``."""
    import mujoco

    if max_iters < 1 or damping <= 0.0 or not np.isfinite(damping):
        raise ValueError("max_iters >= 1 and positive finite damping required")
    if not active_dof_names:
        raise ValueError("active_dof_names must not be empty")
    q_work = np.asarray(qpos, dtype=float).copy()
    check_shape(q_work, (mj_model.nq,), "qpos")
    q_idx = [int(mj_model.joint(n).qposadr[0]) for n in active_dof_names]
    v_idx = [int(mj_model.joint(n).dofadr[0]) for n in active_dof_names]
    id_a = int(mj_model.site(site_a).id)
    id_b = int(mj_model.site(site_b).id)
    nv = int(mj_model.nv)
    jac_a, jac_b = np.zeros((6, nv), dtype=float), np.zeros((6, nv), dtype=float)
    reg = (damping**2) * np.eye(6, dtype=float)

    iterations = 0
    for it in range(max_iters):
        mj_data.qpos[:] = q_work
        mujoco.mj_kinematics(mj_model, mj_data)
        pv, ov = _site_error_6d(mj_data, id_a, id_b)
        if np.linalg.norm(pv) <= pos_tol_m and np.linalg.norm(ov) <= ori_tol_rad:
            break
        mujoco.mj_jacSite(mj_model, mj_data, jac_a[:3], jac_a[3:], id_a)
        mujoco.mj_jacSite(mj_model, mj_data, jac_b[:3], jac_b[3:], id_b)
        j_sub = (jac_a - jac_b)[:, v_idx]
        dq = -j_sub.T @ np.linalg.solve(j_sub @ j_sub.T + reg, np.concatenate((pv, ov)))
        step = float(np.max(np.abs(dq)))
        if step > max_step_rad:
            dq = dq * (max_step_rad / step)
        q_work[q_idx] += dq
        iterations = it + 1

    res = measure_grip_closure_residual(mj_model, mj_data, q_work, site_a, site_b)
    return ProjectedSwingPose(
        qpos=q_work,
        residual=res,
        iterations=iterations,
        converged=res.pos_error_m <= pos_tol_m and res.ori_error_rad <= ori_tol_rad,
        active_dof_names=tuple(active_dof_names),
    )


def compute_velocity_projector(
    J_c: Array, *, proj_tol: float = DEFAULT_PROJ_TOL, rcond: float = 1e-10
) -> Array:
    """Compute velocity null-space projector ``N = I - J_c^+ J_c``."""
    j_arr = np.asarray(J_c, dtype=float)
    if j_arr.ndim != 2 or not np.isfinite(j_arr).all():
        raise ValueError("J_c must be a finite 2-D matrix")
    n_mat = np.eye(j_arr.shape[1]) - np.linalg.pinv(j_arr, rcond=rcond) @ j_arr
    err_null = float(np.linalg.norm(j_arr @ n_mat))
    err_idem = float(np.linalg.norm(n_mat @ n_mat - n_mat))
    if max(err_null, err_idem) > proj_tol:
        raise ValueError("Velocity projector failed null-space or idempotence check")
    return n_mat


def project_velocity_closure(
    J_c: Array,
    v: Array,
    *,
    tol: float = DEFAULT_VEL_TOL_MPS,
    proj_tol: float = DEFAULT_PROJ_TOL,
    rcond: float = 1e-10,
) -> Array:
    """Project generalized velocity ``v`` onto ``ker(J_c)`` enforcing ``||J_c v|| <= tol``."""
    v_arr = np.asarray(v, dtype=float)
    check_shape(v_arr, (J_c.shape[1],), "v")
    v_proj = compute_velocity_projector(J_c, proj_tol=proj_tol, rcond=rcond) @ v_arr
    if float(np.linalg.norm(J_c @ v_proj)) > tol:
        raise ValueError("Velocity closure residual exceeds tolerance")
    return v_proj


def project_acceleration_closure(
    J_c: Array,
    J_dot_c: Array,
    v: Array,
    a: Array,
    *,
    tol: float = DEFAULT_ACC_TOL_MPS2,
    proj_tol: float = DEFAULT_PROJ_TOL,
    rcond: float = 1e-10,
) -> Array:
    """Project generalized acceleration ``a`` enforcing ``||J_c a + J_dot_c v|| <= tol``."""
    j_arr, jd_arr = np.asarray(J_c, dtype=float), np.asarray(J_dot_c, dtype=float)
    check_shape(jd_arr, j_arr.shape, "J_dot_c")
    v_arr, a_arr = np.asarray(v, dtype=float), np.asarray(a, dtype=float)
    check_shape(v_arr, (j_arr.shape[1],), "v")
    check_shape(a_arr, (j_arr.shape[1],), "a")
    n_mat = compute_velocity_projector(j_arr, proj_tol=proj_tol, rcond=rcond)
    a_proj = n_mat @ a_arr - np.linalg.pinv(j_arr, rcond=rcond) @ (jd_arr @ v_arr)
    if float(np.linalg.norm(j_arr @ a_proj + jd_arr @ v_arr)) > tol:
        raise ValueError("Acceleration closure residual exceeds tolerance")
    return a_proj


def project_trajectory_60fps(
    mj_model: Any,
    mj_data: Any,
    times_s: Array,
    qpos_traj: Array,
    *,
    target_dt_s: float = MAX_PLAYBACK_DT_S,
    **project_kwargs: Any,
) -> ProjectedSwingTrajectory:
    """Sub-step trajectory to >=60 fps and project every sample BEFORE ``mj_forward``."""
    t_in, q_in = np.asarray(times_s, dtype=float), np.asarray(qpos_traj, dtype=float)
    if t_in.ndim != 1 or t_in.size < 2 or not np.isfinite(t_in).all():
        raise ValueError("times_s must be finite 1-D with >= 2 points")
    if np.any(np.diff(t_in) <= 0.0) or q_in.shape != (t_in.size, mj_model.nq):
        raise ValueError("times_s must increase and qpos_traj match (T, nq)")
    if target_dt_s <= 0.0 or target_dt_s > MAX_PLAYBACK_DT_S + 1e-12:
        raise ValueError(
            f"target_dt_s={target_dt_s} must be in (0, {MAX_PLAYBACK_DT_S}]"
        )

    n_steps = max(2, int(np.ceil(float(t_in[-1] - t_in[0]) / target_dt_s)) + 1)
    t_out = np.linspace(float(t_in[0]), float(t_in[-1]), n_steps, dtype=float)
    dt_out = float(t_out[1] - t_out[0])
    q_interp = np.column_stack(
        [np.interp(t_out, t_in, q_in[:, c]) for c in range(q_in.shape[1])]
    )
    q_proj, residuals = np.empty_like(q_interp), []
    for i in range(n_steps):
        pose = project_grip_pose(mj_model, mj_data, q_interp[i], **project_kwargs)
        q_proj[i] = pose.qpos
        residuals.append(pose.residual)

    p_tol = float(project_kwargs.get("pos_tol_m", DEFAULT_POS_TOL_M))
    o_tol = float(project_kwargs.get("ori_tol_rad", DEFAULT_ORI_TOL_RAD))
    return ProjectedSwingTrajectory(
        times_s=t_out,
        qpos=q_proj,
        residuals=tuple(residuals),
        dt_s=dt_out,
        fps=1.0 / dt_out,
        max_pos_error_m=max(r.pos_error_m for r in residuals),
        max_ori_error_rad=max(r.ori_error_rad for r in residuals),
        all_converged=all(
            r.pos_error_m <= p_tol and r.ori_error_rad <= o_tol for r in residuals
        ),
    )
