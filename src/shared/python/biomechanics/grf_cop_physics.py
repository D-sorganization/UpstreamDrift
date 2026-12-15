# fmt: off
# ruff: noqa: E301, E302, E305, E701, E702
"""Pure float64 Newton-Euler GRF/CoP physics, BoS margin & Golfer CoG projection (#15776).

Frame: z_up_rh, strict SI, IEEE-754 float64. Raw inputs are validated pre-coercion (DbC).
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Any
import numpy as np
from numpy.typing import ArrayLike, NDArray
from src.shared.python.biomechanics.cop_grf_replay_harness import signed_distance_to_polygon_2d

__all__ = [
    "CogCopMomentBalance", "CopBosMarginResult", "GolferCogGroundProjection", "GrfCopContractError", "SinglePlateNyquistError",
    "audit_cog_cop_moment_balance", "compute_cop_and_free_moment", "compute_golfer_cog_ground_projection", "evaluate_cop_bos_margin",
    "reduce_contacts_to_origin_wrench", "transport_wrench_origin",
]
Array = NDArray[np.float64]
GRAVITY_Z_UP_MPS2: tuple[float, float, float] = (0.0, 0.0, -9.80665)
FZ_TENSILE_TOL_N = 1e-9

class GrfCopContractError(ValueError):
    """Base error for #15776 GRF/CoP Design-by-Contract violations."""
class SinglePlateNyquistError(GrfCopContractError):
    """Raised when strict_nyquist=True and the design cutoff violates Nyquist."""

@dataclass(frozen=True)
class CopBosMarginResult:
    """Unclipped CoP coordinates with convex-hull validity and signed margin."""
    cop_xy: Array; bos_valid: NDArray[np.bool_]; bos_margin_m: Array

@dataclass(frozen=True)
class GolferCogGroundProjection:
    """Whole-body Golfer CoG trajectory and its ground-plane projection."""
    cog_xyz: Array; cog_ground_xy: Array; cog_ground_z: float; cog_bos_margin_m: Array; cog_in_bos: NDArray[np.bool_]

@dataclass(frozen=True)
class CogCopMomentBalance:
    """Newton-Euler residuals about the whole-body CoG G (all arrays per frame, world frame).

    force_residual_n = F_grf + M g - M a_G; moment_residual_nm = (r_cop - r_G) x F_grf + T_z e_z - dL_G/dt.
    """
    cog_xyz: Array; cop_xyz: Array; mass_total_kg: float; force_residual_n: Array; moment_residual_nm: Array

def _check(value: Any, name: str, *, allow_nan: bool = False) -> None:
    """Reject bools and non-finite numbers anywhere in a raw nested input."""
    if isinstance(value, (bool, np.bool_)): raise GrfCopContractError(f"{name} must not contain bool values")
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_ or value.dtype.kind not in "fiuO": raise GrfCopContractError(f"{name} must be real numeric, got dtype {value.dtype}")
        if value.dtype == object:
            for item in value.flat: _check(item, name, allow_nan=allow_nan)
        elif value.dtype.kind == "f" and (np.any(np.isinf(value)) if allow_nan else not np.all(np.isfinite(value))): raise GrfCopContractError(f"{name} must be finite")
        return
    if isinstance(value, (list, tuple)):
        for item in value: _check(item, name, allow_nan=allow_nan)
        return
    if isinstance(value, (int, float, np.integer, np.floating)):
        v = float(value)
        if math.isinf(v) or (math.isnan(v) and not allow_nan): raise GrfCopContractError(f"{name} must be finite")
        return
    raise GrfCopContractError(f"{name} must be numeric, got {type(value).__name__}")

def _as_f64(raw: Any, name: str, *, allow_nan: bool = False) -> Array:
    """Validate pre-coercion and return an owned float64 copy of ``raw``."""
    _check(raw, name, allow_nan=allow_nan)
    try: return np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc: raise GrfCopContractError(f"{name} cannot be coerced to float64: {exc}") from exc

def _as_vec3(raw: Any, name: str) -> Array:
    """Validate a finite three-vector."""
    arr = _as_f64(raw, name)
    if arr.shape != (3,): raise GrfCopContractError(f"{name} must have shape (3,), got {arr.shape}")
    return arr

def _as_scalar(raw: Any, name: str) -> float:
    """Validate a finite non-bool scalar."""
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, float, np.integer, np.floating)) or not math.isfinite(float(raw)):
        raise GrfCopContractError(f"{name} must be finite, got {raw!r}")
    return float(raw)

def _validate_hull(hull_xy: Any) -> Array:
    """Validate a hull polygon with strictly positive area."""
    hull = _as_f64(hull_xy, "bos_hull_xy")
    if hull.ndim != 2 or hull.shape[1] != 2 or hull.shape[0] < 3: raise GrfCopContractError(f"bos_hull_xy must have shape (M>=3, 2), got {hull.shape}")
    x, y = hull[:, 0], hull[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    if not math.isfinite(area) or area <= 1e-8: raise GrfCopContractError(f"bos_hull_xy area must exceed 1e-8 m^2, got {area}")
    return hull

def reduce_contacts_to_origin_wrench(positions_contact_m: Any, forces_n: Any, torques_nm: Any, origin_m: ArrayLike = (0.0, 0.0, 0.0)) -> Array:
    """Reduce contacts to F=sum f_i, M_O=sum((p_i-O) x f_i + tau_i); returns (T, 6)."""
    origin = _as_vec3(origin_m, "origin_m")
    try: pos_list, force_list, tau_list = list(positions_contact_m), list(forces_n), list(torques_nm)
    except TypeError as exc: raise GrfCopContractError("contact sequences must be iterable") from exc
    if not pos_list or not (len(pos_list) == len(force_list) == len(tau_list)): raise GrfCopContractError("positions, forces, and torques must be non-empty and equal length")
    total_f: Array | None = None; total_m: Array | None = None; time_length: int | None = None
    for idx, (p_raw, f_raw, t_raw) in enumerate(zip(pos_list, force_list, tau_list, strict=True)):
        p, f, tau = _as_f64(p_raw, f"positions_contact_m[{idx}]"), _as_f64(f_raw, f"forces_n[{idx}]"), _as_f64(t_raw, f"torques_nm[{idx}]")
        if p.shape != f.shape or p.shape != tau.shape or p.ndim != 2 or p.shape[1] != 3: raise GrfCopContractError(f"contact {idx} arrays must share shape (T, 3)")
        if time_length is None: time_length = int(p.shape[0])
        elif p.shape[0] != time_length: raise GrfCopContractError(f"contact {idx} time length {p.shape[0]} != {time_length} (all contacts must share T)")
        moment = np.cross(p - origin, f) + tau
        total_f = f.copy() if total_f is None else total_f + f
        total_m = moment if total_m is None else total_m + moment
    if total_f is None or total_m is None: raise GrfCopContractError("no contacts supplied")
    wrench = np.concatenate([total_f, total_m], axis=1)
    if not np.all(np.isfinite(wrench)): raise GrfCopContractError("reduced wrench is non-finite")
    return wrench

def transport_wrench_origin(wrench_6d: Any, from_origin_m: ArrayLike, to_origin_m: ArrayLike) -> Array:
    """Transport a 6D wrench: M_O2 = M_O1 + (O1 - O2) x F; accepts (T, 6) or (6,)."""
    w, o1, o2 = _as_f64(wrench_6d, "wrench_6d"), _as_vec3(from_origin_m, "from_origin_m"), _as_vec3(to_origin_m, "to_origin_m")
    if w.ndim not in (1, 2) or w.shape[-1] != 6: raise GrfCopContractError(f"wrench_6d must have shape (T, 6) or (6,), got {w.shape}")
    out = w.copy(); out[..., 3:] = w[..., 3:] + np.cross(o1 - o2, w[..., :3])
    if not np.all(np.isfinite(out)): raise GrfCopContractError("transported wrench is non-finite")
    return out

def compute_cop_and_free_moment(wrench_6d: Any, origin_m: ArrayLike = (0.0, 0.0, 0.0), z_ground_m: float = 0.0) -> tuple[Array, Array]:
    """Solve plane z=z_ground_m wrench CoP and T_z; returns (cop_xyz (T, 3), free_moment_tz (T,))."""
    w, origin, z_g = _as_f64(wrench_6d, "wrench_6d"), _as_vec3(origin_m, "origin_m"), _as_scalar(z_ground_m, "z_ground_m")
    if w.ndim != 2 or w.shape[1] != 6: raise GrfCopContractError(f"wrench_6d must have shape (T, 6), got {w.shape}")
    fx, fy, fz, mx, my, mz = w[:, 0], w[:, 1], w[:, 2], w[:, 3], w[:, 4], w[:, 5]
    if np.any(fz < -FZ_TENSILE_TOL_N): raise GrfCopContractError(f"tensile F_z < -{FZ_TENSILE_TOL_N} N violates unilateral ground contact (frames {np.flatnonzero(fz < -FZ_TENSILE_TOL_N).tolist()})")
    if np.any(np.abs(fz) <= FZ_TENSILE_TOL_N): raise GrfCopContractError("F_z must be non-zero to solve the CoP (gate low-F_z first)")
    ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
    cop_x = ox + (-my + (z_g - oz) * fx) / fz; cop_y = oy + (mx + (z_g - oz) * fy) / fz
    cop_xyz = np.column_stack([cop_x, cop_y, np.full_like(cop_x, z_g)])
    tz = mz - (cop_x - ox) * fy + (cop_y - oy) * fx
    if not (np.all(np.isfinite(cop_xyz)) and np.all(np.isfinite(tz))): raise GrfCopContractError("CoP / free moment solution is non-finite")
    return cop_xyz, np.asarray(tz, dtype=np.float64)

def evaluate_cop_bos_margin(cop_xy: Any, bos_hull_xy: Any) -> CopBosMarginResult:
    """Evaluate BoS validity and signed margin without clamping CoP coordinates."""
    cop, hull = _as_f64(cop_xy, "cop_xy", allow_nan=True), _validate_hull(bos_hull_xy)
    if cop.ndim != 2 or cop.shape[1] != 2: raise GrfCopContractError(f"cop_xy must have shape (T, 2), got {cop.shape}")
    polygon = [(float(px), float(py)) for px, py in hull]
    margins, valid = np.full(cop.shape[0], np.nan, dtype=np.float64), np.zeros(cop.shape[0], dtype=np.bool_)
    for i in range(cop.shape[0]):
        x, y = float(cop[i, 0]), float(cop[i, 1])
        if not (math.isfinite(x) and math.isfinite(y)): continue
        margin = float(signed_distance_to_polygon_2d((x, y), polygon))
        margins[i], valid[i] = margin, margin >= 0.0
    return CopBosMarginResult(cop.copy(), valid, margins)

def _whole_body_cog(body_masses_kg: Any, body_coms_m: Any) -> tuple[Array, float]:
    """Validate (B,) masses and (T, B, 3) CoMs; return mass-weighted CoG (T, 3) and total mass."""
    masses, coms = _as_f64(body_masses_kg, "body_masses_kg"), _as_f64(body_coms_m, "body_coms_m")
    if masses.ndim != 1 or masses.size < 1 or np.any(masses <= 0.0): raise GrfCopContractError("body_masses_kg must be (B>=1,) with strictly positive masses")
    if coms.ndim != 3 or coms.shape[1:] != (masses.size, 3) or coms.shape[0] < 1: raise GrfCopContractError(f"body_coms_m must have shape (T, {masses.size}, 3), got {coms.shape}")
    m_tot = float(np.sum(masses)); cog_xyz = np.einsum("b,tbk->tk", masses, coms) / m_tot
    if not np.all(np.isfinite(cog_xyz)): raise GrfCopContractError("computed CoG trajectory is non-finite")
    return cog_xyz, m_tot

def _as_frames3(raw: Any, name: str, n_frames: int) -> Array:
    """Validate a finite (T, 3) per-frame vector series."""
    arr = _as_f64(raw, name)
    if arr.shape != (n_frames, 3): raise GrfCopContractError(f"{name} must have shape ({n_frames}, 3), got {arr.shape}")
    return arr

def audit_cog_cop_moment_balance(*, masses_kg: Any, body_coms_m: Any, wrench_origin_w: Any, origin_m: ArrayLike, z_ground_m: float, cog_accel_mps2: Any, ang_mom_rate_nm: Any, gravity_mps2: ArrayLike = GRAVITY_Z_UP_MPS2) -> CogCopMomentBalance:
    """Audit whole-body Newton-Euler balance about the CoG using the ground-plane CoP and free moment.

    Pre: wrench_origin_w is (T, 6) ground-on-golfer about origin_m with F_z > 0 (unilateral contact);
    body_coms_m is (T, B, 3); cog_accel_mps2 / ang_mom_rate_nm are (T, 3). Post: residual arrays are finite (T, 3).
    """
    cog_xyz, m_tot = _whole_body_cog(masses_kg, body_coms_m)
    n = cog_xyz.shape[0]
    a_g, l_dot, g = _as_frames3(cog_accel_mps2, "cog_accel_mps2", n), _as_frames3(ang_mom_rate_nm, "ang_mom_rate_nm", n), _as_vec3(gravity_mps2, "gravity_mps2")
    cop_xyz, tz = compute_cop_and_free_moment(wrench_origin_w, origin_m=origin_m, z_ground_m=z_ground_m)
    if cop_xyz.shape[0] != n: raise GrfCopContractError(f"wrench_origin_w has {cop_xyz.shape[0]} frames, body_coms_m has {n}")
    force = _as_f64(wrench_origin_w, "wrench_origin_w")[:, :3]
    free_moment = np.zeros((n, 3), dtype=np.float64); free_moment[:, 2] = tz
    force_res = force + m_tot * g - m_tot * a_g
    moment_res = np.cross(cop_xyz - cog_xyz, force) + free_moment - l_dot
    if not (np.all(np.isfinite(force_res)) and np.all(np.isfinite(moment_res))): raise GrfCopContractError("balance residuals are non-finite")
    return CogCopMomentBalance(cog_xyz, cop_xyz, m_tot, force_res, moment_res)

def compute_golfer_cog_ground_projection(body_masses_kg: Any, body_coms_m: Any, *, z_ground_m: float, bos_hull_xy: Any) -> GolferCogGroundProjection:
    """Mass-weighted whole-body CoG and its orthogonal projection onto z=z_ground_m."""
    cog_xyz, _ = _whole_body_cog(body_masses_kg, body_coms_m)
    hull, z_g = _validate_hull(bos_hull_xy), _as_scalar(z_ground_m, "z_ground_m")
    ground_xy = cog_xyz[:, :2].copy()
    margin_res = evaluate_cop_bos_margin(ground_xy, hull)
    return GolferCogGroundProjection(cog_xyz, ground_xy, z_g, margin_res.bos_margin_m, margin_res.bos_valid)
# fmt: on
