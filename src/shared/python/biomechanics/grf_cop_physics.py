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
    "CopBosMarginResult", "GolferCogGroundProjection", "GrfCopContractError", "SinglePlateNyquistError",
    "compute_cop_and_free_moment", "compute_golfer_cog_ground_projection", "evaluate_cop_bos_margin",
    "reduce_contacts_to_origin_wrench", "transport_wrench_origin",
]
Array = NDArray[np.float64]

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
    if np.any(fz == 0.0): raise GrfCopContractError("F_z must be non-zero to solve the CoP (gate low-F_z first)")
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

def compute_golfer_cog_ground_projection(body_masses_kg: Any, body_coms_m: Any, *, z_ground_m: float, bos_hull_xy: Any) -> GolferCogGroundProjection:
    """Mass-weighted whole-body CoG and its orthogonal projection onto z=z_ground_m."""
    masses, coms, hull = _as_f64(body_masses_kg, "body_masses_kg"), _as_f64(body_coms_m, "body_coms_m"), _validate_hull(bos_hull_xy)
    z_g = _as_scalar(z_ground_m, "z_ground_m")
    if masses.ndim != 1 or masses.size < 1 or np.any(masses <= 0.0): raise GrfCopContractError("body_masses_kg must be (B>=1,) with strictly positive masses")
    if coms.ndim != 3 or coms.shape[1:] != (masses.size, 3) or coms.shape[0] < 1: raise GrfCopContractError(f"body_coms_m must have shape (T, {masses.size}, 3), got {coms.shape}")
    cog_xyz = np.einsum("b,tbk->tk", masses, coms) / float(np.sum(masses))
    if not np.all(np.isfinite(cog_xyz)): raise GrfCopContractError("computed CoG trajectory is non-finite")
    ground_xy = cog_xyz[:, :2].copy()
    margin_res = evaluate_cop_bos_margin(ground_xy, hull)
    return GolferCogGroundProjection(cog_xyz, ground_xy, z_g, margin_res.bos_margin_m, margin_res.bos_valid)
# fmt: on
