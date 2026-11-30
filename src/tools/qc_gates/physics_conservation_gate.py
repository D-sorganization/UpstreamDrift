"""Physics conservation and sign-check QC gates for Stage B3 (#16066).

Provides fail-closed verification of:
1. Force-plate early-downswing leadward CoP shift and rising lead-foot GRF share.
2. Clubface-ball minimum surface gap against contact tolerance (reported in mm).
3. Post-impact airborne ballistics and impulse-momentum conservation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

GOLF_BALL_RADIUS_M: Final[float] = 0.021335
GOLF_BALL_MASS_KG: Final[float] = 0.04593
DEFAULT_MIN_TOTAL_FZ_N: Final[float] = 50.0


@dataclass(frozen=True)
class PhysicsGateResult:
    """Structured outcome for a physics conservation or sign-check gate."""

    passed: bool
    check_name: str
    reason: str
    metrics: dict[str, float] = field(default_factory=dict)


def _to_1d_float(values: ArrayLike, name: str) -> NDArray[np.float64]:
    """Convert ``values`` to a finite 1D float64 array."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _to_points_3d(values: ArrayLike, name: str) -> NDArray[np.float64]:
    """Convert ``values`` to a finite (N, 3) float64 array."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1 and arr.shape == (3,):
        arr = arr.reshape(1, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3), got {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _to_vec3(values: ArrayLike, name: str) -> NDArray[np.float64]:
    """Convert ``values`` to a finite (3,) float64 vector."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _fail(
    check_name: str, reason: str, metrics: dict[str, float] | None = None
) -> PhysicsGateResult:
    return PhysicsGateResult(
        passed=False,
        check_name=check_name,
        reason=reason,
        metrics=metrics or {},
    )


def check_lead_cop_and_grf_shift(
    times_s: ArrayLike,
    cop_leadward_m: ArrayLike,
    lead_fz_n: ArrayLike,
    trail_fz_n: ArrayLike,
    *,
    window_start_s: float | None = None,
    window_end_s: float | None = None,
    min_cop_shift_m: float = 0.01,
    min_lead_share_rise: float = 0.05,
) -> PhysicsGateResult:
    """Verify loaded leadward CoP shift and rising lead-foot Fz share."""
    name = "lead_cop_and_grf_shift"
    try:
        t = _to_1d_float(times_s, "times_s")
        cop = _to_1d_float(cop_leadward_m, "cop_leadward_m")
        lead_fz = _to_1d_float(lead_fz_n, "lead_fz_n")
        trail_fz = _to_1d_float(trail_fz_n, "trail_fz_n")
    except (TypeError, ValueError) as exc:
        return _fail(name, f"Invalid force-plate inputs: {exc}")

    if not (t.size == cop.size == lead_fz.size == trail_fz.size):
        return _fail(
            name,
            f"Mismatched series lengths: times={t.size}, cop={cop.size}, "
            f"lead_fz={lead_fz.size}, trail_fz={trail_fz.size}",
        )

    mask = np.ones(t.size, dtype=bool)
    if window_start_s is not None:
        mask &= t >= float(window_start_s)
    if window_end_s is not None:
        mask &= t <= float(window_end_s)
    if int(np.count_nonzero(mask)) < 2:
        return _fail(
            name,
            f"Early-downswing window has {int(np.count_nonzero(mask))} samples (< 2)",
        )

    cop_w, lead_w, trail_w = cop[mask], lead_fz[mask], trail_fz[mask]
    total_w = lead_w + trail_w
    min_total_fz = float(np.min(total_w))
    if np.any(lead_w < -1e-6) or np.any(trail_w < -1e-6):
        return _fail(
            name,
            f"Negative vertical GRF detected: min_lead={float(np.min(lead_w)):.2f} N, "
            f"min_trail={float(np.min(trail_w)):.2f} N",
            {"min_total_fz_n": min_total_fz},
        )
    if min_total_fz < DEFAULT_MIN_TOTAL_FZ_N:
        return _fail(
            name,
            f"Force plate unloaded in window: min_total_fz={min_total_fz:.2f} N "
            f"< {DEFAULT_MIN_TOTAL_FZ_N:.2f} N",
            {"min_total_fz_n": min_total_fz},
        )

    cop_shift_m = float(cop_w[-1] - cop_w[0])
    lead_share = lead_w / total_w
    lead_share_start = float(lead_share[0])
    lead_share_end = float(lead_share[-1])
    lead_share_delta = lead_share_end - lead_share_start
    metrics = {
        "cop_shift_m": cop_shift_m,
        "lead_share_start": lead_share_start,
        "lead_share_end": lead_share_end,
        "lead_share_delta": lead_share_delta,
        "min_total_fz_n": min_total_fz,
    }

    failures: list[str] = []
    if cop_shift_m < min_cop_shift_m:
        failures.append(f"cop_shift_m={cop_shift_m:.4f} m < {min_cop_shift_m:.4f} m")
    if lead_share_delta < min_lead_share_rise:
        failures.append(
            f"lead_share_delta={lead_share_delta:.4f} < {min_lead_share_rise:.4f}"
        )
    if failures:
        return _fail(name, "Force-plate check failed: " + "; ".join(failures), metrics)
    return PhysicsGateResult(
        passed=True,
        check_name=name,
        reason="Loaded leadward CoP shift and rising lead-foot Fz share verified",
        metrics=metrics,
    )


def check_clubface_ball_contact(
    clubface_pos_m: ArrayLike,
    ball_pos_m: ArrayLike,
    *,
    ball_radius_m: float = GOLF_BALL_RADIUS_M,
    face_half_thickness_m: float = 0.0,
    max_surface_gap_m: float = 0.005,
) -> PhysicsGateResult:
    """Verify minimum clubface-to-ball surface gap is within tolerance."""
    name = "clubface_ball_contact"
    if not math.isfinite(ball_radius_m) or ball_radius_m <= 0.0:
        return _fail(name, f"ball_radius_m must be positive, got {ball_radius_m}")
    if not math.isfinite(face_half_thickness_m) or face_half_thickness_m < 0.0:
        return _fail(
            name,
            f"face_half_thickness_m must be non-negative, got {face_half_thickness_m}",
        )
    if not math.isfinite(max_surface_gap_m) or max_surface_gap_m < 0.0:
        return _fail(
            name, f"max_surface_gap_m must be non-negative, got {max_surface_gap_m}"
        )

    try:
        face_pts = _to_points_3d(clubface_pos_m, "clubface_pos_m")
        ball_pts = _to_points_3d(ball_pos_m, "ball_pos_m")
    except (TypeError, ValueError) as exc:
        return _fail(name, f"Invalid contact geometry inputs: {exc}")

    if ball_pts.shape[0] == 1 and face_pts.shape[0] > 1:
        ball_pts = np.broadcast_to(ball_pts, face_pts.shape)
    elif face_pts.shape[0] != ball_pts.shape[0]:
        return _fail(
            name,
            f"Mismatched trajectory lengths: clubface={face_pts.shape[0]}, "
            f"ball={ball_pts.shape[0]}",
        )

    center_dist_m = np.linalg.norm(face_pts - ball_pts, axis=1)
    surface_gaps_m = center_dist_m - (ball_radius_m + face_half_thickness_m)
    min_index = int(np.argmin(surface_gaps_m))
    min_gap_m = float(surface_gaps_m[min_index])
    min_gap_mm = min_gap_m * 1000.0
    max_gap_mm = max_surface_gap_m * 1000.0
    metrics = {
        "min_surface_gap_mm": min_gap_mm,
        "tolerance_mm": max_gap_mm,
        "min_gap_index": float(min_index),
    }
    if min_gap_m > max_surface_gap_m:
        return _fail(
            name,
            f"Clubface-ball contact missed: min surface gap = {min_gap_mm:.3f} mm "
            f"> tolerance {max_gap_mm:.3f} mm",
            metrics,
        )
    return PhysicsGateResult(
        passed=True,
        check_name=name,
        reason=f"Clubface-ball contact verified: min surface gap = {min_gap_mm:.3f} mm",
        metrics=metrics,
    )


def check_post_impact_ballistics(
    ball_pos_m: ArrayLike,
    ball_vel_before_mps: ArrayLike,
    ball_vel_after_mps: ArrayLike,
    impulse_ns: ArrayLike,
    *,
    ball_mass_kg: float = GOLF_BALL_MASS_KG,
    min_displacement_m: float = 1.0,
    min_apex_rise_m: float = 0.1,
    impulse_tol_ns: float = 0.05,
) -> PhysicsGateResult:
    """Verify airborne post-impact ball motion and impulse-momentum conservation."""
    name = "post_impact_ballistics"
    if not math.isfinite(ball_mass_kg) or ball_mass_kg <= 0.0:
        return _fail(name, f"ball_mass_kg must be positive, got {ball_mass_kg}")
    if not math.isfinite(impulse_tol_ns) or impulse_tol_ns < 0.0:
        return _fail(name, f"impulse_tol_ns must be non-negative, got {impulse_tol_ns}")

    try:
        pos = _to_points_3d(ball_pos_m, "ball_pos_m")
        v_before = _to_vec3(ball_vel_before_mps, "ball_vel_before_mps")
        v_after = _to_vec3(ball_vel_after_mps, "ball_vel_after_mps")
        impulse = _to_vec3(impulse_ns, "impulse_ns")
    except (TypeError, ValueError) as exc:
        return _fail(name, f"Invalid ballistics inputs: {exc}")

    if pos.shape[0] < 2:
        return _fail(
            name, f"ball_pos_m must have at least 2 samples, got {pos.shape[0]}"
        )

    displacement_m = float(np.linalg.norm(pos[-1] - pos[0]))
    apex_rise_m = float(np.max(pos[:, 2]) - pos[0, 2])
    momentum_delta_ns = ball_mass_kg * (v_after - v_before)
    impulse_residual_ns = float(np.linalg.norm(momentum_delta_ns - impulse))
    metrics = {
        "displacement_m": displacement_m,
        "apex_rise_m": apex_rise_m,
        "impulse_residual_ns": impulse_residual_ns,
        "impulse_tol_ns": impulse_tol_ns,
    }

    failures: list[str] = []
    if displacement_m < min_displacement_m:
        failures.append(
            f"displacement_m={displacement_m:.4f} m < {min_displacement_m:.4f} m"
        )
    if apex_rise_m < min_apex_rise_m:
        failures.append(f"apex_rise_m={apex_rise_m:.4f} m < {min_apex_rise_m:.4f} m")
    if impulse_residual_ns > impulse_tol_ns:
        failures.append(
            f"impulse_residual_ns={impulse_residual_ns:.4f} N*s > {impulse_tol_ns:.4f} N*s"
        )
    if failures:
        return _fail(
            name, "Post-impact ballistics check failed: " + "; ".join(failures), metrics
        )
    return PhysicsGateResult(
        passed=True,
        check_name=name,
        reason="Post-impact airborne motion and impulse-momentum agreement verified",
        metrics=metrics,
    )
