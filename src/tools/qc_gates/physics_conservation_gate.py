"""Physics conservation and sign-check QC gates for Stage B3 (#16066).

Provides fail-closed verification of:
1. Force-plate early-downswing leadward CoP shift and rising lead-foot GRF share,
   judged from distributed statistics over a caller-declared window.
2. Clubface-ball surface gap bounded on both sides: no wider than the contact
   tolerance and no deeper than a caller-declared interpenetration bound.
3. Post-impact airborne ballistics and impulse-momentum internal consistency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Final, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.shared.python.core.physics_constants import GOLF_BALL_MASS_KG as _BALL_MASS_KG
from src.shared.python.core.physics_constants import (
    GOLF_BALL_RADIUS_M as _BALL_RADIUS_M,
)

# Re-exported from the governed authority so this gate cannot drift from the
# values the swing models use; the literals previously here were duplicates.
GOLF_BALL_RADIUS_M: Final[float] = float(_BALL_RADIUS_M)
GOLF_BALL_MASS_KG: Final[float] = float(_BALL_MASS_KG)
DEFAULT_MIN_TOTAL_FZ_N: Final[float] = 50.0
#: Samples an early-downswing window must hold before a trend may be judged.
MIN_WINDOW_SAMPLES: Final[int] = 5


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


def _median_half_delta(values: NDArray[np.float64]) -> float:
    """Second-half median minus first-half median of ``values``.

    Each half has at least three samples, so one outlier cannot move a half
    median. A window of five, the shortest this gate accepts, would otherwise
    split two and three; ``numpy.median`` of two samples is their mean, and
    that mean lets one outlier manufacture the trend. Those windows share the
    middle sample so both halves still have three.
    """
    half = int(values.size // 2)
    if half < 3:
        early = values[:3]
        late = values[-3:]
    else:
        early = values[:half]
        late = values[half:]
    return float(np.median(late) - np.median(early))


def _endpoint_delta(values: NDArray[np.float64]) -> float:
    """Last minus first of ``values``; published as a diagnostic, never a verdict."""
    return float(values[-1] - values[0])


def _sustained_peak_delta(values: NDArray[np.float64]) -> float:
    """Largest value that ``values`` holds across two consecutive samples.

    ``max(values)`` hands a single anomalous sample full credit for the peak, so
    one noisy altitude record buys the whole airborne claim; requiring the height
    to be shared by consecutive samples is the flight-continuity form of the same
    rule that made the force-plate trends median-based. It never reports more
    ascent than the untrimmed peak does, so it can only make a verdict stricter.
    """
    return float(np.max(np.minimum(values[:-1], values[1:])))


def _held_launch_index(values: NDArray[np.float64], min_step_m: float) -> int:
    """Index of the launch sample a consecutive neighbour actually holds.

    Works on either 3D positions ``(N, 3)`` (for displacement) or 1D altitudes
    ``(N,)`` (for vertical apex rise), so horizontal rolling motion cannot
    disguise a corrupted first altitude sample. Sample 0 is the origin when it
    lies within ``min_step_m`` of sample 1, or when no following pair repeats a
    value at that scale. A first sample that no neighbour holds is not a
    baseline: if sample 1 is within ``min_step_m`` of sample 2, sample 1 is the
    origin instead.

    Preconditions: ``values`` has shape ``(N,)`` or ``(N, 3)`` with ``N >= 2``,
    and ``min_step_m`` is finite and strictly positive. Postcondition: the index
    is 0 or 1, and the chosen sample is not an unpartnered first dropout when
    a held sample follows it.
    """
    valid_shape = (values.ndim == 1 and values.shape[0] >= 2) or (
        values.ndim == 2 and values.shape[1] == 3 and values.shape[0] >= 2
    )
    if not valid_shape:
        raise ValueError(
            f"launch series must have shape (N,) or (N, 3), N >= 2, got {values.shape}"
        )
    if not math.isfinite(min_step_m) or min_step_m <= 0.0:
        raise ValueError(f"min_step_m must be positive and finite, got {min_step_m}")
    first_step = float(np.linalg.norm(values[1] - values[0]))
    if first_step < min_step_m or values.shape[0] < 3:
        return 0
    second_step = float(np.linalg.norm(values[2] - values[1]))
    if second_step < min_step_m:
        return 1
    return 0


def _threshold_failure(
    *, strictly_positive: Sequence[str] = (), **thresholds: float
) -> str | None:
    """Return the first unusable verdict threshold, or ``None`` when all are sound.

    Every bound here configures a comparison against a measured magnitude. A
    non-finite bound silently deletes that criterion: ``measured < float("nan")``
    is always False, so the gate reports the trend, contact or airborne motion it
    was asked to verify even when the data shows none. NaN is exactly what a
    missing cell in a config or an export reaches this module as. A negative
    bound inverts the documented claim instead of enforcing it, so both are
    reported as configuration errors rather than honoured as verdicts.

    Bounds named in ``strictly_positive`` are rejected at zero as well. A bound on
    a metric that cannot go negative is unfailable there for the same reason as a
    NaN one -- ``0.0 >= 0.0`` always holds -- so it certifies the claim instead of
    testing it. Signed metrics such as the CoP trend are deliberately excluded: a
    zero bound there still enforces "must not move the wrong way", which is the
    sign check this gate exists to make.

    A bound that carries no number at all is reported the same way. A blank cell in
    a YAML config decodes to ``None`` rather than NaN, and passing it to
    ``math.isfinite`` raises, so the gate would abort instead of returning the
    refusal its callers are written to inspect.
    """
    for name, value in thresholds.items():
        try:
            bound = float(value)
        except (TypeError, ValueError):
            return f"{name} must be a finite non-negative number, got {value}"
        if not math.isfinite(bound) or bound < 0.0:
            return f"{name} must be a finite non-negative number, got {bound}"
        if name in strictly_positive and bound <= 0.0:
            return (
                f"{name} must be greater than zero, got {bound}: the metric it bounds "
                "is non-negative by construction, so a zero bound can never be "
                "violated and the check would certify motion it never examined"
            )
    return None


def _downswing_mask(
    times: NDArray[np.float64],
    window_start_s: float | None,
    window_end_s: float | None,
) -> tuple[NDArray[np.bool_], str | None]:
    """Mask ``times`` to a caller-declared early-downswing window.

    The window is mandatory. A whole-swing default would let the documented
    early-downswing claim be satisfied by samples the claim never covers, so a
    missing or unusable bound is reported rather than silently widened.
    """
    empty = np.zeros(times.size, dtype=bool)
    if window_start_s is None or window_end_s is None:
        missing = [
            label
            for label, value in (
                ("window_start_s", window_start_s),
                ("window_end_s", window_end_s),
            )
            if value is None
        ]
        return empty, (
            "Early-downswing window is mandatory: missing " + ", ".join(missing)
        )
    start = float(window_start_s)
    end = float(window_end_s)
    if not (math.isfinite(start) and math.isfinite(end)):
        return empty, (
            f"Downswing window bounds must be finite, got start={start}, end={end}"
        )
    if end <= start:
        return empty, (
            f"Inverted downswing window: window_end_s={end:.4f} s must exceed "
            f"window_start_s={start:.4f} s"
        )
    return (times >= start) & (times <= end), None


def _plate_load_failure(
    lead_w: NDArray[np.float64], trail_w: NDArray[np.float64], min_total_fz: float
) -> str | None:
    """Return why the window's force-plate loading is unusable, or ``None``."""
    if np.any(lead_w < -1e-6) or np.any(trail_w < -1e-6):
        return (
            f"Negative vertical GRF detected: min_lead={float(np.min(lead_w)):.2f} N, "
            f"min_trail={float(np.min(trail_w)):.2f} N"
        )
    if min_total_fz < DEFAULT_MIN_TOTAL_FZ_N:
        return (
            f"Force plate unloaded in window: min_total_fz={min_total_fz:.2f} N "
            f"< {DEFAULT_MIN_TOTAL_FZ_N:.2f} N"
        )
    return None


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
    """Verify loaded leadward CoP shift and rising lead-foot Fz share.

    ``window_start_s`` and ``window_end_s`` are both required and must be finite
    with ``window_end_s > window_start_s``; the check reports the early-downswing
    claim only over that interval. ``times_s`` must be strictly increasing, at
    least ``MIN_WINDOW_SAMPLES`` samples must fall inside the window, and both
    trend bounds must be finite and non-negative. The verdict uses median-half
    deltas so a single outlier cannot certify a trend; the endpoint deltas remain
    in ``metrics`` as diagnostics.
    """
    name = "lead_cop_and_grf_shift"
    bound_failure = _threshold_failure(
        min_cop_shift_m=min_cop_shift_m,
        min_lead_share_rise=min_lead_share_rise,
    )
    if bound_failure:
        return _fail(name, bound_failure)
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
    if np.any(np.diff(t) <= 0.0):
        return _fail(
            name,
            "times_s must be strictly increasing; duplicate or descending "
            "timestamps make a windowed trend meaningless",
        )

    mask, window_err = _downswing_mask(t, window_start_s, window_end_s)
    if window_err:
        return _fail(name, window_err)
    sample_count = int(np.count_nonzero(mask))
    if sample_count < MIN_WINDOW_SAMPLES:
        return _fail(
            name,
            f"Early-downswing window has {sample_count} samples "
            f"(< {MIN_WINDOW_SAMPLES})",
        )

    cop_w, lead_w, trail_w = cop[mask], lead_fz[mask], trail_fz[mask]
    total_w = lead_w + trail_w
    min_total_fz = float(np.min(total_w))
    load_failure = _plate_load_failure(lead_w, trail_w, min_total_fz)
    if load_failure:
        return _fail(name, load_failure, {"min_total_fz_n": min_total_fz})

    lead_share = lead_w / total_w
    metrics = {
        "cop_shift_m": _median_half_delta(cop_w),
        "cop_shift_endpoint_m": _endpoint_delta(cop_w),
        "lead_share_start": float(lead_share[0]),
        "lead_share_end": float(lead_share[-1]),
        "lead_share_delta": _median_half_delta(lead_share),
        "lead_share_delta_endpoint": _endpoint_delta(lead_share),
        "min_total_fz_n": min_total_fz,
        "window_sample_count": float(sample_count),
    }

    failures: list[str] = []
    if metrics["cop_shift_m"] < min_cop_shift_m:
        failures.append(
            f"cop_shift_m={metrics['cop_shift_m']:.4f} m < {min_cop_shift_m:.4f} m"
        )
    if metrics["lead_share_delta"] < min_lead_share_rise:
        failures.append(
            f"lead_share_delta={metrics['lead_share_delta']:.4f} "
            f"< {min_lead_share_rise:.4f}"
        )
    if failures:
        return _fail(name, "Force-plate check failed: " + "; ".join(failures), metrics)
    return PhysicsGateResult(
        passed=True,
        check_name=name,
        reason=(
            "Loaded leadward CoP shift and rising lead-foot Fz share verified over "
            f"{sample_count} in-window samples"
        ),
        metrics=metrics,
    )


def check_clubface_ball_contact(
    clubface_pos_m: ArrayLike,
    ball_pos_m: ArrayLike,
    *,
    ball_radius_m: float = GOLF_BALL_RADIUS_M,
    face_half_thickness_m: float = 0.0,
    max_surface_gap_m: float = 0.005,
    max_interpenetration_m: float | None = None,
) -> PhysicsGateResult:
    """Verify clubface-to-ball surface gap stays inside a two-sided band.

    Contact is verified only when the closest surface gap lies in
    ``[-max_interpenetration_m, max_surface_gap_m]``. ``max_interpenetration_m``
    is required: how much face-ball overlap is physical depends on whether the
    producing solver models compliant contact, so the caller must state it. An
    unbounded lower side would report a face centre sitting inside the ball as
    verified contact, so omitting the bound fails closed instead of defaulting.
    """
    name = "clubface_ball_contact"
    if not math.isfinite(ball_radius_m) or ball_radius_m <= 0.0:
        return _fail(name, f"ball_radius_m must be positive, got {ball_radius_m}")
    if max_interpenetration_m is None:
        return _fail(
            name,
            "max_interpenetration_m is mandatory: without a lower gap bound this "
            "check cannot separate contact from unphysical face-ball overlap",
        )
    bound_failure = _threshold_failure(
        face_half_thickness_m=face_half_thickness_m,
        max_surface_gap_m=max_surface_gap_m,
        max_interpenetration_m=max_interpenetration_m,
    )
    if bound_failure:
        return _fail(name, bound_failure)

    try:
        face_pts = _to_points_3d(clubface_pos_m, "clubface_pos_m")
        ball_pts = _to_points_3d(ball_pos_m, "ball_pos_m")
    except (TypeError, ValueError) as exc:
        return _fail(name, f"Invalid contact geometry inputs: {exc}")

    if ball_pts.shape[0] == 1 and face_pts.shape[0] > 1:
        ball_pts = np.broadcast_to(ball_pts, face_pts.shape)
    elif face_pts.shape[0] == 1 and ball_pts.shape[0] > 1:
        face_pts = np.broadcast_to(face_pts, ball_pts.shape)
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
    bound_mm = max_interpenetration_m * 1000.0
    metrics = {
        "min_surface_gap_mm": min_gap_mm,
        "tolerance_mm": max_gap_mm,
        "interpenetration_bound_mm": bound_mm,
        "min_gap_index": float(min_index),
    }
    failures: list[str] = []
    if min_gap_m > max_surface_gap_m:
        failures.append(
            f"min_surface_gap_mm={min_gap_mm:.3f} mm > tolerance {max_gap_mm:.3f} mm"
        )
    if min_gap_m < -max_interpenetration_m:
        failures.append(
            f"min_surface_gap_mm={min_gap_mm:.3f} mm < {-bound_mm:.3f} mm "
            "interpenetration bound"
        )
    if failures:
        return _fail(
            name, "Clubface-ball contact check failed: " + "; ".join(failures), metrics
        )
    return PhysicsGateResult(
        passed=True,
        check_name=name,
        reason=f"Clubface-ball contact verified: min surface gap = {min_gap_mm:.3f} mm",
        metrics=metrics,
    )


def _impulse_budget_failure(
    momentum_change_ns: float, impulse_tol_ns: float
) -> str | None:
    """Return why this tolerance cannot test the record, or ``None`` when it can.

    The residual for an export whose impulse channel is missing or zero-filled is
    exactly ``momentum_change_ns``. A tolerance reaching that magnitude therefore
    agrees with such a record by construction, which is unfailable for the same
    reason a NaN bound is. The budget comes from the caller's own record rather
    than a threshold invented here, so no physical constant is needed to reject
    it; a zero momentum change is left to the residual comparison, which stays
    meaningful there.
    """
    if not 0.0 < momentum_change_ns <= impulse_tol_ns:
        return None
    return (
        f"impulse_tol_ns={impulse_tol_ns:.4f} N*s must be smaller than the "
        f"momentum change {momentum_change_ns:.4f} N*s it is meant to test: an "
        "export whose impulse channel is missing or zero-filled differs from "
        "that change by exactly that amount, so a tolerance this wide agrees "
        "with it without examining it"
    )


def _parse_ballistics_arrays(
    ball_pos_m: ArrayLike,
    ball_vel_before_mps: ArrayLike,
    ball_vel_after_mps: ArrayLike,
    impulse_ns: ArrayLike,
) -> tuple[
    tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]
    | None,
    str | None,
]:
    """Parse ballistics arrays, or return the gate's exact refusal text.

    Preconditions: positions are ``(N, 3)`` and the three vectors are length-3,
    as ``_to_points_3d`` and ``_to_vec3`` already require. Postcondition: exactly
    one of the array tuple or the refusal is set. A record shorter than two
    samples keeps the sample-count wording; every other parse error keeps the
    ``Invalid ballistics inputs`` wording.
    """
    try:
        pos = _to_points_3d(ball_pos_m, "ball_pos_m")
        velocities = (
            _to_vec3(ball_vel_before_mps, "ball_vel_before_mps"),
            _to_vec3(ball_vel_after_mps, "ball_vel_after_mps"),
            _to_vec3(impulse_ns, "impulse_ns"),
        )
    except (TypeError, ValueError) as exc:
        return None, f"Invalid ballistics inputs: {exc}"
    if pos.shape[0] < 2:
        return None, f"ball_pos_m must have at least 2 samples, got {pos.shape[0]}"
    return (pos, *velocities), None


def _ballistics_measurements(
    pos: NDArray[np.float64],
    v_before: NDArray[np.float64],
    v_after: NDArray[np.float64],
    impulse: NDArray[np.float64],
    *,
    ball_mass_kg: float,
    min_displacement_m: float,
    min_apex_rise_m: float,
    impulse_tol_ns: float,
) -> dict[str, float]:
    """Measure motion and the impulse residual from the held launch sample.

    Preconditions: ``pos`` is ``(N, 3)`` with ``N >= 2``; the vectors are
    length-3; ``ball_mass_kg``, ``min_displacement_m``, and ``min_apex_rise_m``
    are finite and positive; ``impulse_tol_ns`` is the tolerance the caller
    already accepted. Postcondition: displacement uses the 3D held launch
    sample, sustained apex rise uses the 1D vertical held launch sample, and
    raw apex rise stays measured from sample 0.
    """
    origin = pos[_held_launch_index(pos, min_displacement_m)]
    z_origin = float(pos[_held_launch_index(pos[:, 2], min_apex_rise_m), 2])
    momentum_delta_ns = ball_mass_kg * (v_after - v_before)
    return {
        "displacement_m": float(np.linalg.norm(pos[-1] - origin)),
        "apex_rise_m": float(np.max(pos[:, 2]) - pos[0, 2]),
        "apex_rise_sustained_m": _sustained_peak_delta(pos[:, 2]) - z_origin,
        "momentum_change_ns": float(np.linalg.norm(momentum_delta_ns)),
        "impulse_residual_ns": float(np.linalg.norm(momentum_delta_ns - impulse)),
        "impulse_tol_ns": impulse_tol_ns,
    }


def _ballistics_motion_failures(
    metrics: Mapping[str, float],
    *,
    min_displacement_m: float,
    min_apex_rise_m: float,
    impulse_tol_ns: float,
) -> list[str]:
    """Return the motion and residual verdict lines, with no configuration text.

    Preconditions: ``metrics`` holds the six keys ``_ballistics_measurements``
    publishes, and the three bounds are the ones the caller already accepted.
    Postcondition: each line is the historical comparison text for one violated
    motion or residual bound, in displacement, apex, residual order.
    """
    failures: list[str] = []
    displacement_m = metrics["displacement_m"]
    if displacement_m < min_displacement_m:
        failures.append(
            f"displacement_m={displacement_m:.4f} m < {min_displacement_m:.4f} m"
        )
    sustained_apex_rise_m = metrics["apex_rise_sustained_m"]
    if sustained_apex_rise_m < min_apex_rise_m:
        failures.append(
            f"apex_rise_m={sustained_apex_rise_m:.4f} m "
            f"(peak {metrics['apex_rise_m']:.4f} m) < {min_apex_rise_m:.4f} m"
        )
    impulse_residual_ns = metrics["impulse_residual_ns"]
    if impulse_residual_ns > impulse_tol_ns:
        failures.append(
            f"impulse_residual_ns={impulse_residual_ns:.4f} N*s > {impulse_tol_ns:.4f} N*s"
        )
    return failures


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
    """Verify airborne post-impact ball motion and impulse/momentum agreement.

    The residual compares the *reported* velocity change with the *reported*
    impulse, so it is an internal-consistency check on the exported record rather
    than independent evidence of conservation; that would need an impulse measured
    separately from the velocities. All three bounds must be finite and
    non-negative, and the two motion bounds must be strictly positive: displacement
    is a norm and apex rise is measured against a sample included in the maximum, so
    neither can go negative and a zero bound on either could never be violated.

    ``impulse_tol_ns`` must also stay below the momentum change the check exists to
    explain, for the reason given in ``_impulse_budget_failure``.

    Displacement and sustained apex rise each use a launch sample held by its
    neighbour on that channel (3D position at ``min_displacement_m``, vertical
    altitude at ``min_apex_rise_m``), so one corrupted first sample cannot certify
    flight for either a parked or a rolling ball. ``apex_rise_m`` stays in
    ``metrics`` as the untrimmed peak against sample 0.
    """
    name = "post_impact_ballistics"
    if not math.isfinite(ball_mass_kg) or ball_mass_kg <= 0.0:
        return _fail(name, f"ball_mass_kg must be positive, got {ball_mass_kg}")
    bound_failure = _threshold_failure(
        min_displacement_m=min_displacement_m,
        min_apex_rise_m=min_apex_rise_m,
        impulse_tol_ns=impulse_tol_ns,
        strictly_positive=("min_displacement_m", "min_apex_rise_m"),
    )
    if bound_failure:
        return _fail(name, bound_failure)

    parsed, refusal = _parse_ballistics_arrays(
        ball_pos_m, ball_vel_before_mps, ball_vel_after_mps, impulse_ns
    )
    if refusal is not None:
        return _fail(name, refusal)
    if parsed is None:
        raise AssertionError("ballistics parse returned neither arrays nor a refusal")
    pos, v_before, v_after, impulse = parsed
    metrics = _ballistics_measurements(
        pos,
        v_before,
        v_after,
        impulse,
        ball_mass_kg=ball_mass_kg,
        min_displacement_m=min_displacement_m,
        min_apex_rise_m=min_apex_rise_m,
        impulse_tol_ns=impulse_tol_ns,
    )
    budget_failure = _impulse_budget_failure(
        metrics["momentum_change_ns"], impulse_tol_ns
    )
    if budget_failure:
        return _fail(name, budget_failure, metrics)

    failures = _ballistics_motion_failures(
        metrics,
        min_displacement_m=min_displacement_m,
        min_apex_rise_m=min_apex_rise_m,
        impulse_tol_ns=impulse_tol_ns,
    )
    if failures:
        return _fail(
            name, "Post-impact ballistics check failed: " + "; ".join(failures), metrics
        )
    return PhysicsGateResult(
        passed=True,
        check_name=name,
        reason=(
            "Post-impact airborne motion verified; reported impulse agrees with "
            "the reported momentum change"
        ),
        metrics=metrics,
    )
