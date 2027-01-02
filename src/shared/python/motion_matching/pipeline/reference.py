from __future__ import annotations

from typing import Any

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.signal import butter, filtfilt

from src.shared.python.contracts import postcondition, precondition
from src.shared.python.motion_matching.full_body_spec import canonical_sha256
from src.shared.python.motion_matching.impact_force import (
    JACOBIAN_FD_STEP,
    impulse_velocity_jump,
)
from src.shared.python.motion_matching.club_face_target import merge_axis_targets
from src.shared.python.motion_matching.pipeline.address_feet import planted_stance
from src.shared.python.motion_matching.pipeline.lane import trajectory_weld_options
from src.shared.python.motion_matching.pipeline.marker_selection import (
    base_leg_seeds,
)
from src.shared.python.motion_matching.pipeline.turn_split import (
    lane_axis_targets,
    lane_split_weights,
)
from src.shared.python.motion_matching.tour_capture_contract import (
    MARKER_VALIDITY_POLICY,
)
from src.shared.python.motion_matching.pipeline.constants import (
    BOUND_WIDENING,
    CALIBRATION_PRIOR_FRAMES,
    CALIBRATION_STRIDE,
    CONSISTENCY_PRIOR,
    LOWER_LIMB_RANGES_DEG,
    RATE_HZ,
    REFERENCE_CUTOFF_HZ,
    SCALE_GRID,
    SHOULDER_GIMBALS,
)

if TYPE_CHECKING:
    from src.engines.physics_engines.mujoco.python.full_body_ik import (
        FullBodyMarkerKinematics,
    )
    from src.shared.python.estimation.kinematic_smoother import (
        KinematicSmoothingResult,
    )
    from src.shared.python.motion_matching.pipeline.lane import Lane

IK_BACKENDS = frozenset({"lm", "mujoco-minimize"})


@precondition(lambda name: isinstance(name, str), "ik_backend must be a string")
@postcondition(lambda result: result in IK_BACKENDS, "ik_backend must be supported")
def validate_ik_backend(name: str) -> str:
    """Validate selectable MuJoCo marker IK backend names."""
    key = name.strip().lower()
    if key not in IK_BACKENDS:
        known = ", ".join(sorted(IK_BACKENDS))
        raise ValueError(f"Unknown ik_backend {name!r}; expected one of [{known}]")
    return key


def smooth_reference(
    q: np.ndarray,
    rate_hz: float,
    cutoff_hz: float,
    *,
    impact_index: int | None = None,
    pre_contact_cutoff_hz: float | None = None,
    impulse_ramp: ImpulseRamp | None = None,
) -> np.ndarray:
    """Zero-phase Butterworth low-pass of every coordinate (edge-padded).

    The ball collision is a velocity step: it removes about a quarter of the
    clubhead speed within one capture sample. Filtered across it, the step is
    spread over the whole kernel and the head starts braking some 25 ms
    before the ball (GCV-20, #11767). With ``impact_index`` (the last
    pre-contact sample) the pre-contact samples ``[0, impact_index]`` and the
    post-contact samples ``[impact_index, N)`` are filtered separately, each
    with the usual odd edge padding, so the step stays at impact. Both halves
    start on the impact sample (the collision steps velocity, not position),
    so the seam carries no unfiltered capture noise; the duplicate sample is
    dropped from the post half.

    Args:
        q: (N, nq) array of coordinate trajectories.
        rate_hz: Sampling rate in Hz (> 0).
        cutoff_hz: Filter cutoff frequency in Hz (0 < cutoff_hz < 0.5 * rate_hz).
        impact_index: Last pre-contact sample, ``1 <= impact_index < N - 2``,
            or ``None`` to filter the whole trajectory in one pass.
        pre_contact_cutoff_hz: Cutoff of the pre-contact samples only
            (needs ``impact_index``; default ``cutoff_hz``). The release
            selection of :mod:`.release_cutoff` raises it when the base
            cutoff removes the late release (GCV-20).
        impulse_ramp: The exact ball-impulse ramp (#16082 Option B). The
            ramp is subtracted, the remainder low-passed in one continuous
            pass and the ramp added back, so each coordinate keeps exactly
            its physical velocity step and no other seam. Excludes
            ``impact_index``.

    Returns:
        (N, nq) array of smoothed coordinate trajectories.

    Raises:
        ValueError: bad rate, cutoff, shape or impact index range.
        TypeError: a non-integer ``impact_index``.
    """
    if rate_hz <= 0:
        raise ValueError(f"rate_hz must be positive, got {rate_hz}")
    if cutoff_hz <= 0:
        raise ValueError(f"cutoff_hz must be positive, got {cutoff_hz}")
    nyquist = 0.5 * rate_hz
    if cutoff_hz >= nyquist:
        raise ValueError(
            f"cutoff_hz ({cutoff_hz}) must be strictly less than Nyquist ({nyquist})"
        )
    if q.ndim != 2:
        raise ValueError(f"q must be a 2D array, got shape {q.shape}")
    if impulse_ramp is not None:
        if impact_index is not None or pre_contact_cutoff_hz is not None:
            raise ValueError("pass impact_index or impulse_ramp, not both")
        ramp = impulse_ramp.of(np.arange(q.shape[0]) / rate_hz)
        if ramp.shape != q.shape:
            raise ValueError(
                f"impulse ramp has {ramp.shape[1]} coordinates, q {q.shape}"
            )
        return _lowpass(q - ramp, cutoff_hz / nyquist) + ramp
    pre_cutoff = _pre_contact_cutoff(pre_contact_cutoff_hz, cutoff_hz, impact_index)
    if not 0.0 < pre_cutoff < nyquist:
        raise ValueError(
            f"pre_contact_cutoff_hz must lie in (0, {nyquist}), got {pre_cutoff}"
        )
    if impact_index is not None:
        split = _validate_impact_index(impact_index, q.shape[0])
        return np.vstack(
            [
                _lowpass(q[: split + 1], pre_cutoff / nyquist),
                # The post half also starts on the impact sample (position is
                # continuous through the collision), so the seam step follows
                # the filtered slopes instead of two raw noisy samples (#16082).
                _lowpass(q[split:], cutoff_hz / nyquist)[1:],
            ]
        )
    if q.shape[0] < 2:
        return q.copy()
    return _lowpass(q, cutoff_hz / nyquist)


def _pre_contact_cutoff(
    pre_contact_cutoff_hz: float | None, cutoff_hz: float, impact_index: object
) -> float:
    """The pre-contact cutoff; only meaningful with an impact split."""
    if pre_contact_cutoff_hz is None:
        return float(cutoff_hz)
    if impact_index is None:
        raise ValueError("pre_contact_cutoff_hz needs an impact_index split")
    return float(pre_contact_cutoff_hz)


def _lowpass(q: np.ndarray, normalised_cutoff: float) -> np.ndarray:
    b, a = butter(4, normalised_cutoff)
    padlen = min(60, q.shape[0] - 1)
    return filtfilt(b, a, q, axis=0, padlen=padlen)


def _validate_impact_index(impact_index: object, frames: int) -> int:
    """Integer last pre-contact sample leaving two samples on each side."""
    if isinstance(impact_index, bool) or not isinstance(
        impact_index, (int, np.integer)
    ):
        raise TypeError(f"impact_index must be an integer, got {impact_index!r}")
    split = int(impact_index)
    if not 1 <= split < frames - 2:
        raise ValueError(
            f"impact_index must lie in [1, {frames - 2}) to leave samples on "
            f"both sides of impact, got {split}"
        )
    return split


@dataclass(frozen=True)
class ImpulseRamp:
    """Displacement of the ball impulse's velocity step ``dv`` (#16082).

    ``time_s`` is the contact start measured from the first sample. A
    constant mean force over ``duration_s`` (zero: an ideal impulse) moves
    the coordinates by ``dv (t - t_i)^2 / (2 d)`` during contact and by
    ``dv (t - t_i - d / 2)`` after it; nothing before it.
    """

    time_s: float
    dv: np.ndarray
    duration_s: float = 0.0
    collision: Any = field(default=None, compare=False)

    def __post_init__(self) -> None:
        dv = np.asarray(self.dv, dtype=float)
        if dv.ndim != 1 or not np.all(np.isfinite(dv)):
            raise ValueError(f"dv must be a finite 1D vector, got {self.dv!r}")
        if not (np.isfinite(self.time_s) and self.duration_s >= 0.0):
            raise ValueError("time_s must be finite and duration_s non-negative")
        object.__setattr__(self, "dv", dv)

    def of(self, t: np.ndarray) -> np.ndarray:
        """(N, nq) ramp at the times ``t`` (seconds from the first sample)."""
        s = np.asarray(t, dtype=float) - self.time_s
        d = float(self.duration_s)
        if d == 0.0:
            g = np.maximum(s, 0.0)
        else:
            g = np.where(s <= 0.0, 0.0, np.where(s < d, s * s / (2 * d), s - d / 2))
        return g[:, None] * self.dv[None, :]

    def record(self) -> dict[str, Any]:
        """JSON receipt fields: ramp time, duration, dv and the collision summary."""
        hit = self.collision
        return {
            "time_s": float(self.time_s),
            "duration_s": float(self.duration_s),
            "dv": [float(x) for x in self.dv],
            "impulse_on_club_n_s": None
            if hit is None
            else [float(x) for x in hit.impulse_on_club_n_s],
            "ball_speed_mps": None if hit is None else float(hit.ball_speed_mps),
            "effective_mass_kg": None if hit is None else float(hit.effective_mass_kg),
        }


#: Relative change of ``dv`` at which the fixed point is converged: ten
#: times the round-off floor ``eps / h`` of the central-difference face
#: Jacobian (``JACOBIAN_FD_STEP``), below which ``dv`` cannot resolve.
RAMP_FIXED_POINT_RTOL = 10.0 * float(np.finfo(float).eps) / JACOBIAN_FD_STEP
RAMP_FIXED_POINT_MAX_ITERATIONS = 50


def impulse_ramp(
    q: np.ndarray,
    rate_hz: float,
    cutoff_hz: float,
    *,
    impact_time_s: float,
    plan: Any,
    sim: Any,
    t0_s: float = 0.0,
) -> ImpulseRamp:
    """The ball-impulse ramp consistent with the smoothed swing it splits.

    The plan is latched at contact start ``impact_time_s`` (absolute, the
    clock of ``t0_s``) on the smoothed pre-contact state: position and
    velocity of the ramp-free low-pass ``LP(q - r)``, which is smooth
    through impact. ``r`` depends on ``dv``, so ``dv`` is the fixed point of
    :func:`impulse_velocity_jump` iterated to ``RAMP_FIXED_POINT_RTOL``.

    Raises:
        ValueError: contact outside the samples, a rejected latch, or no
            convergence within ``RAMP_FIXED_POINT_MAX_ITERATIONS``.
    """
    t = np.arange(q.shape[0]) / rate_hz
    rel = float(impact_time_s) - float(t0_s)
    if not t[1] <= rel < t[-2]:
        raise ValueError(f"impact at {rel} s is not inside the samples")
    contact = replace(
        plan, t_start_s=float(impact_time_s), force_world=None, collision=None
    )
    ramp = ImpulseRamp(time_s=rel, dv=np.zeros(q.shape[1]), duration_s=plan.duration_s)
    for _ in range(RAMP_FIXED_POINT_MAX_ITERATIONS):
        free = smooth_reference(q, rate_hz, cutoff_hz, impulse_ramp=ramp) - ramp.of(t)
        q_i = np.array([np.interp(rel, t, c) for c in free.T])
        v_i = np.array([np.interp(rel, t, c) for c in np.gradient(free, t, axis=0).T])
        dv, hit = impulse_velocity_jump(
            contact, q_i, v_i, sim.frame_poses, sim.applied_force_acceleration
        )
        step = float(np.linalg.norm(dv - ramp.dv))
        ramp = ImpulseRamp(rel, dv, plan.duration_s, collision=hit)
        if step <= RAMP_FIXED_POINT_RTOL * max(float(np.linalg.norm(dv)), 1.0):
            return ramp
    raise ValueError("impulse ramp fixed point did not converge")


NO_PLAN_REASON = (
    "no ball impact plan: impulse ramp unavailable, smoothed without a split"
)
RAMP_OFF_REASON = "impulse ramp not opted in: split at the capture impact"


def smooth_lane(
    q: np.ndarray, lane: Any, cutoff_hz: float, *, sim: Any = None
) -> np.ndarray:
    """:func:`smooth_reference` at the lane's rate.

    Without ``sim`` (kinematic stages): split at the capture impact
    (``lane.impact_index``; unsplit when the lane has none), with the lane's
    release-preserving pre-contact cutoff (``lane.pre_contact_cutoff_hz``,
    GCV-20).

    With ``sim`` (tracking references, #16082 Option B): the exact impulse
    ramp of ``lane.ball_impact`` at ``lane.impact_time_s``, one continuous
    pass at the lane's selected cutoff (its release-preserving cutoff when
    one was selected, else ``cutoff_hz``). Without a plan, or when the latch
    is rejected, the swing is smoothed continuously with no split. Either
    way ``lane.impulse_ramp_report`` records what was done and why. Opt-in
    (``lane.impulse_ramp_enabled``); otherwise the capture split, #16131.
    """
    split = getattr(lane, "impact_index", None)
    pre = getattr(lane, "pre_contact_cutoff_hz", None) if split is not None else None
    if sim is not None and not getattr(lane, "impulse_ramp_enabled", False):
        lane.impulse_ramp_report = {"applied": False, "reason": RAMP_OFF_REASON}
        sim = None
    if sim is None:
        return smooth_reference(
            q, lane.rate_hz, cutoff_hz, impact_index=split, pre_contact_cutoff_hz=pre
        )
    plan, t_i = getattr(lane, "ball_impact", None), getattr(lane, "impact_time_s", None)
    if plan is None or t_i is None:
        lane.impulse_ramp_report = {"applied": False, "reason": NO_PLAN_REASON}
        return smooth_reference(q, lane.rate_hz, cutoff_hz)
    cut = cutoff_hz if pre is None else pre
    times = getattr(lane, "times", None)
    t0 = 0.0 if times is None else float(times[0])
    try:
        ramp = impulse_ramp(
            q, lane.rate_hz, cut, impact_time_s=t_i, plan=plan, sim=sim, t0_s=t0
        )
    except ValueError as exc:
        lane.impulse_ramp_report = {
            "applied": False,
            "reason": f"impulse unavailable: {exc}; smoothed without a split",
        }
        return smooth_reference(q, lane.rate_hz, cut)
    lane.impulse_ramp_report = {
        "applied": True,
        "cutoff_hz": float(cut),
        **ramp.record(),
    }
    return smooth_reference(q, lane.rate_hz, cut, impulse_ramp=ramp)


def smooth_lane_into_receipt(
    q: np.ndarray,
    lane: Any,
    cutoff_hz: float,
    sim: Any,
    ik_report: dict[str, Any],
) -> np.ndarray:
    """:func:`smooth_lane` for the tracking reference, then refresh the
    receipt's ``impact_split`` block: the IK stage builds it before the ramp
    is decided, so without the refresh the ramp record never reaches the
    receipt. Postcondition: ``ik_report["impact_split"]`` is the lane's
    report after this smoothing."""
    out = smooth_lane(q, lane, cutoff_hz, sim=sim)
    ik_report["impact_split"] = lane.impact_split_report()
    return out


def smooth_reference_bayesian(
    q: np.ndarray,
    rate_hz: float,
    *,
    jerk_psd: float | np.ndarray,
    measurement_var: float | np.ndarray,
    initial_mean: np.ndarray | None = None,
    initial_covariance: np.ndarray | None = None,
) -> KinematicSmoothingResult:
    """Bayesian kinematic state estimation via white-jerk RTS smoother.

    Args:
        q: (N, nq) array of coordinate trajectories.
        rate_hz: Sampling rate in Hz (> 0).
        jerk_psd: Continuous jerk power spectral density (q_c > 0).
        measurement_var: Measurement noise variance (r > 0).
        initial_mean: Optional initial state mean of shape (nq, 3) or (3,).
        initial_covariance: Optional initial state covariance of shape (nq, 3, 3) or (3, 3).

    Returns:
        KinematicSmoothingResult with smoothed kinematics and uncertainties.
    """
    from src.shared.python.estimation.kinematic_smoother import (
        smooth_kinematic,
    )

    return smooth_kinematic(
        q,
        rate_hz,
        jerk_psd=jerk_psd,
        measurement_var=measurement_var,
        initial_mean=initial_mean,
        initial_covariance=initial_covariance,
    )


def marker_errors(
    kin: FullBodyMarkerKinematics, q: np.ndarray, points: np.ndarray
) -> np.ndarray:
    """Compute Euclidean marker tracking errors per frame and marker.

    Args:
        kin: Marker kinematics model.
        q: (N, nq) coordinate array.
        points: (N, M, 3) target marker positions.

    Returns:
        (N, M) Euclidean errors in metres.
    """
    if q.ndim != 2:
        raise ValueError(f"q must be a 2D array, got shape {q.shape}")
    if points.ndim != 3 or points.shape[2] != 3:
        raise ValueError(
            f"points must be a 3D array of shape (N, M, 3), got {points.shape}"
        )
    if q.shape[0] != points.shape[0]:
        raise ValueError(
            f"Frame count mismatch: q has {q.shape[0]}, points has {points.shape[0]}"
        )

    return np.array(
        [
            np.sqrt(np.einsum("ij,ij->i", diff, diff))
            for row, target in zip(q, points, strict=True)
            for diff in (kin.marker_positions(row) - target,)
        ]
    )


@precondition(lambda label, is_valid=True: isinstance(label, str), "label must be str")
@postcondition(lambda r: r >= 0.0, "weight must be non-negative")
def marker_weight(label: str, is_valid: bool = True) -> float:
    """Return marker tracking weight according to the canonical validity policy."""
    return MARKER_VALIDITY_POLICY.weight_for(label, is_valid=is_valid)


def full_capture_ik(
    lane: Lane,
    kin: FullBodyMarkerKinematics,
    q_start: np.ndarray,
) -> tuple[np.ndarray, list[Any]]:
    """Solve full-capture inverse kinematics and unwrap shoulder gimbals.

    Args:
        lane: Coordination lane providing capture data, bounds, and stance.
        kin: Marker kinematics model.
        q_start: Initial coordinate vector (nq,).

    Returns:
        (q_ik, fits): unwrapped coordinate trajectory (N, nq) and fit results list.
    """
    if q_start.ndim != 1 or len(q_start) != kin.nq:
        raise ValueError(f"q_start must have shape ({kin.nq},), got {q_start.shape}")

    q_ik, fits = lane.trajectory(kin, q_start)
    # Continuous coordinates: unwrap and keep each shoulder gimbal on Euler branch
    # nearest previous frame before smoothing, if gimbals are present in the model.
    active_gimbals = [
        triple
        for triple in SHOULDER_GIMBALS
        if all(name in kin.coordinate_order for name in triple)
    ]
    if active_gimbals:
        from src.shared.python.motion_matching.full_body_ik import (
            continuous_branches,
        )

        q_ik = continuous_branches(q_ik, kin.coordinate_order, active_gimbals)
    return q_ik, fits


def consistency_resolve(
    lane: Lane,
    kin: FullBodyMarkerKinematics,
    q_smooth: np.ndarray,
    *,
    prior_weight: float = CONSISTENCY_PRIOR,
    iterations: int = 30,
) -> tuple[np.ndarray, list[Any]]:
    """Re-solve trajectory to keep smoothed reference on the ground with grip closed.

    Args:
        lane: Coordination lane providing capture data, bounds, stance, and ground.
        kin: Marker kinematics model.
        q_smooth: Smoothed coordinate trajectory (N, nq).
        prior_weight: Weight pulling the re-solve toward smoothed reference.
        iterations: Solver iterations per frame.

    Returns:
        (q_ref, ref_fits): re-solved trajectory and fit summaries.
    """
    if q_smooth.ndim != 2 or q_smooth.shape[0] != lane.frames:
        raise ValueError(
            f"q_smooth must have shape ({lane.frames}, {kin.nq}), got {q_smooth.shape}"
        )
    if prior_weight < 0:
        raise ValueError(f"prior_weight must be non-negative, got {prior_weight}")
    if iterations <= 0:
        raise ValueError(f"iterations must be positive, got {iterations}")

    q_ref, ref_fits = kin.solve_trajectory(
        lane.points,
        lane.valid,
        q_smooth[0],
        ground=lane.ground,
        prior_weight=prior_weight,
        iterations=iterations,
        **planted_stance(lane),
        **getattr(lane, "stance_anchor", {}),  # soft anchor (#15296); default {}
        prior_trajectory=q_smooth,
        **trajectory_weld_options(lane),
        bounds=lane.bounds,
        axis_targets_per_frame=merge_axis_targets(
            lane.gaze_axis_targets_cache, lane_axis_targets(lane)
        ),
        marker_weights=lane_split_weights(lane),
    )
    return q_ref, ref_fits


def render_playback(
    spec_bytes: bytes,
    names: Sequence[str],
    q: np.ndarray,
    lookat: np.ndarray,
    path: Path,
    show_com: bool = True,
    rate_hz: float = RATE_HZ,
) -> None:
    """Render animated GIF of motion from spec and joint trajectory."""
    from src.engines.physics_engines.mujoco.python.visual_layer import (
        PlaybackTiming,
    )
    from src.engines.physics_engines.mujoco.python.visual_layer import (
        render_playback as _render,
    )

    _render(
        spec_bytes=spec_bytes,
        names=names,
        q=q,
        lookat=lookat,
        path=path,
        show_com=show_com,
        timing=PlaybackTiming(rate_hz=rate_hz),
    )


@dataclass(frozen=True)
class IKReportInputs:
    """Inputs required to construct the full IK pipeline report."""

    lane: Lane
    kin: FullBodyMarkerKinematics
    adapter: Any
    q_ik: np.ndarray
    fits: list[Any]
    q_smooth: np.ndarray
    q_ref: np.ndarray
    ref_fits: list[Any]
    labels: tuple[str, ...]
    attachments: Mapping[str, tuple[str, Sequence[float]]]
    calibration: Any
    calibration2: Any
    femur_scale: float
    tibia_scale: float
    scale_table: list[dict[str, Any]]
    scaled_spec: dict[str, Any]
    offsets: Mapping[str, tuple[str, Sequence[float]]] | None = None
    errors: np.ndarray | None = None
    ref_errors: np.ndarray | None = None
    constrained_ik: dict[str, Any] | None = None


def _build_reference_stage_report(
    inputs: IKReportInputs,
    kin: FullBodyMarkerKinematics,
    lane: Lane,
    ref_errors: np.ndarray,
    ref_heights: np.ndarray,
) -> dict[str, Any]:
    from src.shared.python.motion_matching.pipeline.dynamics import segment_rms

    return {
        "cutoff_hz": REFERENCE_CUTOFF_HZ,
        "consistency_prior": CONSISTENCY_PRIOR,
        "marker_rms_m": float(np.sqrt(np.mean(ref_errors[lane.valid] ** 2))),
        "segment_rms_m": segment_rms(inputs.labels, ref_errors, lane.valid),
        "closure_error_max_m": float(max(f.closure_error_m for f in inputs.ref_fits)),
        "lowest_sphere_height_min_m": float(ref_heights.min()),
        "lowest_sphere_height_max_m": float(ref_heights.max()),
        "max_deviation_from_smoothed_rad": float(
            np.abs(inputs.q_ref[:, 6:] - inputs.q_smooth[:, 6:]).max()
        ),
        "max_joint_speed_rad_s": float(
            np.abs(np.gradient(inputs.q_ref[:, 6:], lane.times, axis=0)).max()
        ),
        "stance_sphere_drift_max_m": float(
            max(
                [
                    float(
                        np.linalg.norm(
                            kin.sphere_ground_points(inputs.q_ref[k], lane.ground)[name]
                            - kin.sphere_ground_points(inputs.q_ref[0], lane.ground)[
                                name
                            ]
                        )
                    )
                    for k in range(lane.frames)
                    for name in lane.stance[k]
                    if all(name in lane.stance[j] for j in range(k + 1))
                ]
            )
        ),
    }


def _build_calibration_stage_report(
    inputs: IKReportInputs,
    lane: Lane,
) -> dict[str, Any]:
    custom_offsets = inputs.offsets
    cal2 = inputs.calibration2
    cal2_offsets = getattr(cal2, "offsets", None)
    if custom_offsets is not None:
        source_offsets = custom_offsets
    elif cal2_offsets is not None:
        source_offsets = cal2_offsets
    else:
        source_offsets = inputs.attachments

    return {
        "stride": CALIBRATION_STRIDE,
        "frames": len(lane.calibration_frames),
        "prior_frames": CALIBRATION_PRIOR_FRAMES,
        "prior_offsets_m": {k: list(v[1]) for k, v in base_leg_seeds(lane).items()},
        "rms_per_iteration_m": list(inputs.calibration.rms_per_iteration_m),
        "rms_per_iteration_after_scaling_m": list(cal2.rms_per_iteration_m),
        "per_marker_rms_m": cal2.per_marker_rms_m,
        "offsets_m": {
            k: {"body": b, "offset_m": list(o)} for k, (b, o) in source_offsets.items()
        },
    }


def build_ik_report(inputs: IKReportInputs) -> dict[str, Any]:
    """Build the structured IK and reference trajectory report dictionary.

    Preconditions:
    - ``inputs.q_ik`` and ``inputs.q_ref`` must be 2D arrays with frame count matching ``inputs.lane``.

    Postconditions:
    - Returns dictionary matching the full-body IK receipt specification.
    """
    from src.shared.python.motion_matching.pipeline.dynamics import (
        rom_flags,
        segment_rms,
    )

    lane = inputs.lane
    kin = inputs.kin
    adapter = inputs.adapter
    errors = (
        inputs.errors
        if inputs.errors is not None
        else marker_errors(kin, inputs.q_ik, lane.points)
    )
    ref_errors = (
        inputs.ref_errors
        if inputs.ref_errors is not None
        else marker_errors(kin, inputs.q_ref, lane.points)
    )
    heights = np.array(
        [min(kin.sphere_heights(q, lane.ground).values()) for q in inputs.q_ik]
    )
    ref_heights = np.array(
        [min(kin.sphere_heights(q, lane.ground).values()) for q in inputs.q_ref]
    )

    report = {
        "frames": lane.frames,
        "marker_rms_m": float(np.sqrt(np.mean(errors[lane.valid] ** 2))),
        # The trajectory starts at the address solve; a large frame-0 jump
        # means the trajectory IK left the address basin (#12030).
        "frame0_marker_rms_m": float(np.sqrt(np.mean(errors[0][lane.valid[0]] ** 2))),
        "segment_rms_m": segment_rms(inputs.labels, errors, lane.valid),
        "closure_error_max_m": float(max(f.closure_error_m for f in inputs.fits)),
        "lowest_sphere_height_min_m": float(heights.min()),
        "lowest_sphere_height_max_m": float(heights.max()),
        "attachments_m": {
            label: {"body": body, "offset_m": [float(v) for v in offset]}
            for label, (body, offset) in inputs.attachments.items()
        },
        "reference": _build_reference_stage_report(
            inputs, kin, lane, ref_errors, ref_heights
        ),
        "calibration": _build_calibration_stage_report(inputs, lane),
        "segment_scaling": {
            "grid": SCALE_GRID,
            "table": inputs.scale_table,
            "femur_scale": inputs.femur_scale,
            "tibia_scale": inputs.tibia_scale,
            "spec_sha256": canonical_sha256(inputs.scaled_spec),
        },
        "joint_ranges_deg": LOWER_LIMB_RANGES_DEG,
        "range_of_motion_flags": rom_flags(inputs.q_ref, kin.coordinate_order),
        "bound_widening": BOUND_WIDENING,
        "leg_angle_ranges_deg": {
            name: [
                float(
                    np.degrees(inputs.q_ref[:, kin.coordinate_order.index(name)].min())
                ),
                float(
                    np.degrees(inputs.q_ref[:, kin.coordinate_order.index(name)].max())
                ),
            ]
            for name in kin.coordinate_order[adapter.upper_body_coordinates :]
        },
    }
    if inputs.constrained_ik is not None:
        report["constrained_ik"] = inputs.constrained_ik
    return report
