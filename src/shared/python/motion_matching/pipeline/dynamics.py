"""Forward dynamics tracking, shooting fit, and ZMP filtering for full-body pipeline."""

from __future__ import annotations

import math

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
from typing import TYPE_CHECKING, Any

import numpy as np

from src.shared.python.contracts import postcondition, precondition

if TYPE_CHECKING:
    from src.engines.physics_engines.mujoco.python.full_body_ik import (
        FullBodyMarkerKinematics,
    )
    from src.shared.python.motion_matching import full_body_forward_dynamics as fs
from src.shared.python.motion_matching import address_knee
from src.shared.python.motion_matching.contact_law import GroundPlane
from src.shared.python.motion_matching.dynamics_filter import (
    bound_com_shift,
    cart_table_shift,
    project_inside,
    support_min_width,
)
from src.shared.python.motion_matching.foot_progression import address_window
from src.shared.python.motion_matching.ground_support import convex_hull_contains
from src.shared.python.motion_matching.pipeline.constants import (
    BALANCE,
    CONSISTENCY_PRIOR,
    CHAIN_DT_S,
    DT_S,
    OMEGA_RAD_S,
    SHOOTING_LOCKED,
    SHOOTING_RELAXATION,
    TRACKING_CUTOFF_HZ,
    ZMP_COM_WEIGHT,
    ZMP_FILTER_ITERATIONS,
    ZMP_MARGIN_M,
)
from src.shared.python.motion_matching.pipeline.reference import (
    marker_errors,
    smooth_lane,
    smooth_reference,
)
from src.shared.python.motion_matching.pipeline.fd_phase import (
    capture_face_path,
    clubhead_speed_report,
    fd_phase_report,
    model_face_path,
)
from src.shared.python.motion_matching.pipeline.address_feet import planted_stance
from src.shared.python.motion_matching.pipeline.lane import trajectory_weld_options
from src.shared.python.motion_matching.pipeline.replay_sensitivity import (
    post_impact_window_rms,
)
from src.shared.python.motion_matching.pipeline.turn_split import (
    lane_axis_targets,
    lane_split_weights,
)
from src.shared.python.motion_matching.range_of_motion import (
    HUMAN_RANGES_DEG,
    violations,
)
from src.shared.python.motion_matching.tour_capture_contract import MARKER_SEGMENTS

if TYPE_CHECKING:
    from src.shared.python.motion_matching.pipeline.lane import Lane

# Cone margins of the opt-in wrench-QP backend (#11670): a friction coefficient
# below the plant's 0.8, a 10 mm CoP margin and a stiff root and slack.
WRENCH_QP_SETTINGS = {
    "friction": 0.6,
    "cop_margin_m": 0.01,
    "root_weight": 1000.0,
    "slack_weight": 1e6,
}
TRACKING_BACKENDS = frozenset({"kkt", "mj-inverse", "wrench-qp"})


@precondition(lambda name: isinstance(name, str), "tracking_backend must be a string")
@postcondition(
    lambda result: result in TRACKING_BACKENDS, "tracking_backend must be supported"
)
def validate_tracking_backend(name: str) -> str:
    """Validate selectable computed-torque tracking backend names."""
    key = name.strip().lower()
    if key not in TRACKING_BACKENDS:
        known = ", ".join(sorted(TRACKING_BACKENDS))
        raise ValueError(
            f"Unknown tracking backend {name!r}; expected one of [{known}]"
        )
    return key


def lane_reference_zmp(
    sim: fs.FullBodySimulator, lane: Any, q: np.ndarray
) -> dict[str, Any]:
    """:func:`fs.reference_zmp` of ``q`` on the lane's times and ground, its
    rates split at the capture impact (``lane.impact_time_s``; unsplit when
    the lane has none) like the replay controller's (GCV-20, #12117)."""
    from src.shared.python.motion_matching import full_body_forward_dynamics as fs

    return fs.reference_zmp(
        sim,
        lane.times,
        q,
        lane.ground,
        split_time_s=getattr(lane, "impact_time_s", None),
    )


@dataclass(frozen=True)
class TrackerGains:
    """Computed-torque tracking controller gains (#15685 K2).

    Defaults mirror the pipeline constants so callers omitting ``gains`` keep
    the existing controller unchanged. ``upper_body_omega_rad_s``,
    ``lower_limb_omega_rad_s``, and ``root_regulation`` are kkt-only.
    """

    omega_rad_s: float = OMEGA_RAD_S
    zeta: float = 1.0
    balance: tuple[float, float] | None = BALANCE
    root_regulation: tuple[float, float] | None = None
    upper_body_omega_rad_s: float | None = None
    lower_limb_omega_rad_s: float | None = None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> TrackerGains:
        """Build gains from a mapping; omitted keys keep pipeline defaults."""
        if not raw:
            return cls()

        def _pair(key: str) -> tuple[float, float] | None:
            value = raw.get(key)
            if value is None:
                return None
            pair = tuple(float(v) for v in value)
            if len(pair) != 2:
                raise ValueError(f"{key} must be a 2-element gain pair")
            return (pair[0], pair[1])

        upper = raw.get("upper_body_omega_rad_s")
        lower = raw.get("lower_limb_omega_rad_s")
        return cls(
            omega_rad_s=float(raw.get("omega_rad_s", OMEGA_RAD_S)),
            zeta=float(raw.get("zeta", 1.0)),
            balance=_pair("balance") if "balance" in raw else BALANCE,
            root_regulation=_pair("root_regulation"),
            upper_body_omega_rad_s=None if upper is None else float(upper),
            lower_limb_omega_rad_s=None if lower is None else float(lower),
        )


def _replay_gains(lane: Lane, backend: str) -> TrackerGains:
    """Use the same seated-iron feedback bandwidth in replay and its receipt."""
    if backend == "kkt" and getattr(lane, "seated_iron", False) is True:
        return TrackerGains(omega_rad_s=20.0)
    return TrackerGains()


def build_tracking_controller(
    sim: fs.FullBodySimulator,
    times: np.ndarray,
    q_track: np.ndarray,
    *,
    tracking_backend: str = "kkt",
    split_time_s: float | None = None,
    reference_hook: Any = None,
    gains: TrackerGains | None = None,
):
    """Build a computed-torque controller for the selected tracking backend.

    ``split_time_s`` (ball impact, GCV-20) splits the kkt controller's
    reference rates at impact, and ``reference_hook`` (closed-loop gaze neck,
    OSV-3d) replaces its position target from the simulated state; the other
    backends support neither. ``gains`` defaults to the pipeline constants;
    ``upper_body_omega_rad_s``/``lower_limb_omega_rad_s`` give the kkt backend
    per-coordinate frequencies (stiff upper body, compliant legs, #15685 K2)
    and ``root_regulation`` is kkt-only.
    """
    from src.shared.python.motion_matching import full_body_forward_dynamics as fs

    resolved = gains if gains is not None else TrackerGains()
    tracking_backend = validate_tracking_backend(tracking_backend)
    if split_time_s is not None and tracking_backend != "kkt":
        raise ValueError(f"split_time_s needs the kkt backend, not {tracking_backend}")
    if reference_hook is not None and tracking_backend != "kkt":
        raise ValueError(
            f"reference_hook needs the kkt backend, not {tracking_backend}"
        )
    if resolved.root_regulation is not None and tracking_backend != "kkt":
        raise ValueError("root_regulation needs the kkt backend")
    omega: float | np.ndarray = resolved.omega_rad_s
    if tracking_backend == "mj-inverse":
        from src.engines.physics_engines.mujoco.python.inverse_dynamics import (
            tracking_controller_mj_inverse,
        )

        return tracking_controller_mj_inverse(
            sim,
            times,
            q_track,
            omega_rad_s=resolved.omega_rad_s,
            zeta=resolved.zeta,
            balance=resolved.balance,
        )
    if tracking_backend == "wrench-qp":
        from src.shared.python.motion_matching.contact_wrench_qp import (
            WrenchQPConfig,
            contact_wrench_controller,
        )

        wrench_config = WrenchQPConfig(**WRENCH_QP_SETTINGS)

        return contact_wrench_controller(
            sim,
            times,
            q_track,
            omega_rad_s=resolved.omega_rad_s,
            zeta=resolved.zeta,
            balance=resolved.balance,
            config=wrench_config,
        )
    if (
        resolved.upper_body_omega_rad_s is not None
        or resolved.lower_limb_omega_rad_s is not None
    ):
        omega = fs.joint_natural_frequencies(
            sim,
            upper_body=(
                resolved.omega_rad_s
                if resolved.upper_body_omega_rad_s is None
                else resolved.upper_body_omega_rad_s
            ),
            lower_limb=(
                resolved.omega_rad_s
                if resolved.lower_limb_omega_rad_s is None
                else resolved.lower_limb_omega_rad_s
            ),
        )
    return fs.tracking_controller(
        sim,
        times,
        q_track,
        omega_rad_s=omega,
        zeta=resolved.zeta,
        balance=resolved.balance,
        root_regulation=resolved.root_regulation,
        split_time_s=split_time_s,
        reference_hook=reference_hook,
    )


def segment_rms(
    labels: tuple[str, ...] | Sequence[str],
    errors: np.ndarray,
    valid: np.ndarray,
) -> dict[str, float]:
    """Compute RMS marker errors partitioned by anatomical body segment.

    Args:
        labels: Tuple or sequence of marker labels corresponding to columns.
        errors: (N, M) array of marker errors.
        valid: (N, M) boolean array of marker validity masks.

    Returns:
        Dictionary mapping segment name to RMS error in metres.
    """
    labels_tuple = tuple(labels)
    if errors.ndim != 2:
        raise ValueError(f"errors must be a 2D array, got {errors.ndim}D")
    if valid.shape != errors.shape:
        raise ValueError(
            f"Shape mismatch: errors {errors.shape} vs valid {valid.shape}"
        )
    if len(labels_tuple) != errors.shape[1]:
        raise ValueError(
            f"Column count mismatch: {len(labels_tuple)} labels vs {errors.shape[1]} columns"
        )

    out: dict[str, float] = {}
    for segment, members in MARKER_SEGMENTS.items():
        cols = [labels_tuple.index(m) for m in members if m in labels_tuple]
        if not cols:
            continue
        e, v = errors[:, cols], valid[:, cols]
        out[segment] = float(np.sqrt(np.mean(e[v] ** 2))) if v.any() else float("nan")
    return out


def replay(
    sim: fs.FullBodySimulator,
    lane: Lane,
    q_track: np.ndarray,
    *,
    tracking_backend: str = "kkt",
    reference_hook: Any = None,
) -> tuple[fs.SimulationRecord, np.ndarray]:
    """Track ``q_track`` with computed torque from preloaded feet.

    When the lane located the capture impact, the ball's collision force is
    applied to the clubhead (``lane.ball_impact``) and the kkt controller's
    reference rates are split there (GCV-20, #11767).

    Args:
        sim: Full-body forward simulator.
        lane: Coordination lane providing times.
        q_track: (N, nq) reference trajectory to track.
        tracking_backend: ``kkt`` (default plant affine solve) or ``mj-inverse``.
        reference_hook: optional kkt position-target hook from the simulated
            state (closed-loop gaze neck, OSV-3d #11729).

    Returns:
        (record, sim_q): simulation record and state resampled on the capture times.
    """
    from src.shared.python.motion_matching import full_body_forward_dynamics as fs

    tracking_backend = validate_tracking_backend(tracking_backend)
    q0 = fs.preload_feet(sim, q_track[0])
    v0 = sim.consistent_velocity(q0, np.gradient(q_track, lane.times, axis=0)[0])
    impact = getattr(lane, "ball_impact", None)
    if impact is not None:
        # The ball must rest on the lane's calibrated ground or a legal tee;
        # at_address fails closed otherwise (#16120).
        impact = impact.at_address(
            q0, sim.frame_poses, ground_height_m=lane.ground.height_m
        )
    split = getattr(lane, "impact_time_s", None) if tracking_backend == "kkt" else None
    controller = build_tracking_controller(
        sim,
        lane.times,
        q_track,
        tracking_backend=tracking_backend,
        gains=_replay_gains(lane, tracking_backend),
        split_time_s=split,
        reference_hook=reference_hook,
    )
    rate_hz = lane.rate_hz
    dt_s = replay_dt_s(sim.adapter)
    record = sim.run(
        q0,
        v0,
        controller,
        duration_s=float(lane.times[-1]),
        dt_s=dt_s,
        record_every=int(round(1.0 / (rate_hz * dt_s))),
        impact=impact,
    )
    sim_q = np.array(
        [
            [np.interp(t, record.time_s, record.q[:, k]) for k in range(sim.nv)]
            for t in lane.times
        ]
    )
    return record, sim_q


def replay_dt_s(adapter: Any) -> float:
    """Forward-dynamics replay step for ``adapter`` (seconds).

    ``DT_S`` for a rigid club; ``CHAIN_DT_S`` when the adapter declares
    chain-shaft ``passive_coordinates`` (#12686), whose stiff link modes are
    unstable at ``DT_S``. Postcondition: a positive step.
    """
    passive = tuple(getattr(adapter, "passive_coordinates", ()) or ())
    return CHAIN_DT_S if passive else DT_S


def zmp_summary(zmp: dict[str, Any], times: np.ndarray) -> dict[str, float]:
    """Calculate summary metrics for a ``reference_zmp`` result.

    Args:
        zmp: Dictionary containing 'outside_m' and 'unloaded' arrays.
        times: Array of capture timestamps in seconds.

    Returns:
        Dictionary of outside fractions, max, mean, and unloaded fraction.
    """
    window = (times >= 1.0) & (times < 1.5)
    outside = zmp["outside_m"]
    unloaded = zmp["unloaded"]
    return {
        "outside_fraction": float((outside > 0).mean()),
        "outside_fraction_1s_to_1_5s": float((outside[window] > 0).mean()),
        "outside_max_m": float(outside.max()),
        "outside_mean_m": float(outside.mean()),
        "unloaded_fraction": float(unloaded.mean()),
    }


@dataclass(frozen=True)
class ShootingFitConfig:
    """Iteration controls for contact-aware shooting fit."""

    iterations: int
    gain: float = SHOOTING_RELAXATION
    tracking_backend: str = "kkt"
    root_yaw_weight: float = 0.0


def weight_fraction_report(lane: Lane, record: fs.SimulationRecord) -> dict[str, Any]:
    """Whole-run and per-phase ground-reaction weight fraction of a replay."""
    return {
        "min": float(record.weight_fraction.min()),
        "max": float(record.weight_fraction.max()),
        "mean": float(record.weight_fraction.mean()),
        "by_phase": compute_phase_weight_fractions(
            lane.times, record.time_s, record.weight_fraction
        ),
    }


def score_reference(
    lane: Lane,
    kin: FullBodyMarkerKinematics,
    sim: fs.FullBodySimulator,
    q: np.ndarray,
    tracking_backend: str = "kkt",
    *,
    record: fs.SimulationRecord | None = None,
    sim_q: np.ndarray | None = None,
) -> dict[str, Any]:
    """Score a reference trajectory against markers in the shared simulator.

    Replays ``q`` through ``sim`` (unless precomputed ``record`` and ``sim_q``
    are provided) and calculates marker RMS over ``lane.valid``, segment RMS,
    and the ground-contact weight fraction (whole-run minimum and the
    per-phase block of the dynamics report).
    """
    tracking_backend = validate_tracking_backend(tracking_backend)
    if record is None or sim_q is None:
        record, sim_q = replay(sim, lane, q, tracking_backend=tracking_backend)
    errors = marker_errors(kin, sim_q, lane.points)
    rms = float(np.sqrt(np.mean(errors[lane.valid] ** 2)))
    return {
        "replay_marker_rms_m": rms,
        "replay_segment_rms_m": segment_rms(lane.labels, errors, lane.valid),
        "weight_fraction_min": float(record.weight_fraction.min()),
        "weight_fraction": weight_fraction_report(lane, record),
    }


def _root_error_m(sim_q: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
    """Per-frame pelvis translation distance between replay and reference."""
    diff = sim_q[:, :3] - q_ref[:, :3]
    # ⚡ Bolt: np.sqrt(np.einsum) avoids temporary allocations and is ~2.4x
    # faster than np.linalg.norm(..., axis=1) (#10591).
    return np.sqrt(np.einsum("ij,ij->i", diff, diff))


def _root_error_at(
    root_err: np.ndarray, rate_hz: float, time_s: float = 1.4
) -> float | None:
    """``root_err`` at ``time_s`` on a ``rate_hz`` grid, ``None`` past the end."""
    idx = int(round(time_s * rate_hz))
    return float(root_err[idx]) if idx < len(root_err) else None


def _reference_drift(
    lane: Lane,
    kin: FullBodyMarkerKinematics,
    q_track: np.ndarray,
    q_ref: np.ndarray,
) -> dict[str, float]:
    """Marker fit of the current reference and its joint change from ``q_ref``."""
    errors = marker_errors(kin, q_track, lane.points)[lane.valid]
    return {
        "reference_marker_rms_m": float(np.sqrt(np.mean(errors**2))),
        "reference_change_max_rad": float(np.abs(q_track[:, 6:] - q_ref[:, 6:]).max()),
    }


def _log_shooting_iteration(log: logging.Logger, row: Mapping[str, Any]) -> None:
    """Log one ILC iteration's history row."""
    at_1_4s = row["root_error_1_4s_m"]
    log.info(
        "shooting %d: replay markers %.1f mm, root max %.0f mm (1.4 s %s), "
        "wf min %.2f, zmp outside 1.0-1.5 s %.2f",
        row["iteration"],
        row["replay_marker_rms_m"] * 1e3,
        row["root_error_max_m"] * 1e3,
        f"{at_1_4s * 1e3:.0f}" if at_1_4s is not None else "n/a",
        row["weight_fraction_min"],
        row["outside_fraction_1s_to_1_5s"],
    )


def _next_pelvis_command(
    command: np.ndarray, root_diff: np.ndarray, config: ShootingFitConfig
) -> np.ndarray:
    """Shift the pinned pelvis command against the measured drift.

    The ``HipInputZ`` (yaw) column of the drift is scaled by
    ``config.root_yaw_weight`` when that weight is positive. ``root_diff`` is
    not mutated.

    Raises:
        ValueError: when ``command`` and ``root_diff`` differ in shape.
    """
    if command.shape != root_diff.shape:
        raise ValueError(
            f"command {command.shape} and root_diff {root_diff.shape} must match"
        )
    drift = root_diff.copy()
    if config.root_yaw_weight > 0.0 and "HipInputZ" in SHOOTING_LOCKED:
        drift[:, SHOOTING_LOCKED.index("HipInputZ")] *= config.root_yaw_weight
    return command - config.gain * drift


def _refit_with_pinned_pelvis(
    lane: Lane,
    kin: FullBodyMarkerKinematics,
    sim: fs.FullBodySimulator,
    q_track: np.ndarray,
    command: np.ndarray,
) -> np.ndarray:
    """Re-solve the joints against the markers with the pelvis command pinned."""
    locked = [
        {name: float(command[j, i]) for i, name in enumerate(SHOOTING_LOCKED)}
        for j in range(len(lane.times))
    ]
    q_fit, _ = kin.solve_trajectory(
        lane.points,
        lane.valid,
        q_track[0],
        ground=lane.ground,
        prior_weight=CONSISTENCY_PRIOR,
        iterations=30,
        **planted_stance(lane),
        prior_trajectory=q_track,
        bounds=lane.bounds,
        locked_per_frame=locked,
        axis_targets_per_frame=lane_axis_targets(lane),
        marker_weights=lane_split_weights(lane),
    )
    return smooth_lane(q_fit, lane, TRACKING_CUTOFF_HZ, sim=sim)


def shooting_fit(
    lane: Lane,
    kin: FullBodyMarkerKinematics,
    sim: fs.FullBodySimulator,
    q_track: np.ndarray,
    q_ref: np.ndarray,
    log: logging.Logger,
    config: ShootingFitConfig,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Iterative-learning pelvis-drift correction of the tracked reference (FB-5, MM-7b).

    Despite the legacy ``shooting_fit`` name, this is an iterative-learning
    (ILC) coordinate update rather than a boundary-value or dynamics-defect
    shooting solver: each iteration replays the current reference, measures
    how far the pelvis drifted from the reference pelvis path, shifts the
    pelvis command against that drift by ``config.gain``, re-solves the
    joints against the markers with the command pinned (``SHOOTING_LOCKED``),
    and low-passes the result.

    Returns:
        (best_q, zmp, report): optimized reference, ZMP result, and iteration history.
    """
    backend = config.tracking_backend
    root = [kin.coordinate_order.index(name) for name in SHOOTING_LOCKED]
    target = q_track[:, root].copy()
    command = target.copy()
    history: list[dict[str, Any]] = []
    best_q, best_rms = q_track, np.inf
    for k in range(config.iterations + 1):
        record, sim_q = replay(sim, lane, q_track, tracking_backend=backend)
        scores = score_reference(
            lane,
            kin,
            sim,
            q_track,
            tracking_backend=backend,
            record=record,
            sim_q=sim_q,
        )
        rms = scores["replay_marker_rms_m"]
        root_err = _root_error_m(sim_q, q_ref)
        zmp = lane_reference_zmp(sim, lane, q_track)
        history.append(
            {
                "iteration": k,
                "replay_marker_rms_m": rms,
                "replay_segment_rms_m": scores["replay_segment_rms_m"],
                "root_error_max_m": float(root_err.max()),
                "root_error_1_4s_m": _root_error_at(root_err, lane.rate_hz),
                "weight_fraction_min": scores["weight_fraction_min"],
                **_reference_drift(lane, kin, q_track, q_ref),
                "pelvis_command_offset_max_m": float(
                    np.abs(command[:, :2] - target[:, :2]).max()
                ),
                **zmp_summary(zmp, lane.times),
            }
        )
        _log_shooting_iteration(log, history[-1])
        if rms < best_rms:
            best_q, best_rms = q_track, rms
        if k == config.iterations:
            break
        command = _next_pelvis_command(command, sim_q[:, root] - target, config)
        q_track = _refit_with_pinned_pelvis(lane, kin, sim, q_track, command)
    zmp = lane_reference_zmp(sim, lane, best_q)
    report = {
        "locked": list(SHOOTING_LOCKED),
        "relaxation": config.gain,
        "root_yaw_weight": config.root_yaw_weight,
        "iterations": history,
        "best_iteration": int(
            np.argmin([float(h["replay_marker_rms_m"]) for h in history])
        ),
    }
    return best_q, zmp, report


def zmp_filter(
    lane: Lane,
    kin: FullBodyMarkerKinematics,
    sim: fs.FullBodySimulator,
    q_track: np.ndarray,
    zmp: dict[str, Any],
    log: logging.Logger,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Dynamics filter on the tracked reference (MM-7b).

    Each pass projects the reference zero-moment point into the per-frame
    support polygon shrunk by ``ZMP_MARGIN_M``, finds the smallest smooth
    centre-of-mass shift whose cart-table effect closes the gap, bounds it
    per frame by the base of support's narrowest width (#13112), re-solves
    the IK against the markers with the shifted centre-of-mass path as
    per-frame rows, and low-passes the result again.

    Returns:
        (q_track, zmp, report): filtered reference trajectory, final ZMP, and report.
    """
    from src.shared.python.motion_matching import full_body_forward_dynamics as fs

    basis = kin._plane_basis(lane.ground)
    passes = []
    report = {
        "margin_m": ZMP_MARGIN_M,
        "com_weight": ZMP_COM_WEIGHT,
        "before": zmp_summary(zmp, lane.times),
    }
    rate_hz = lane.rate_hz
    for k in range(ZMP_FILTER_ITERATIONS):
        target = np.array(
            [
                project_inside(point, hull, ZMP_MARGIN_M) if not unloaded else point
                for point, hull, unloaded in zip(
                    zmp["zmp_xy"], zmp["hull_xy"], zmp["unloaded"], strict=True
                )
            ]
        )
        heights = zmp["com"][:, 2] - lane.ground.height_m
        shift = cart_table_shift(zmp["zmp_xy"], target, heights, lane.times)
        # #13112: the correction may not carry the centre of mass across the
        # base of support (its narrowest width per frame); see
        # ``dynamics_filter.bound_com_shift`` for the derivation.
        limits = np.array([support_min_width(hull) for hull in zmp["hull_xy"]])
        unbounded_max = float(np.sqrt(np.einsum("ij,ij->i", shift, shift)).max())
        shift, clipped = bound_com_shift(shift, limits)
        com_goal = zmp["com"][:, :2] + shift
        goals = [(basis @ np.r_[g, 0.0], ZMP_COM_WEIGHT) for g in com_goal]
        q_new, fits = kin.solve_trajectory(
            lane.points,
            lane.valid,
            q_track[0],
            ground=lane.ground,
            prior_weight=CONSISTENCY_PRIOR,
            iterations=30,
            **planted_stance(lane),
            prior_trajectory=q_track,
            bounds=lane.bounds,
            **trajectory_weld_options(lane),
            com_targets_per_frame=goals,
            axis_targets_per_frame=lane_axis_targets(lane),
            marker_weights=lane_split_weights(lane),
        )
        q_track = smooth_lane(q_new, lane, TRACKING_CUTOFF_HZ, sim=sim)
        zmp = lane_reference_zmp(sim, lane, q_track)
        errors = marker_errors(kin, q_track, lane.points)
        passes.append(
            {
                "pass": k + 1,
                "com_shift_max_m": float(
                    np.sqrt(np.einsum("ij,ij->i", shift, shift)).max()
                ),  # ⚡ Bolt: np.sqrt(np.einsum) avoids temporary allocations and is ~2.4x faster than np.linalg.norm(..., axis=1)
                "com_shift_unbounded_max_m": unbounded_max,
                "com_shift_bound_min_m": float(limits.min()),
                "com_shift_clipped_frames": int(clipped.sum()),
                "marker_rms_m": float(np.sqrt(np.mean(errors[lane.valid] ** 2))),
                "closure_error_max_m": float(max(f.closure_error_m for f in fits)),
                **zmp_summary(zmp, lane.times),
            }
        )
        log.info(
            "zmp filter pass %d: com shift max %.1f mm, markers %.1f mm, zmp outside "
            "%.2f (1.0-1.5 s %.2f), max %.0f mm",
            k + 1,
            passes[-1]["com_shift_max_m"] * 1e3,
            passes[-1]["marker_rms_m"] * 1e3,
            passes[-1]["outside_fraction"],
            passes[-1]["outside_fraction_1s_to_1_5s"],
            passes[-1]["outside_max_m"] * 1e3,
        )
    report["passes"] = passes
    return q_track, zmp, report


def rom_flags(q: np.ndarray, names: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Human range-of-motion violations of a trajectory (degrees, frames).

    Args:
        q: (N, nq) coordinate trajectory.
        names: Sequence of coordinate names matching columns of q.

    Returns:
        Dictionary mapping coordinate name to violation details.
    """
    found = violations(q, names, HUMAN_RANGES_DEG)
    return {
        name: {
            "max_excess_deg": round(v.max_excess_deg, 2),
            "frames": v.frames,
            "fraction": round(v.fraction, 4),
        }
        for name, v in found.items()
    }


def com_report(
    sim: fs.FullBodySimulator,
    kin: FullBodyMarkerKinematics,
    q: np.ndarray,
    ground: GroundPlane,
) -> dict[str, Any]:
    """Whole-body-plus-club centre of mass at ``q`` and support polygon check.

    Args:
        sim: Full-body simulator for mass properties.
        kin: Marker kinematics for contact sphere positions.
        q: (nq,) joint coordinate vector.
        ground: Ground plane.

    Returns:
        Dictionary reporting CoM position, height, polygon inclusion, and offset.
    """
    com, _ = sim.centre_of_mass(q)
    points = kin.sphere_ground_points(q, ground)
    polygon = np.array([p[:2] for p in points.values()])
    return {
        "com_m": [float(v) for v in com],
        "height_above_ground_m": float(com[2] - ground.height_m),
        "inside_support_polygon": bool(convex_hull_contains(com[:2], polygon)),
        "polygon_centroid_offset_m": float(np.linalg.norm(com[:2] - polygon.mean(0))),
    }


@dataclass(frozen=True)
class DynamicsReportInputs:
    """Inputs required to construct the full forward dynamics tracking report."""

    record: Any
    sim_q: np.ndarray
    q_ref: np.ndarray
    lane: Lane
    kin: FullBodyMarkerKinematics
    adapter: Any
    zmp: dict[str, Any]
    labels: tuple[str, ...] | Sequence[str]
    zmp_filter_report: dict[str, Any] | None = None
    centroidal_filter_report: dict[str, Any] | None = None
    shooting_report: dict[str, Any] | None = None
    sim_errors: np.ndarray | None = None
    tracking_backend: str = "kkt"
    finish_feasibility: dict[str, Any] | None = None
    #: Scaled document and calibrated head-triad attachments that place the
    #: face centre, the one clubhead measurement point (#12682).
    club_spec: Mapping[str, Any] | None = None
    club_attachments: Mapping[str, tuple[str, Sequence[float]]] | None = None


def _fd_phase_block(
    inputs: DynamicsReportInputs, sim_errors: np.ndarray
) -> dict[str, Any]:
    """``dynamics.fd_phase``: the phase split at the reference face-centre
    ball passage plus the face-centre clubhead speed block (#12682)."""
    lane, spec = inputs.lane, inputs.club_spec
    reference = model_face_path(inputs.kin, inputs.q_ref, lane.times, spec)
    block = fd_phase_report(lane.times, sim_errors, lane.valid, reference.centres)
    if block["status"] == "ok":
        block.update(
            post_impact_window_rms(
                lane.times, sim_errors, lane.valid, block["impact_time_s"]
            )
        )
    block["clubhead_speed"] = clubhead_speed_report(
        simulated=model_face_path(inputs.kin, inputs.sim_q, lane.times, spec),
        reference=reference,
        capture=capture_face_path(
            lane.times,
            (lane.points, lane.valid, lane.labels),
            inputs.club_attachments,
            spec,
        ),
    )
    return block


def _build_reference_zmp_report(
    zmp: Mapping[str, Any],
    times: np.ndarray,
) -> dict[str, Any]:
    return {
        "description": (
            "zero-moment point the tracked reference demands of this model "
            "against the support polygon of the spheres on the plane at each frame; "
            "outside means no unilateral foot contact can realise the reference there"
        ),
        "outside_fraction": float((zmp["outside_m"] > 0).mean()),
        "outside_fraction_1s_to_1_5s": float(
            (zmp["outside_m"][(times >= 1.0) & (times < 1.5)] > 0).mean()
        ),
        "outside_max_m": float(zmp["outside_m"].max()),
        "unloaded_fraction": float(zmp["unloaded"].mean()),
        "vertical_grf_over_weight": [
            float(zmp["grf_over_weight"][:, 2].min()),
            float(zmp["grf_over_weight"][:, 2].max()),
        ],
        "horizontal_grf_over_weight_max": float(
            np.sqrt(
                np.einsum(
                    "ij,ij->i",
                    zmp["grf_over_weight"][:, :2],
                    zmp["grf_over_weight"][:, :2],
                )
            ).max()
        ),  # ⚡ Bolt: np.sqrt(np.einsum) avoids temporary allocations and is ~2.4x faster than np.linalg.norm(..., axis=1)
    }


def _build_backswing_metrics(
    sim_q: np.ndarray,
    q_ref: np.ndarray,
    sim_errors: np.ndarray,
    valid: np.ndarray,
    frames: int,
    record: Any,
    rate_hz: float,
) -> dict[str, Any]:
    limit = min(int(round(1.0 * rate_hz)) + 1, frames)
    return {
        "root_error_max_m": float(
            np.sqrt(
                np.einsum(
                    "ij,ij->i", diff := (sim_q[:limit, :3] - q_ref[:limit, :3]), diff
                )
            ).max()
        ),  # ⚡ Bolt: np.sqrt(np.einsum) avoids temporary allocations and is ~2.4x faster than np.linalg.norm(..., axis=1)
        "marker_rms_m": float(np.sqrt(np.mean(sim_errors[:limit][valid[:limit]] ** 2))),
        "weight_fraction_min": float(
            record.weight_fraction[record.time_s <= 1.0].min()
        ),
        "weight_fraction_max": float(
            record.weight_fraction[record.time_s <= 1.0].max()
        ),
    }


def compute_swing_phase_windows(
    times: np.ndarray,
) -> tuple[tuple[str, float, float], ...]:
    """Compute (phase_name, start_time, end_time) tuples for canonical swing phases."""
    if len(times) == 0:
        return ()
    t_start = float(times[0])
    t_end = float(times[-1])
    t_span = t_end - t_start
    t_addr_end = t_start + min(0.30, 0.2 * t_span)
    return (
        ("address", t_start, t_addr_end),
        ("backswing", t_addr_end, t_start + 0.60 * t_span),
        ("downswing", t_start + 0.60 * t_span, t_start + 0.72 * t_span),
        ("impact", t_start + 0.72 * t_span, t_start + 0.78 * t_span),
        ("follow_through", t_start + 0.78 * t_span, t_end),
    )


def compute_phase_weight_fractions(
    times: np.ndarray,
    record_time_s: np.ndarray,
    weight_fraction: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Compute weight-fraction summary statistics partitioned by biomechanical swing phase.

    Phases:
        - address: start to min(0.30 s, 20% of duration)
        - backswing: end of address to 60% of duration
        - downswing: 60% to 72% of duration
        - impact: 72% to 78% of duration
        - follow_through: 78% of duration to end

    Args:
        times: Array of capture timestamps.
        record_time_s: Array of simulation timestamps.
        weight_fraction: Array of total vertical contact force / body weight.

    Returns:
        Dictionary mapping phase name to dict with 'min', 'max', 'mean' weight fractions.
    """
    if len(times) == 0 or len(record_time_s) == 0:
        return {}

    phase_windows = compute_swing_phase_windows(times)
    out: dict[str, dict[str, float]] = {}
    for name, t0, t1 in phase_windows:
        mask = (record_time_s >= t0) & (record_time_s <= t1)
        if mask.any():
            wf_sub = weight_fraction[mask]
            out[name] = {
                "min": float(wf_sub.min()),
                "max": float(wf_sub.max()),
                "mean": float(wf_sub.mean()),
            }
        else:
            out[name] = {
                "min": 0.0,
                "max": 0.0,
                "mean": 0.0,
            }
    return out


def build_dynamics_report(
    inputs: DynamicsReportInputs,
) -> tuple[dict[str, Any], np.ndarray]:
    """Build the structured dynamics tracking report and compute tracking errors.

    Preconditions:
    - ``inputs.sim_q`` and ``inputs.q_ref`` must have identical shapes.
    - ``inputs.lane.times`` must match length of ``inputs.sim_q``.

    Returns:
    - ``(dynamics_report, sim_errors)``
    """
    lane = inputs.lane
    kin = inputs.kin
    adapter = inputs.adapter
    record = inputs.record
    sim_q = inputs.sim_q
    q_ref = inputs.q_ref

    sim_errors = (
        inputs.sim_errors
        if inputs.sim_errors is not None
        else marker_errors(kin, sim_q, lane.points)
    )

    rate_hz = lane.rate_hz
    report = {
        "duration_s": float(lane.times[-1]),
        "dt_s": replay_dt_s(adapter),
        "controller": {
            "type": "computed torque tracking, unactuated root",
            "backend": validate_tracking_backend(inputs.tracking_backend),
            "omega_rad_s": _replay_gains(lane, inputs.tracking_backend).omega_rad_s,
            "zeta": 1.0,
            "balance": BALANCE,
            "tracking_cutoff_hz": TRACKING_CUTOFF_HZ,
        },
        "contact_parameters": adapter.contact_parameters.as_document(),
        "zmp_filter": inputs.zmp_filter_report,
        "centroidal_filter": inputs.centroidal_filter_report,
        "shooting_fit": inputs.shooting_report,
        "reference_zmp": _build_reference_zmp_report(inputs.zmp, lane.times),
        "finish_feasibility": inputs.finish_feasibility,
        "marker_rms_m": float(np.sqrt(np.mean(sim_errors[lane.valid] ** 2))),
        "segment_rms_m": segment_rms(inputs.labels, sim_errors, lane.valid),
        "joint_tracking_rms_rad": float(
            np.sqrt(np.mean((sim_q[:, 6:] - q_ref[:, 6:]) ** 2))
        ),
        "root_tracking_rms_m": float(
            np.sqrt(np.mean((sim_q[:, :3] - q_ref[:, :3]) ** 2))
        ),
        "weight_fraction": weight_fraction_report(lane, record),
        "inside_support_polygon_fraction": float(record.inside_support_polygon.mean()),
        "range_of_motion_flags": rom_flags(sim_q, kin.coordinate_order),
        "root_error_timeline_m": {
            f"{t:.2f}": float(
                math.sqrt(
                    np.vdot(
                        diff := (
                            sim_q[int(round(t * rate_hz)), :3]
                            - q_ref[int(round(t * rate_hz)), :3]
                        ),
                        diff,
                    )
                )
            )  # ⚡ Bolt: math.sqrt(np.vdot) avoids temporary allocations and is faster than np.linalg.norm for small 1D arrays
            for t in (0.0, 0.25, 0.5, 0.75, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.75)
            if int(round(t * rate_hz)) < lane.frames
        },
        "backswing_to_1s": _build_backswing_metrics(
            sim_q,
            q_ref,
            sim_errors,
            lane.valid,
            lane.frames,
            record,
            rate_hz=rate_hz,
        ),
        "fd_phase": _fd_phase_block(inputs, sim_errors),
        "peak_joint_torque_n_m": float(np.abs(record.tau).max()),
        "lowest_sphere_height_min_m": float(record.lowest_sphere_height_m.min()),
        "lowest_sphere_height_max_m": float(record.lowest_sphere_height_m.max()),
        "ball_impact": getattr(record, "ball_impact", None),
    }
    knee_block = knee_flexion_dynamics_block(lane, kin, q_ref, sim_q)
    if knee_block is not None:
        report["knee_flexion_deg"] = knee_block
    return report, sim_errors


def knee_flexion_dynamics_block(
    lane: Any, kin: Any, q_ref: np.ndarray, sim_q: np.ndarray
) -> dict[str, Any] | None:
    """``dynamics.knee_flexion_deg`` when the address set knee targets (#12684).

    The IK reference and FD replay knee flexion over the first static window
    (``address_knee.knee_flexion_window_report``). None when ``lane.knees`` is
    not a ``KneeTargets`` (``--knee-flexion off``), so those receipts are
    unchanged; a capture without a static window is reported as unavailable.
    """
    targets = getattr(lane, "knees", None)
    if not isinstance(targets, address_knee.KneeTargets):
        return None
    try:
        window = address_window(lane.points, lane.valid, tuple(lane.labels))
    except ValueError as exc:
        return {"enabled": True, "status": f"unavailable: {exc}"}
    block = address_knee.knee_flexion_window_report(kin, q_ref, sim_q, targets, window)
    block["status"] = "ok"
    return block


def replay_sensitivity_block(
    sim: fs.FullBodySimulator,
    lane: Lane,
    kin: FullBodyMarkerKinematics,
    tracks: tuple[np.ndarray, np.ndarray],
    fd_phase: Mapping[str, Any],
    *,
    replay_options: Mapping[str, Any] | None = None,
    epsilon: float = 1e-6,
) -> dict[str, Any]:
    """Receipt block ``dynamics.replay_sensitivity`` (#13112, opt-in).

    Replays the tracked reference once more with a seeded 1e-6 offset of
    every coordinate and reports the Lyapunov-style growth of the marker
    separation before and after impact (``replay_sensitivity``). Costs one
    extra replay; reports only. ``tracks`` is ``(q_track, sim_q)``: the
    tracked reference and its nominal replay. ``replay_options`` holds the
    ``tracking_backend`` and ``reference_hook`` passed to ``replay``.
    """
    from src.shared.python.motion_matching.pipeline.replay_sensitivity import (
        replay_sensitivity,
    )

    if fd_phase.get("status") != "ok":
        return {"status": "unavailable", "reason": "no impact split"}
    q_track, sim_q = tracks
    options = dict(replay_options or {})

    def run(reference: np.ndarray) -> np.ndarray:
        _, q = replay(
            sim,
            lane,
            reference,
            tracking_backend=options.get("tracking_backend", "kkt"),
            reference_hook=options.get("reference_hook"),
        )
        return q

    block = replay_sensitivity(
        run,
        kin.marker_positions,
        lane.times,
        q_track,
        sim_q,
        float(fd_phase["impact_time_s"]),
        epsilon=epsilon,
    )
    return {"status": "ok", **block}
