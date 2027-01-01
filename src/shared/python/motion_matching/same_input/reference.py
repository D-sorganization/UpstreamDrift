"""Generate a same-input bundle from a MuJoCo tracking run (#11607).

The canonical pipeline evaluates its computed-torque controller at every RK4
stage, so its logged torques cannot be replayed.  Here the same controller
(same gains and tracked reference) is evaluated once per step and held, with
the exact-KKT MuJoCo plant and per-step closure projection, so the logged
efforts reproduce the reference motion when replayed open loop.

The hold is a bundle parameter (#12279): the default 1 ms hold is the
original contract; an effort hold of 0.125 ms (owner ruling 2026-10-11,
opt-in for the club-face fixtures) re-evaluates the controller at every RK4
substep while the closure projection stays once per 1 ms step.  The RK4
substep count is a bundle parameter too (OSL-16, #13104): a stiff plant
records more than the default eight.  Both arrive as one ``StepPolicy``
(:func:`hold_policy` builds it).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.motion_matching.impact_force import ImpactForce
from src.shared.python.motion_matching.pipeline.constants import DT_S
from src.shared.python.motion_matching.same_input.bundle import InputBundle
from src.shared.python.motion_matching.same_input.closure import project_to_closure
from src.shared.python.motion_matching.same_input.integrator import (
    DEFAULT_POLICY,
    DEFAULT_SUBSTEPS,
    Rollout,
    StepPolicy,
    effort_holds_for,
    integrate,
)
from src.shared.python.motion_matching.same_input.plant import VectorPlant

from src.shared.python.motion_matching.wrist_fd import WristLimits, bounded_source

Array = NDArray[np.float64]
# The original bundle contract: one controller sample held per pipeline step.
DEFAULT_EFFORT_HOLD_S = DT_S


def hold_policy(
    effort_hold_s: float = DEFAULT_EFFORT_HOLD_S, substeps: int = DEFAULT_SUBSTEPS
) -> StepPolicy:
    """Step policy holding each controller sample ``effort_hold_s`` over
    ``substeps`` RK4 substeps per 1 ms step.

    Raises ``ValueError`` if the hold does not split the step into a whole
    number of holds dividing ``substeps`` (see :func:`effort_holds_for`).
    """
    holds = effort_holds_for(effort_hold_s, DT_S, substeps)
    return StepPolicy(substeps=substeps, effort_holds=holds)


@dataclass(frozen=True)
class TrackingOptions:
    """Optional controls for a closed-loop tracked rollout (#15685)."""

    duration_s: float | None = None
    impact: ImpactForce | None = None
    split_time_s: float | None = None
    policy: StepPolicy = DEFAULT_POLICY
    tracker_gains: Mapping[str, Any] | None = None
    wrist_limits: WristLimits | None = None


def _tracking_setup(
    spec_bytes: bytes,
    track_time_s: Array,
    q_track: Array,
    duration_s: float | None,
    split_time_s: float | None = None,
    tracker_gains: Mapping[str, Any] | None = None,
) -> tuple[Any, Array, Array, int]:
    """Controller, start state and step count shared by every closed-loop run.

    The controller is the pipeline computed-torque law built once on the
    MuJoCo model, so closed-loop runs in different engines use the identical
    control function of ``(t, q, v)``.  ``split_time_s`` (bundle clock) splits
    its reference rates at the ball impact.
    """
    from src.engines.physics_engines.mujoco.python.full_body_model import (
        NativeMujocoFullBodyModel,
    )
    from src.shared.python.motion_matching import full_body_forward_dynamics as fs
    from src.shared.python.motion_matching.pipeline.dynamics import (
        TrackerGains,
        build_tracking_controller,
    )

    times = np.asarray(track_time_s, dtype=float) - float(track_time_s[0])
    track = np.asarray(q_track, dtype=float)
    if times.ndim != 1 or track.shape[0] != times.size or np.any(np.diff(times) <= 0):
        raise ValueError("q_track rows must match strictly increasing times")
    span = float(times[-1]) if duration_s is None else float(duration_s)
    if not 0.0 < span <= float(times[-1]) + DT_S / 2:
        raise ValueError("duration_s must lie within the reference span")
    sim = fs.FullBodySimulator(NativeMujocoFullBodyModel(spec_bytes))
    q0 = fs.preload_feet(sim, track[0])
    v0 = sim.consistent_velocity(q0, np.gradient(track, times, axis=0)[0])
    controller = build_tracking_controller(
        sim,
        times,
        track,
        split_time_s=split_time_s,
        gains=TrackerGains.from_mapping(tracker_gains),
    )
    return controller, q0, v0, int(round(span / DT_S))


def _spec_ground_height_m(document: Any) -> float:
    """The calibrated ground plane of a run spec document (metres, #16120).

    ``contact.ground.height_m`` is the plane the capture's ground was
    calibrated onto. A spec without that calibration cannot certify where the
    ground is, so a re-address needing it fails closed rather than assuming
    zero.
    """
    ground = (document.get("contact") or {}).get("ground") or {}
    height = ground.get("height_m")
    if height is None or not np.isfinite(float(height)):
        raise ValueError(
            "the run spec has no calibrated ground plane (contact.ground."
            "height_m is null or non-finite); the replay ball cannot be "
            "checked against the ground (#16120)"
        )
    return float(height)


def readdress_reference_impact(
    impact: ImpactForce,
    q0: Array,
    poses: Any,
    *,
    ground_height_m: float,
) -> ImpactForce | None:
    """Re-address a passage plan onto the observed face at ``q0``.

    Preconditions: ``impact`` is an unscheduled passage plan and
    ``ground_height_m`` is finite. ``poses(q0)`` contains ``impact.frame``.

    Postconditions: a tee inside the legal range returns the plan from
    :meth:`ImpactForce.at_address`. When the observed face is above every
    legal tee, the result is ``None``: the reference keeps that face and the
    ball is not moved down to fit (#14727). A buried ball still raises
    ``ValueError`` (#16120).
    """
    if impact.trigger != "passage" or impact.scheduled:
        raise ValueError("only an unscheduled passage plan is re-addressed")
    if not np.isfinite(ground_height_m):
        raise ValueError("ground_height_m must be finite")
    try:
        return impact.at_address(q0, poses, ground_height_m=ground_height_m)
    except ValueError as exc:
        if "no legal tee holds the ball" not in str(exc):
            raise
        return None


#: The admissible square-at-impact face band of the SHOW reference (#14727).
SQUARE_FACE_BAND_DEG = 5.0


def _float_array(values: object, name: str, ndim: int) -> Array:
    """``values`` as float64 with ``ndim`` dimensions; an object array holding
    ``True`` would coerce silently to ``1.0``, so non-numeric dtypes are refused.
    """
    raw = np.asarray(values)
    if raw.dtype == np.bool_ or raw.dtype.kind in "ObSU":
        raise ValueError(f"{name} must hold floats, not {raw.dtype} values")
    out = np.asarray(raw, dtype=np.float64)
    if out.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}-D array")
    return out


def _sample_clock(time_s: object) -> Array:
    """A finite, strictly increasing sample clock of at least two samples."""
    t = _float_array(time_s, "time_s", 1)
    if not np.all(np.isfinite(t)):
        raise ValueError("time_s must be finite")
    if t.size < 2 or np.any(np.diff(t) <= 0.0):
        raise ValueError("time_s must be two or more strictly increasing samples")
    return t


def reference_face_degrees(spec_bytes: bytes, time_s: Array, q: Array) -> Array:
    """Horizontal clubface angle (degrees) of a spec-ordered reference series.

    The rendered ``Clubhead`` normal of every sample on the horizontal plane: the
    open-positive convention of the club-face fixtures (#12221, OSV-8) that reads
    about +5.5 deg at the A2 neutral address. Returns a finite float64
    ``(len(time_s),)`` series in (-180, 180].

    Raises:
        ValueError: an unusable clock, ``q`` that is not finite float rows of
            ``(len(time_s), len(coordinate_order))``, a spec with no Clubhead
            frame, or an unobservable face. Inputs are checked before FK loads.
    """
    t = _sample_clock(time_s)
    rows = _float_array(q, "q", 2)
    if not np.all(np.isfinite(rows)):
        raise ValueError("q must be finite")
    coordinates = len(json.loads(spec_bytes)["coordinate_order"])
    if rows.shape != (t.size, coordinates):
        raise ValueError(
            f"q must be ({t.size}, {coordinates}) in the spec's coordinate order,"
            f" got {rows.shape}"
        )
    # Shared motion matching stays engine-free: the MuJoCo rendering lives in
    # the impact-parameters adapter, which owns the engine import.
    from src.shared.python.impact_parameters.adapters import (
        reference_face_degrees_from_mujoco,
    )

    return reference_face_degrees_from_mujoco(spec_bytes, t, rows)


def _wrap_deg(angle_deg: Array | float) -> Array:
    """Angles folded into (-180, 180], the range of a measured face angle."""
    return (np.asarray(angle_deg, dtype=np.float64) + 180.0) % 360.0 - 180.0


def _square_entry_time(
    time_s: Array, face_deg: Array, impact_time_s: float | None, band_deg: float
) -> float | None:
    """When the face enters the band, nearest impact (earliest without one).

    A sample enters when its predecessor sat outside the band.
    """
    inside = np.abs(face_deg) <= band_deg
    entries = np.flatnonzero(inside[1:] & ~inside[:-1])
    if not entries.size:
        return None
    before = np.abs(face_deg[entries])
    span = before - np.abs(face_deg[entries + 1])
    frac = np.divide(
        before - band_deg, span, out=np.zeros_like(before), where=span > 0.0
    )
    crossed = time_s[entries] + frac * (time_s[entries + 1] - time_s[entries])
    if impact_time_s is None:
        return float(crossed[0])
    return float(crossed[int(np.argmin(np.abs(crossed - impact_time_s)))])


def face_baseline_disclosure(
    face_deg: Array,
    time_s: Array,
    *,
    impact_time_s: float | None = None,
    square_band_deg: float = SQUARE_FACE_BAND_DEG,
) -> dict[str, Any]:
    """What a reference's clubface actually reads, as a JSON-ready record.

    ``face_deg`` is one motion's per-sample face angle (from
    :func:`reference_face_degrees` for a model reference); NaN marks a frame the
    capture's head triad did not observe. The record answers the question that
    opened #14727: the face at address, the face at the impact sample, and when
    it enters the square band nearest delivery. Every angle is measured or
    ``None``, and an unobserved frame is counted, never replaced by a zero.

    Raises:
        ValueError: the series and clock differ in length or the clock is
            unusable, ``impact_time_s`` is not finite or lies outside the
            series, ``square_band_deg`` is not a positive finite width.
    """
    t = _sample_clock(time_s)
    series = _float_array(face_deg, "face_deg", 1)
    if series.shape != t.shape:
        raise ValueError("face_deg and time_s must have the same length")
    if not np.isfinite(square_band_deg) or square_band_deg <= 0.0:
        raise ValueError("square_band_deg must be a positive finite width")
    impact: float | None = None
    if impact_time_s is not None:
        impact = float(impact_time_s)
        if not np.isfinite(impact) or not t[0] <= impact <= t[-1]:
            raise ValueError("impact_time_s must be finite and inside the series")
    seen = np.isfinite(series)
    record: dict[str, Any] = {
        "frames": int(t.size),
        "horizon_s": float(t[-1]),
        "impact_time_s": impact,
        "observed_frames": int(seen.sum()),
        "face_observable": bool(seen.all()),
        "address_deg": None,
        "impact_deg": None,
        "square_time_s": None,
        "min_deg": None,
        "max_deg": None,
    }
    if not seen.any():
        return record
    # Statistics run on the continuous angle, so a +-180 deg pass is not read as
    # a square face; reported angles fold back into (-180, 180].
    smooth = np.degrees(np.unwrap(np.radians(series[seen])))
    angles = _wrap_deg(smooth)
    record["address_deg"] = float(angles[0])
    record["min_deg"] = float(angles.min())
    record["max_deg"] = float(angles.max())
    if impact is not None:
        record["impact_deg"] = float(_wrap_deg(np.interp(impact, t[seen], smooth)))
    record["square_time_s"] = _square_entry_time(
        t[seen], angles, impact, square_band_deg
    )
    return record


def face_at_event_samples(
    face_deg: Array, time_s: Array, frames: Mapping[str, int]
) -> dict[str, float | None]:
    """The face angle at each named event sample, or ``None`` where there is none.

    ``face_deg`` is one motion's per-sample face angle (from
    :func:`reference_face_degrees`); NaN marks a frame the capture's head triad
    did not observe. Events arrive as sample indices because the stills'
    ``event_frames`` come from the face-centre rules, not from times, so this is
    the sample-index companion of :func:`face_baseline_disclosure`. An event
    whose sample is unobserved or lies past the series reports ``None``: a still
    of a moment the reference does not cover has no face angle, and borrowing the
    nearest reading would invent one. Angles fold through the same helper the
    disclosure uses, so an event angle and a disclosure angle for one sample
    cannot disagree by 360 degrees.

    Raises:
        ValueError: the series and clock differ in length or the clock is
            unusable, or an event frame is not a non-negative whole sample.
    """
    t = _sample_clock(time_s)
    series = _float_array(face_deg, "face_deg", 1)
    if series.shape != t.shape:
        raise ValueError("face_deg and time_s must have the same length")
    record: dict[str, float | None] = {}
    for name, frame in frames.items():
        if isinstance(frame, bool) or not isinstance(frame, (int, np.integer)):
            raise ValueError(f"{name} event frame {frame!r} is not a sample index")
        if frame < 0:
            raise ValueError(f"{name} event frame {frame} is negative")
        if frame >= series.size:
            record[name] = None
            continue
        angle = series[int(frame)]
        record[name] = None if not np.isfinite(angle) else float(_wrap_deg(angle))
    return record


def _closed_loop_rollout(
    engine: str,
    spec_bytes: bytes,
    track_time_s: Array,
    q_track: Array,
    options: TrackingOptions,
) -> Rollout:
    """Shared closed-loop rollout honoring :class:`TrackingOptions`."""
    controller, q0, v0, steps = _tracking_setup(
        spec_bytes,
        track_time_s,
        q_track,
        options.duration_s,
        options.split_time_s,
        options.tracker_gains,
    )
    plant = VectorPlant(engine, spec_bytes)
    start = project_to_closure(plant, q0, v0)
    impact = options.impact
    if impact is not None and impact.trigger == "passage" and not impact.scheduled:
        impact = readdress_reference_impact(
            impact,
            start.q,
            plant.kinematic_frames,
            ground_height_m=_spec_ground_height_m(json.loads(spec_bytes)),
        )

    def source(_k: int, t: float, q: Array, v: Array) -> Array:
        return controller(t, q, v)

    limited = options.wrist_limits
    return integrate(
        plant,
        start.q,
        start.v,
        source
        if limited is None
        else bounded_source(
            controller,
            tuple(plant.coordinate_order),
            DT_S / options.policy.effort_holds,
            limited,
        ),
        steps=steps,
        dt_s=DT_S,
        policy=options.policy,
        impact=impact,
    )


def closed_loop(
    engine: str,
    spec_bytes: bytes,
    track_time_s: Array,
    q_track: Array,
    *,
    duration_s: float | None = None,
    impact: ImpactForce | None = None,
    split_time_s: float | None = None,
    policy: StepPolicy = DEFAULT_POLICY,
) -> Rollout:
    """Track ``q_track`` in ``engine`` with the shared controller held per step.

    ``impact`` is the ball force plan on the bundle clock (time zero at
    ``track_time_s[0]``); an unscheduled passage plan is re-addressed to this
    run's start pose against the spec's calibrated ground (#16120). A face
    that no legal tee can hold is kept and the ball is left unplaced
    (#14727), so the reference is still emitted. A latched plan comes from
    this engine's own state.
    ``split_time_s`` (same clock) splits the controller's reference rates at
    the reference's impact.  ``policy`` sets the effort hold (a bundle's
    ``step_policy()`` for a like-for-like comparison).
    """
    return _closed_loop_rollout(
        engine,
        spec_bytes,
        track_time_s,
        q_track,
        TrackingOptions(
            duration_s=duration_s,
            impact=impact,
            split_time_s=split_time_s,
            policy=policy,
        ),
    )


def bundle_impact_plan(bundle: InputBundle) -> tuple[ImpactForce | None, float | None]:
    """The ball plan and reference split a derived run inherits from ``bundle``.

    ``scripts.same_input_bundle`` re-arms a run's plan the same way before a
    closed-loop replay, so a bundle that is regenerated from another bundle
    (a trunk migration, an engine cross-check) carries its contact instead of
    silently recording ``ball_impact: null`` (#16055).  Re-arming keeps the
    derived run's own latched force as the recorded evidence rather than
    copying the source run's, and both times stay on the bundle clock, which
    the derived run shares: bundle times start at zero and a derived bundle
    keeps ``dt_s`` and the sample count.
    """
    record = bundle.provenance.get("ball_impact")
    split = bundle.provenance.get("impact_split_time_s")
    plan = None if record is None else ImpactForce.from_record(record).rearmed()
    return plan, None if split is None else float(split)


def generate_tracked_bundle(
    spec_bytes: bytes,
    track_time_s: Array,
    q_track: Array,
    *,
    options: TrackingOptions | None = None,
    provenance: dict[str, Any] | None = None,
) -> InputBundle:
    """Track ``q_track`` in MuJoCo with explicit :class:`TrackingOptions`.

    Delegates to :func:`closed_loop` when no custom ``tracker_gains`` are set,
    preserving the default reference-bundle contract, and runs the same
    computed-torque tracker with custom gains when supplied (#15685).
    """
    resolved = options if options is not None else TrackingOptions()
    policy = StepPolicy(
        substeps=resolved.policy.substeps, effort_holds=resolved.policy.effort_holds
    )
    if resolved.tracker_gains is None and resolved.wrist_limits is None:
        rollout = closed_loop(
            "mujoco",
            spec_bytes,
            track_time_s,
            q_track,
            duration_s=resolved.duration_s,
            impact=resolved.impact,
            split_time_s=resolved.split_time_s,
            policy=policy,
        )
    else:
        rollout = _closed_loop_rollout(
            "mujoco",
            spec_bytes,
            track_time_s,
            q_track,
            TrackingOptions(
                duration_s=resolved.duration_s,
                impact=resolved.impact,
                split_time_s=resolved.split_time_s,
                policy=policy,
                tracker_gains=resolved.tracker_gains,
                wrist_limits=resolved.wrist_limits,
            ),
        )
    if resolved.wrist_limits is not None:
        provenance = {
            **(provenance or {}),
            "wrist_limits": resolved.wrist_limits.manifest(),
        }
    gains_manifest = (
        {"tracker_gains": dict(resolved.tracker_gains)}
        if resolved.tracker_gains
        else {}
    )
    manifest = {
        "ball_impact": rollout.ball_impact,
        "impact_split_time_s": resolved.split_time_s,
        **gains_manifest,
    }
    return _rollout_bundle(
        spec_bytes, rollout, policy, manifest, provenance, track_time_s, q_track
    )


def generate_reference_bundle(
    spec_bytes: bytes,
    track_time_s: Array,
    q_track: Array,
    *,
    duration_s: float | None = None,
    provenance: dict[str, Any] | None = None,
    impact: ImpactForce | None = None,
    split_time_s: float | None = None,
    policy: StepPolicy = DEFAULT_POLICY,
) -> InputBundle:
    """Track ``q_track`` in MuJoCo with the pipeline controller held per step.

    Args:
        spec_bytes: Scaled full-body spec of the run.
        track_time_s: Reference sample times (seconds, increasing).
        q_track: Tracked reference (len(track_time_s), nv) in spec order.
        duration_s: Horizon; defaults to the reference span.
        provenance: Extra manifest fields (source run, capture, ...).
        impact: Ball force plan on the bundle clock; the force latched in
            MuJoCo is recorded as ``provenance["ball_impact"]`` so every
            engine's replay applies it identically (GCV-20).
        split_time_s: Reference impact time on the bundle clock, splitting
            the controller's reference rates (recorded in the provenance).
        policy: RK4 substeps and controller holds per 1 ms step (#12279,
            #13104), from :func:`hold_policy`; the default keeps the original
            contract (eight substeps, one 1 ms hold).  The manifest records
            both, and the run always projects and raises on failure.
    """
    return generate_tracked_bundle(
        spec_bytes,
        track_time_s,
        q_track,
        options=TrackingOptions(
            duration_s=duration_s,
            impact=impact,
            split_time_s=split_time_s,
            policy=policy,
        ),
        provenance=provenance,
    )


def generate_lead_in_bundle(
    spec_bytes: bytes,
    track_time_s: Array,
    q_track: Array,
    *,
    duration_s: float,
    lead_in_steps: int,
    provenance: dict[str, Any] | None = None,
    policy: StepPolicy = DEFAULT_POLICY,
) -> InputBundle:
    """:func:`generate_reference_bundle` started after a settled lead-in.

    OSL-17 (#13131): a run starts at ``track_time_s[0]`` with the feet
    preloaded for the static weight, which is not the contact force a moving
    reference needs, so its first states settle onto the contact.  This run
    tracks ``lead_in_steps`` steps more and the bundle starts that far in,
    on the settled state.  ``duration_s`` spans the bundle; the lead-in is
    recorded as ``provenance["lead_in"]`` (its ``reference_q`` every step).
    There is no ball impact (its plan is on the bundle clock).

    Raises:
        TypeError: If ``lead_in_steps`` is not an integer.
        ValueError: If ``lead_in_steps`` is negative.
    """
    if isinstance(lead_in_steps, bool) or not isinstance(lead_in_steps, int):
        raise TypeError("lead_in_steps must be an integer")
    if lead_in_steps < 0:
        raise ValueError("lead_in_steps must be >= 0")
    policy = StepPolicy(substeps=policy.substeps, effort_holds=policy.effort_holds)
    rollout = closed_loop(
        "mujoco",
        spec_bytes,
        track_time_s,
        q_track,
        duration_s=float(duration_s) + lead_in_steps * DT_S,
        policy=policy,
    )
    rollout, lead_in = drop_lead_in(rollout, lead_in_steps, policy.effort_holds)
    manifest = {"ball_impact": None, "impact_split_time_s": None, **lead_in}
    return _rollout_bundle(
        spec_bytes, rollout, policy, manifest, provenance, track_time_s, q_track
    )


def _rollout_bundle(
    spec_bytes: bytes,
    rollout: Rollout,
    policy: StepPolicy,
    manifest: dict[str, Any],
    provenance: dict[str, Any] | None,
    target_time_s: Array,
    target_q: Array,
) -> InputBundle:
    """Bundle a rollout and original target, preserving caller provenance overrides."""
    holds = policy.effort_holds
    return InputBundle(
        spec_bytes=bytes(spec_bytes),
        coordinate_order=tuple(json.loads(spec_bytes)["coordinate_order"]),
        dt_s=DT_S,
        q0=rollout.q[0],
        v0=rollout.v[0],
        efforts=rollout.efforts[::holds],
        reference_q=rollout.q,
        reference_v=rollout.v,
        reference_engine="mujoco",
        provenance={
            "controller": "pipeline computed-torque (kkt), held per step",
            "max_pose_drift_m": float(rollout.pose_drift.max()),
            **manifest,
            **(provenance or {}),
        },
        effort_holds=holds,
        hold_efforts=None if holds == 1 else rollout.efforts,
        substeps=policy.substeps,
        target_time_s=target_time_s,
        target_q=target_q,
    )


def drop_lead_in(
    rollout: Rollout, steps: int, holds: int
) -> tuple[Rollout, dict[str, Any]]:
    """``rollout`` from step ``steps`` on, and the record of what was dropped.

    Postcondition: with ``steps == 0`` the rollout is returned unchanged and
    the record is empty, so a bundle without a lead-in keeps its manifest.
    """
    if steps == 0:
        return rollout, {}
    if steps >= rollout.q.shape[0] - 1:
        raise ValueError("lead_in_steps must leave at least one bundle step")
    trimmed = Rollout(
        time_s=rollout.time_s[steps:] - rollout.time_s[steps],
        q=rollout.q[steps:],
        v=rollout.v[steps:],
        efforts=rollout.efforts[steps * holds :],
        pose_drift=rollout.pose_drift[steps:],
        failure=rollout.failure,
        ball_impact=rollout.ball_impact,
    )
    record = {
        "lead_in": {
            "steps": int(steps),
            "duration_s": float(steps * DT_S),
            "reason": "the run settles onto its contact before the bundle "
            "starts (OSL-17, #13131)",
            "max_pose_drift_m": float(rollout.pose_drift[:steps].max()),
            "reference_q": rollout.q[:steps].tolist(),
        }
    }
    return trimmed, record
