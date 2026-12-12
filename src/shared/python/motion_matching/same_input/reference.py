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
    return integrate(
        plant,
        start.q,
        start.v,
        lambda _k, t, q, v: controller(t, q, v),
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
    if resolved.tracker_gains is None:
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
            ),
        )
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
