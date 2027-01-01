from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from src.engines.physics_engines.mujoco.python.full_body_ik import (
        FullBodyMarkerKinematics,
    )

from src.shared.python.motion_matching import address_girdle, address_knee
from src.shared.python.motion_matching.arm_mirror import restart_jitter
from src.shared.python.motion_matching.anthropometric_candidate import (
    anthropometric_candidate,
)
from src.shared.python.motion_matching.full_body_spec import (
    canonical_sha256,
    validate_full_body_spec,
)
from src.shared.python.motion_matching.hip_calibration import (
    DEFAULT_HIP_ZERO_TWIST,
    HIP_ZERO_TWIST_MODES,
    LATERAL_SEEDS_M,
    apply_hip_calibration,
    functional_hip_calibration,
    hip_rotation_zero,
    select_hip_zero_twist,
)
from src.shared.python.motion_matching.marker_calibration import (
    PlacementPrior,
    calibrate_constrained_marker_offsets,
    static_marker_offsets,
)
from src.shared.python.motion_matching import posture_metrics as post
from src.shared.python.motion_matching.closure_fit import (
    closure_residual,
    fit_closure_placement,
)
from src.shared.python.motion_matching.pipeline.address_club import (
    driver_sole_clearance_target_m,
    lane_has_club_markers,
)
from src.shared.python.motion_matching.pipeline.constants import (
    ADDRESS_BALANCE_WEIGHT,
    ADDRESS_CLUB_SOLE_WEIGHT,
    ADDRESS_ELBOW_BOUNDS_DEG,
    ADDRESS_RESTART_SPREAD_RAD,
    ADDRESS_RESTARTS,
    ADDRESS_SEEDS_DEG,
    CALIBRATION_ITERATIONS,
    CALIBRATION_PRIOR_FRAMES,
    ELBOW_PIT_WEIGHT,
    ELBOW_PIT_WEIGHTS_NEUTRAL,
    FORWARD_AXIS,
    KNEE_FLEXION_PRIOR_WEIGHT,
    NEUTRAL_BOUNDS_DEG,
    NEUTRAL_LOCKS,
    PRIOR,
    RIGHT_AXIS,
    SCALE_GRID,
    STATIC_FRAMES,
    TRAIL_WRIST_ADDRESS_DEG,
    UP_AXIS,
)
from src.shared.python.motion_matching.pipeline.lane import (
    add_foot_width_spheres,
    add_torsional_friction,
    add_toe_spheres,
    wrist_bounds,
)
from src.shared.python.motion_matching.tour_capture_contract import (
    MARKER_SEGMENTS,
    TourCapture,
)

if TYPE_CHECKING:
    from src.shared.python.motion_matching.pipeline.lane import Lane

from src.shared.python.motion_matching.segment_scale_search import (
    scaled_offsets,
    search_segment_scales,
)

_log = logging.getLogger(__name__)


def posture_summary(kin: Any, q: np.ndarray) -> dict[str, Any]:
    """Spine bend and clavicle-link angles of the model at one pose."""
    if hasattr(kin, "posture_summary"):
        return kin.posture_summary(q)
    adapter = kin.adapter
    m, d = adapter.model, adapter.data
    kin.marker_positions(q)

    def site(frame: str) -> np.ndarray:
        return d.site_xpos[m.site(adapter.metadata["frame_sites"][frame]).id].copy()

    hips = (
        d.xanchor[m.joint("hip_flexion_r").id] + d.xanchor[m.joint("hip_flexion_l").id]
    ) / 2
    spine, hub = site("Spine"), site("Hub")
    bend = post.spine_bend(spine - hips, hub - spine, UP_AXIS, FORWARD_AXIS, RIGHT_AXIS)
    links = {}
    for side in ("L", "R"):
        v = site(f"{side}S") - hub
        norm_v = float(np.linalg.norm(v))
        if norm_v <= 0.0 or not np.isfinite(norm_v):
            raise ValueError(f"zero-norm clavicle link vector for side '{side}'")
        ratio = float(np.clip(-v[2] / norm_v, -1.0, 1.0))
        links[side] = float(np.degrees(np.arcsin(ratio)))
    return {
        "spine_bend_deg": bend.__dict__,
        "clavicle_link_below_horizontal_deg": links,
        "hips_to_shoulder_centre_m": float(
            np.linalg.norm((site("LS") + site("RS")) / 2 - hips)
        ),
    }


def pelvis_marker_offsets(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Pelvis-frame offsets of the document's waist (pelvis) markers.

    Precondition: ``spec`` attaches every ``MARKER_SEGMENTS["pelvis"]`` marker
    (``KeyError`` otherwise).
    """
    return {
        label: spec["marker_attachments"][label]["offset_m"]
        for label in MARKER_SEGMENTS["pelvis"]
    }


def build_knee_targets(
    lane: Any, spec: Mapping[str, Any], mode: str, *, handedness: str = "right"
) -> address_knee.KneeTargets | None:
    """Address knee targets for ``mode`` (R4, #12684): ``off`` -> None,
    ``prior`` -> the owner prior for both knees, ``capture`` -> each knee's
    reliable capture measurement, the prior where the markers cannot measure it
    (``capture_knee_flexion`` failing for the whole capture falls back to the
    prior with the reason in ``notes``). Postcondition: every knee's provenance
    is in ``sources``."""
    if mode not in address_knee.MODES:
        raise ValueError(
            f"knee_flexion must be one of {address_knee.MODES}, got {mode!r}"
        )
    if mode == "off":
        return None
    measured: dict[str, address_knee.KneeFlexion] = {}
    notes = f"owner prior {address_knee.KNEE_FLEX_PRIOR_DEG:g} deg (#12684)"
    if mode == "capture":
        try:
            measured = address_knee.capture_knee_flexion(
                lane.points,
                lane.valid,
                tuple(lane.labels),
                pelvis_marker_offsets(spec),
                handedness=handedness,
            )
            notes = "capture address median where reliable; " + notes + " elsewhere"
        except (KeyError, ValueError) as exc:
            notes = f"capture knee markers unusable ({exc}); " + notes
    chosen = {
        side: address_knee.resolve_knee_target(measured.get(side), mode=mode)
        for side in ("left", "right")
    }
    return address_knee.KneeTargets(
        {side: chosen[side][0] for side in chosen},
        {side: chosen[side][1] for side in chosen},
        mode,
        handedness,
        KNEE_FLEXION_PRIOR_WEIGHT,
        notes,
        measured,
    )


def _knee_terms(
    lane: Lane,
    kin: FullBodyMarkerKinematics,
    base: np.ndarray,
    bounds: dict[str, tuple[float, float]],
) -> tuple[dict[str, tuple[float, float]], dict[str, Any]]:
    """Address-solve terms of the knee targets (R4, #12684).

    Off (``lane.knees`` None): ``bounds`` unchanged and no extra keyword, so the
    legacy solve is bit-identical. On: the knee ranges stop at straight (hard
    bound) and a ``posture_prior`` pulls each knee to its target flexion.
    """
    knees = getattr(lane, "knees", None)
    if knees is None:
        return bounds, {}
    return address_knee.no_hyperextension_bounds(kin, base, bounds), {
        "posture_prior": address_knee.knee_posture_prior(kin, base, knees)
    }


def _address_constraints(
    lane: Lane,
    kin: FullBodyMarkerKinematics,
    base: np.ndarray,
    neutral: bool,
    girdle_seeds: dict | None,
) -> tuple[
    dict[str, tuple[float, float]],
    dict[str, float] | None,
    dict[str, tuple[float, float]] | None,
]:
    """Keep model bounds while replacing incompatible neutral locks on validated links."""
    bounds = dict(lane.bounds)
    locked = None
    if neutral:
        locked = dict(NEUTRAL_LOCKS)
        bounds |= {
            name: (float(np.radians(lo)), float(np.radians(hi)))
            for name, (lo, hi) in NEUTRAL_BOUNDS_DEG.items()
            if name in kin.coordinate_order
        }
    girdle_prior = None
    if girdle_seeds is not None:
        from src.shared.python.motion_matching.wrist_scapula_rom import (
            WRIST_SCAPULA_ROM,
        )

        girdle_prior = _static_girdle_prior(kin, base, girdle_seeds)
        for name in girdle_prior:
            if locked is not None:
                locked.pop(name, None)
            if name in lane.bounds:
                bounds[name] = lane.bounds[name]
            else:
                rom = WRIST_SCAPULA_ROM[name]
                bounds[name] = (
                    float(np.radians(rom.lower_deg)),
                    float(np.radians(rom.upper_deg)),
                )
    return bounds, locked, girdle_prior


def best_address(
    lane: Lane,
    kin: FullBodyMarkerKinematics,
    base: np.ndarray,
    *,
    neutral: bool = False,
    pit_weight: float = ELBOW_PIT_WEIGHT,
    girdle_seeds: dict | None = None,
) -> Any:
    """Best address fit over the leg seeds; ``neutral`` constrains the scapulae
    and bounds the spine to a straight-torso address.
    """
    bounds, locked, girdle_prior = _address_constraints(
        lane, kin, base, neutral, girdle_seeds
    )
    axis_targets = None
    balance = ADDRESS_BALANCE_WEIGHT if lane.anthropometric else 0.0
    if lane.anthropometric:
        bounds |= {
            name: (float(np.radians(lo)), float(np.radians(hi)))
            for name, (lo, hi) in ADDRESS_ELBOW_BOUNDS_DEG.items()
        }
        axis_targets = lane.pit_targets_for(list(range(STATIC_FRAMES)), pit_weight)
    bounds, knee_terms = _knee_terms(lane, kin, base, bounds)
    solve_terms = dict(knee_terms)
    if girdle_prior is not None:
        solve_terms["posture_prior"] = {
            **knee_terms.get("posture_prior", {}),
            **girdle_prior,
        }
    club_sole_weight = (
        ADDRESS_CLUB_SOLE_WEIGHT if lane_has_club_markers(lane.labels) else 0.0
    )

    def solve(q0: np.ndarray, extra_prior: Mapping[str, float] | None) -> Any:
        return kin.solve_pose(
            lane.points[0],
            lane.valid[0],
            q0,
            ground=lane.ground,
            prior_weight=PRIOR,
            iterations=100,
            flat_feet=lane.stance[0],
            bounds=bounds,
            locked=locked,
            marker_weights=lane.marker_weights,
            prior_weights={**lane.prior_weights, **(extra_prior or {})},
            axis_targets=axis_targets,
            balance_weight=balance,
            club_sole_weight=club_sole_weight,
            club_sole_clearance_m=getattr(lane, "club_sole_clearance_m", 0.0),
            **solve_terms,
        )

    best = None
    rng = np.random.default_rng(0)
    for seed in ADDRESS_SEEDS_DEG:
        start = base.copy()
        for joint, value in seed.items():
            if joint == "hip_rotation" and lane.feet is not None:
                continue  # the shared foot-progression seed sets the foot yaw
            for side in ("r", "l"):
                coord = f"{joint}_{side}"
                if coord in kin.coordinate_order:
                    start[kin.coordinate_order.index(coord)] = float(np.radians(value))
        starts = [start] + [
            np.concatenate(
                [
                    start[:6],
                    start[6:]
                    + restart_jitter(
                        rng,
                        ADDRESS_RESTART_SPREAD_RAD,
                        kin.arm_mirrored,
                        kin.coordinate_order,
                    ),
                ]
            )
            for _ in range(ADDRESS_RESTARTS)
        ]
        for q0 in starts:
            fit = solve(q0, None)
            if best is None or fit.marker_rms_m < best.marker_rms_m:
                best = fit
    feet = getattr(lane, "feet", None)
    if feet is not None and best is not None:
        from src.shared.python.motion_matching.pipeline.address_feet import (
            refine_foot_progression,
        )

        best = refine_foot_progression(kin, best, feet, solve)
    if best is None:
        raise RuntimeError("No viable address fit found across multi-start seeds")
    if knee_terms:
        address_knee.assert_no_hyperextension(kin, best.q)
    return best


def club_fixed_bodies(fix_club_markers: bool) -> tuple[str, ...]:
    """Bodies whose seed markers the static trial keeps (``--fix-club-markers``).

    With the flag the club cluster (``club_markers.CLUB_MARKER_BODY``) stays at
    the document's per-club offsets, so the static trial cannot absorb a grip
    rotation into the club markers and move the capture's measured face (#12221).
    A chain shaft's shaft markers sit on ``SHAFT_MARKER_FRAME`` (#15150 C23)
    and are held with them.
    """
    from src.shared.python.motion_matching.execution.club_markers import (
        CLUB_MARKER_BODY,
        SHAFT_MARKER_FRAME,
    )

    return (CLUB_MARKER_BODY, SHAFT_MARKER_FRAME) if fix_club_markers else ()


def static_offsets(
    lane: Lane,
    kin: FullBodyMarkerKinematics,
    q: np.ndarray,
    seeds: dict,
    fixed_bodies: Sequence[str] = (),
) -> dict:
    """Static-trial placement of every seed marker at pose ``q`` over the
    first ``STATIC_FRAMES`` frames (bodies as in ``seeds``).

    Markers on ``fixed_bodies`` keep their seed offsets.
    """
    frames = list(range(STATIC_FRAMES))
    seen = {
        label
        for label in seeds
        if seeds[label][0] not in fixed_bodies
        and lane.valid[frames, lane.labels.index(label)].any()
    }
    cols = [lane.labels.index(m) for m in seen]
    capture = TourCapture(
        time_s=lane.times[frames],
        labels=tuple(seen),
        points_m=lane.points[np.ix_(frames, cols)],
        valid=lane.valid[np.ix_(frames, cols)],
    )
    bodies = {label: seeds[label][0] for label in seen}
    poses = kin.body_poses(q, sorted(set(bodies.values())))
    placed = static_marker_offsets(capture, bodies, [poses] * len(frames))
    return {label: placed.get(label, seed) for label, seed in seeds.items()}


def _girdle_seeds(seeds: dict) -> dict | None:
    """Missing observations use masks. Incomplete calibration is an error."""
    required = {f"{side}Shoulder{loc}" for side in "LR" for loc in ("Top", "Back")}
    if required.isdisjoint(seeds):
        return None
    if missing := required.difference(seeds):
        raise ValueError(f"Incomplete shoulder calibration: {sorted(missing)}")
    return seeds


def _girdle_prior_check(
    kin: Any, base: np.ndarray, seeds: dict
) -> tuple[dict[str, tuple[float, float]] | None, str | None]:
    """Return a checked girdle prior when applicable, else ``(None, reason)``."""
    if not callable(getattr(kin, "body_poses", None)):
        return None, "backend_missing_body_poses"
    order = getattr(kin, "coordinate_order", None)
    if order is None or any(name not in order for name in address_girdle.COORDINATES):
        return None, "missing_scapular_coordinates"
    required = {f"{side}Shoulder{loc}" for side in "LR" for loc in ("Top", "Back")}
    if required.isdisjoint(seeds):
        return None, "missing_shoulder_markers"
    if missing := required.difference(seeds):
        return None, f"incomplete_shoulder_markers:{','.join(sorted(missing))}"
    try:
        return _static_girdle_prior(kin, base, seeds), None
    except ValueError as exc:
        return None, f"incompatible_girdle_model:{exc}"


def _girdle_prior_entry(
    prior: dict[str, tuple[float, float]] | None, reason: str | None
) -> dict[str, Any]:
    """Receipt metadata entry describing whether the girdle prior was applied."""
    if prior is None:
        return {"applied": False, "reason": reason}
    return {
        "applied": True,
        "assumed_protraction_deg": 10.0,
    }


def _refine_address(
    lane: Lane,
    kin: FullBodyMarkerKinematics,
    q: np.ndarray,
    seeds: dict,
    *,
    report: dict[str, Any] | None = None,
) -> Any:
    prior, reason = _girdle_prior_check(kin, q, seeds)
    if report is not None:
        report["girdle_prior"] = _girdle_prior_entry(prior, reason)
    if prior is None:
        _log.warning("Skipping girdle prior: %s", reason)
        return lane.best_address(kin, q)
    return best_address(lane, kin, q, girdle_seeds=seeds)


def _static_girdle_prior(
    kin: FullBodyMarkerKinematics, base: np.ndarray, seeds: dict
) -> dict[str, tuple[float, float]]:
    """Validate named segment frames before any marker placement."""
    indices = [kin.coordinate_order.index(n) for n in address_girdle.COORDINATES]

    def measure(values: address_girdle.Vector) -> address_girdle.Vector:
        pose = base.copy()
        pose[indices] = values
        frames = kin.body_poses(pose, ("Spine", "Hub", "LS", "RS"))
        angles = [
            address_girdle.angles_deg(
                frames["Spine"][0], frames["Hub"][1], frames[side + "S"][1], side
            )
            for side in "LR"
        ]
        return np.radians(angles).ravel()

    return address_girdle.checked_address_prior(measure, seeds)


def static_trial(
    lane: Lane,
    spec_bytes: bytes,
    seeds: dict,
    q_seed: np.ndarray,
    fixed_bodies: Sequence[str] = (),
) -> tuple[dict, Any, FullBodyMarkerKinematics]:
    """Alternating static trial: neutral address fit, placement of every
    marker at that pose (except those on ``fixed_bodies``), and again with
    the placed markers."""
    placed = dict(seeds)
    q = q_seed
    neutral = None
    kin = None
    for weight in ELBOW_PIT_WEIGHTS_NEUTRAL:
        adapter, kin = lane.kinematics(spec_bytes, placed)
        prior, reason = _girdle_prior_check(kin, q, placed)
        if prior is not None:
            girdle: dict | None = placed
            iter_fixed: Sequence[str] = (*fixed_bodies, "LScap", "RScap")
        else:
            _log.warning("Skipping girdle prior in static_trial: %s", reason)
            girdle = None
            iter_fixed = fixed_bodies
        neutral = best_address(
            lane,
            kin,
            q,
            neutral=True,
            pit_weight=weight,
            girdle_seeds=girdle,
        )
        placed = static_offsets(lane, kin, neutral.q, placed, iter_fixed)
        q = neutral.q
    adapter, kin = lane.kinematics(spec_bytes, placed)
    if neutral is None or kin is None:
        raise RuntimeError("Static trial failed to converge")
    return placed, neutral, kin


def fit_closure_from_address(
    lane: Lane,
    kin: FullBodyMarkerKinematics,
    document: dict[str, Any],
    q_start: np.ndarray,
    *,
    girdle_seeds: dict | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit the dual-grip weld at the address: keep both hands on the grip
    point but release the weld's orientation, hold the trail wrist at
    anatomical values, bound the lead wrist to human ranges, fit the markers,
    then rewrite the closure so the weld holds exactly there.
    """
    bounds = dict(lane.bounds) | wrist_bounds()
    locked = {k: float(np.radians(v)) for k, v in TRAIL_WRIST_ADDRESS_DEG.items()}
    club_sole_weight = (
        ADDRESS_CLUB_SOLE_WEIGHT if lane_has_club_markers(lane.labels) else 0.0
    )
    posture_prior: dict[str, tuple[float, float]] | None = None
    girdle_status: dict[str, Any] | None = None
    if girdle_seeds is not None:
        posture_prior, reason = _girdle_prior_check(kin, q_start, girdle_seeds)
        girdle_status = _girdle_prior_entry(posture_prior, reason)
        if posture_prior is None:
            _log.warning(
                "Skipping girdle prior in fit_closure_from_address: %s", reason
            )
    fit = kin.solve_pose(
        lane.points[0],
        lane.valid[0],
        q_start,
        ground=lane.ground,
        prior_weight=PRIOR,
        iterations=150,
        flat_feet=lane.stance[0],
        bounds=bounds,
        locked=locked,
        marker_weights=lane.marker_weights,
        prior_weights=lane.prior_weights,
        axis_targets=lane.pit_targets_for(list(range(STATIC_FRAMES)), ELBOW_PIT_WEIGHT),
        closure_rotation_weight=0.0,
        posture_prior=posture_prior,
        club_sole_weight=club_sole_weight,
        club_sole_clearance_m=getattr(lane, "club_sole_clearance_m", 0.0),
    )
    kin._set(fit.q)
    # LoD: Use delegating property closure_sites
    site_a = kin.closure_sites[0]
    hand_world = (
        kin.data.site_xmat[site_a].reshape(3, 3).copy(),
        kin.data.site_xpos[site_a].copy(),
    )
    club_body = document["closure"]["body_b"]
    club_world = kin.body_poses(fit.q, [club_body])[club_body]
    fitted = fit_closure_placement(document, hand_world, club_world)
    residual = closure_residual(
        hand_world, club_world, fitted["closure"]["placement_b"]
    )
    closure_report: dict[str, Any] = {
        **fitted["closure_fit"],
        "open_chain_marker_rms_m": fit.marker_rms_m,
        "trail_wrist_locked_deg": dict(TRAIL_WRIST_ADDRESS_DEG),
        "residual_at_fit_m_rad": list(residual),
    }
    if girdle_status is not None:
        closure_report["girdle_prior"] = girdle_status
    return fitted, closure_report


def elbow_pit_targets(
    lane: Lane,
    kin: FullBodyMarkerKinematics,
    q: np.ndarray,
    weight: float,
) -> dict[str, tuple[Sequence[float], Sequence[float], float]]:
    """Axis targets pulling upper arms toward address marker pit directions."""
    return lane.pit_targets_for(list(range(STATIC_FRAMES)), weight)


def calibrate_legs(
    lane: Lane,
    spec_bytes: bytes,
    upper: Mapping[str, tuple[str, Sequence[float]]],
    seeds: Mapping[str, tuple[str, Sequence[float]]],
    q_start: np.ndarray,
) -> tuple[dict[str, tuple[str, tuple[float, float, float]]], Any]:
    """Alternating marker calibration of ``seeds`` (others fixed) with stance pins.

    With foot progression on (``lane.feet``), the lateral leg markers keep their
    seed azimuth and the forefoot pair stays square, so hip rotation and foot
    yaw stay observable (``leg_marker_constraints``, #11737).
    """
    from src.shared.python.motion_matching.pipeline.leg_marker_constraints import (
        anatomical_leg_constraint,
    )

    frames = lane.calibration_frames
    calibrated = tuple(seeds)
    cols = [lane.labels.index(m) for m in calibrated]
    leg_capture = TourCapture(
        time_s=lane.times[frames],
        labels=calibrated,
        points_m=lane.points[np.ix_(frames, cols)],
        valid=lane.valid[np.ix_(frames, cols)],
    )
    leg_bodies = {label: body for label, (body, _) in seeds.items()}
    adapter, kin0 = lane.kinematics(spec_bytes, {**upper, **seeds})
    state = {"kin": kin0}

    def pose_fn(q: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return state["kin"].body_poses(q, sorted(set(leg_bodies.values())))

    def ik_fn(
        offsets: dict[str, tuple[str, tuple[float, float, float]]],
        cap: TourCapture,
    ) -> np.ndarray:
        merged = {**upper, **offsets}
        attachments = {
            label: (
                merged[label][0],
                (
                    float(merged[label][1][0]),
                    float(merged[label][1][1]),
                    float(merged[label][1][2]),
                ),
            )
            for label in lane.labels
        }
        if lane.plant is not None:
            state["kin"] = lane.plant.create_ik(attachments)
        else:
            from src.engines.physics_engines.mujoco.python.full_body_ik import (
                FullBodyMarkerKinematics,
            )

            state["kin"] = FullBodyMarkerKinematics(adapter, attachments)
        return lane.trajectory(state["kin"], q_start, frames=frames)[0]

    result = calibrate_constrained_marker_offsets(
        leg_capture,
        leg_bodies,
        pose_fn,
        ik_fn,
        initial_q=q_start,
        iterations=CALIBRATION_ITERATIONS,
        prior=PlacementPrior(
            {label: offset for label, (_, offset) in seeds.items()},
            CALIBRATION_PRIOR_FRAMES,
            None if lane.feet is None else anatomical_leg_constraint(seeds),
        ),
    )
    offsets = {
        label: (
            body,
            (float(offset[0]), float(offset[1]), float(offset[2])),
        )
        for label, (body, offset) in result.offsets.items()
    }
    return offsets, result


@dataclass(frozen=True)
class HipCalibrationOptions:
    """Options governing functional hip calibration and candidate preparation."""

    skip_hip_calibration: bool = False
    anthropometric: tuple[float, float] | None = None
    recalibrate_upper: bool = False
    foot_half_width_m: float | None = None
    torsional_patch_m: float | None = None
    hip_zero_twist: str = DEFAULT_HIP_ZERO_TWIST

    def __post_init__(self) -> None:
        """Reject a zero-twist mode that skipped calibration cannot apply."""
        if self.skip_hip_calibration and self.hip_zero_twist != DEFAULT_HIP_ZERO_TWIST:
            raise ValueError(
                "skip_hip_calibration keeps the input femur frames, so "
                f"hip_zero_twist={self.hip_zero_twist!r} cannot be applied; "
                f"use {DEFAULT_HIP_ZERO_TWIST!r} or calibrate the hips"
            )


def add_hip_zero_twist_argument(parser: argparse.ArgumentParser) -> None:
    """Add ``--hip-zero-twist`` to a parser."""
    parser.add_argument(
        "--hip-zero-twist",
        choices=HIP_ZERO_TWIST_MODES,
        default=DEFAULT_HIP_ZERO_TWIST,
        help=(
            "where hip_rotation = 0 sits (#12042): 'capture' uses the measured "
            "address thigh twist and reproduces the canonical receipts "
            "(default); 'neutral' uses 0/0 so the +-40 deg bound is anatomical"
        ),
    )


def add_knee_flexion_argument(parser: argparse.ArgumentParser) -> None:
    """Add ``--knee-flexion`` (R4, #12684) to a parser."""
    parser.add_argument(
        "--knee-flexion",
        choices=address_knee.MODES,
        default=address_knee.CANONICAL_KNEE_FLEXION,
        help=(
            "address knee flexion (R4, #12684): 'capture' (default) pulls each "
            "knee to the capture's reliable address flexion and to the owner "
            f"prior ({address_knee.KNEE_FLEX_PRIOR_DEG:g} deg) where the markers "
            "cannot measure it; 'prior' uses the owner prior for both knees; "
            "both forbid hyperextension with a hard bound. 'off' keeps the "
            "legacy address. The receipt records each knee's target source."
        ),
    )


def _calibrate_ground_height(
    hip_spec: dict[str, Any], ground_height_m: float
) -> dict[str, Any]:
    """Return ``hip_spec`` with ``contact.ground`` set to the lane's toe calibration.

    The base document ships ``contact.ground.height_m: null`` (defaulted to
    0.0 m downstream), which only matches a capture whose toe-calibrated
    ground height happens to be near zero. Different subjects (different
    stance, marker placement) calibrate to a materially different height, so
    every capture's contact ground is set from its own lane rather than
    relying on that default.
    """
    if "contact" not in hip_spec or "ground" not in hip_spec["contact"]:
        return hip_spec
    hip_spec = dict(hip_spec)
    hip_spec["contact"] = dict(hip_spec["contact"])
    hip_spec["contact"]["ground"] = {
        **hip_spec["contact"]["ground"],
        "height_m": float(ground_height_m),
        "calibrated": True,
    }
    return hip_spec


def prepare_hip_spec(
    lane: Lane,
    base_spec: Mapping[str, Any],
    upper_base: Mapping[str, Any],
    labels: tuple[str, ...],
    upper: Mapping[str, tuple[str, Sequence[float]]],
    alignment_old: Any | None = None,
    options: HipCalibrationOptions | None = None,
) -> tuple[
    dict[str, Any],
    str,
    dict[str, Any],
    dict[str, tuple[str, Sequence[float]]],
    dict[str, tuple[str, Sequence[float]]],
]:
    """Execute functional hip calibration and configure candidate spec.

    Preconditions:
    - ``base_spec`` must contain valid marker attachments.
    - ``labels`` must match capture markers.

    Returns:
    - ``(hip_spec, qualification_note, hip_report, fixed, seeds_all)``
    """
    opts = options or HipCalibrationOptions()
    waist_offsets = pelvis_marker_offsets(base_spec)
    hip_cal = functional_hip_calibration(lane.points, lane.valid, labels, waist_offsets)
    # Foot progression on: remove the lateral-marker tilt from the zero twist
    # (#11737). Off: the legacy plane the canonical receipts were made with.
    measured_twist = hip_rotation_zero(
        lane.points,
        lane.valid,
        labels,
        waist_offsets,
        calibration=hip_cal,
        lateral_marker_offsets_m=(0.0, 0.0) if lane.feet is None else LATERAL_SEEDS_M,
    )
    zero_twist = select_hip_zero_twist(opts.hip_zero_twist, measured_twist)
    if opts.skip_hip_calibration:
        hip_spec = add_toe_spheres(dict(base_spec))
    else:
        if alignment_old is None:
            raise ValueError(
                "alignment_old required when skip_hip_calibration is False"
            )
        hip_spec = add_toe_spheres(
            apply_hip_calibration(
                base_spec, hip_cal, alignment_old, zero_twist_deg=zero_twist
            )
        )
    if opts.foot_half_width_m is not None:
        hip_spec = add_foot_width_spheres(
            hip_spec, opts.foot_half_width_m, opts.torsional_patch_m
        )
    elif opts.torsional_patch_m is not None:
        hip_spec = add_torsional_friction(hip_spec, opts.torsional_patch_m)
    hip_spec = _calibrate_ground_height(hip_spec, lane.ground.height_m)
    unqualified = "unqualified" in str(base_spec.get("upper_body_qualification", ""))
    if opts.anthropometric:
        stature_m, mass_kg = opts.anthropometric
        hip_spec = anthropometric_candidate(
            hip_spec, stature_m=stature_m, mass_kg=mass_kg
        )
        qualification_note = (
            f"anthropometric candidate ({stature_m:.3f} m, {mass_kg:.1f} kg), "
            "unqualified: upper-body lengths, masses and inertias changed"
        )
    elif unqualified:
        qualification_note = str(base_spec.get("upper_body_qualification", ""))
    else:
        validate_full_body_spec(hip_spec, upper_base)
        qualification_note = "qualified upper body with functional hips"

    if opts.recalibrate_upper:
        seeds_all = {**upper, **lane.leg_seeds()}
        fixed = {}
    else:
        seeds_all = lane.leg_seeds()
        fixed = dict(upper)

    hip_report = {
        "spec_sha256": canonical_sha256(hip_spec),
        "centre_r_hip_frame_m": hip_cal.centre_r,
        "centre_l_hip_frame_m": hip_cal.centre_l,
        "radius_r_m": hip_cal.radius_r_m,
        "radius_l_m": hip_cal.radius_l_m,
        "sphere_sd_r_m": hip_cal.residual_sd_r_m,
        "sphere_sd_l_m": hip_cal.residual_sd_l_m,
        "frames": hip_cal.frames,
        "pelvis_axes_in_hip_frame": hip_cal.pelvis_axes,
        "waist_fit_max_residual_m": hip_cal.waist_fit_max_residual_m,
        "hip_zero_twist_deg": zero_twist.to_dict(),
        "hip_zero_twist_mode": opts.hip_zero_twist,
        "hip_zero_twist_measured_deg": measured_twist.to_dict(),
    }
    return hip_spec, qualification_note, hip_report, fixed, seeds_all


def calibrated_address_summary(
    sim: Any,
    kin: FullBodyMarkerKinematics,
    address: Any,
    lane: Lane,
    labels: tuple[str, ...],
    adapter: Any,
    *,
    spec: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Summary of the calibrated address pose, closure, CoM, and angles.

    Preconditions:
    - ``address.q`` must match the degrees of freedom of ``kin``.
    """
    if len(address.q) != len(kin.coordinate_order):
        raise ValueError(
            f"address.q size {len(address.q)} does not match {len(kin.coordinate_order)}"
        )
    from src.shared.python.motion_matching.pipeline.address_club import (
        assert_club_sole_at_ground,
        assert_driver_sole_clearance,
        club_sole_report,
        driver_sole_clearance_band_m,
    )
    from src.shared.python.motion_matching.pipeline.dynamics import (
        com_report,
        segment_rms,
    )
    from src.shared.python.motion_matching.pipeline.reference import marker_errors

    document = spec if spec is not None else getattr(adapter, "specification", None)
    club_sole = (
        club_sole_report(kin, address.q, document, lane.ground)
        if isinstance(document, Mapping)
        else {"available": False, "reason": "no specification for club sole"}
    )
    if club_sole.get("available") and isinstance(document, Mapping):
        band = driver_sole_clearance_band_m(document)
        if band is None:  # irons rest the sole on the ground (#12969)
            assert_club_sole_at_ground(kin, address.q, document, lane.ground)
        else:  # a teed driver hovers inside its band (#16386)
            assert_driver_sole_clearance(kin, address.q, document, lane.ground)
            club_sole["driver_clearance_band_m"] = list(band)

    return {
        "marker_rms_m": address.marker_rms_m,
        "segment_rms_m": segment_rms(
            labels,
            marker_errors(kin, address.q[None, :], lane.points[:1]),
            lane.valid[:1],
        ),
        "closure_error_m": address.closure_error_m,
        "lowest_sphere_height_m": address.lowest_sphere_height_m,
        "support_offset_m": kin.support_offset(address.q, lane.ground),
        "centre_of_mass": com_report(sim, kin, address.q, lane.ground),
        "leg_angles_deg": {
            name: float(np.degrees(address.q[kin.coordinate_order.index(name)]))
            for name in kin.coordinate_order[adapter.upper_body_coordinates :]
        },
        "posture": posture_summary(kin, address.q),
        "club_sole": club_sole,
    }


def record_calibrated_address(
    address_report: dict[str, Any],
    sim: Any,
    kin: FullBodyMarkerKinematics,
    address: Any,
    lane: Lane,
    labels: tuple[str, ...],
    adapter: Any,
    *,
    spec: Mapping[str, Any] | None = None,
) -> None:
    """Record the calibrated-address summary plus foot and knee diagnostics.

    Preconditions:
    - ``address_report`` must be a mutable mapping (it is updated in place).
    - ``address.q`` must match the degrees of freedom of ``kin`` (enforced by
      :func:`calibrated_address_summary`).
    """
    if not isinstance(address_report, dict):
        raise TypeError("address_report must be a dict")
    from src.shared.python.motion_matching.pipeline.address_feet import (
        record_foot_progression,
    )

    address_report["calibrated"] = calibrated_address_summary(
        sim, kin, address, lane, labels, adapter, spec=spec
    )
    record_foot_progression(address_report, kin, address.q, lane.feet)
    address_knee.record_knee_flexion(address_report, kin, address.q, lane.knees)


def knee_targets_from_args(
    lane: Any, spec: Mapping[str, Any], args: argparse.Namespace
) -> address_knee.KneeTargets | None:
    """Address knee targets for the CLI-requested mode (``--knee-flexion``)."""
    return build_knee_targets(lane, spec, address_knee.requested_mode(args))


@dataclass(frozen=True)
class AddressStageInputs:
    """Inputs to solve the initial address pose and optional static trial/closure."""

    lane: Lane
    base_spec: Mapping[str, Any]
    hip_spec: Mapping[str, Any]
    hip_bytes: bytes
    upper: Mapping[str, tuple[str, Sequence[float]]]
    fixed: Mapping[str, tuple[str, Sequence[float]]]
    seeds_all: Mapping[str, tuple[str, Sequence[float]]]
    labels: tuple[str, ...]
    hipcal_path: Path | None = None
    static_seeds: bool = False
    fit_closure: bool = False
    fix_club_markers: bool = False
    log: logging.Logger | None = None


@dataclass(frozen=True)
class AddressStageResult:
    """Result of solving the address pose stage."""

    address: Any
    address_report: dict[str, Any]
    adapter: Any
    kin: FullBodyMarkerKinematics
    fixed: dict[str, tuple[str, Sequence[float]]]
    seeds_all: dict[str, tuple[str, Sequence[float]]]
    hip_spec: dict[str, Any]
    hip_bytes: bytes


def _static_trial_stage(
    inputs: AddressStageInputs,
    fixed: dict[str, tuple[str, Sequence[float]]],
    seeds_all: dict[str, tuple[str, Sequence[float]]],
    q_seed: np.ndarray,
) -> tuple[Any, FullBodyMarkerKinematics, dict, dict, dict[str, Any]]:
    """Static trial of :func:`solve_address_stage`.

    Returns the address with the placed seeds, its kinematics, the placed
    ``fixed`` and ``seeds_all`` markers and the receipt's ``static_trial`` block.
    """
    lane = inputs.lane
    placed, neutral, kin = lane.static_trial(
        inputs.hip_bytes,
        {**fixed, **seeds_all},
        q_seed,
        club_fixed_bodies(inputs.fix_club_markers),
    )
    girdle_report: dict[str, Any] = {}
    address = _refine_address(lane, kin, neutral.q, placed, report=girdle_report)
    report: dict[str, Any] = {
        "frames": STATIC_FRAMES,
        "neutral_fit_rms_m": neutral.marker_rms_m,
        "neutral_posture": posture_summary(kin, neutral.q),
        "marker_rms_m": address.marker_rms_m,
        "posture": posture_summary(kin, address.q),
        **girdle_report,
    }
    held = list(club_fixed_bodies(inputs.fix_club_markers))
    if girdle_report.get("girdle_prior", {}).get("applied"):
        held.extend(("LScap", "RScap"))
    if held:
        report["fixed_marker_bodies"] = held
    if inputs.log:
        inputs.log.info(
            "static trial: neutral fit %.1f mm, address with static seeds %.1f mm",
            neutral.marker_rms_m * 1e3,
            address.marker_rms_m * 1e3,
        )
    return (
        address,
        kin,
        {label: placed[label] for label in fixed},
        {label: placed[label] for label in seeds_all},
        report,
    )


def solve_address_stage(inputs: AddressStageInputs) -> AddressStageResult:
    """Solve the address stage: seed offsets, static trial, and closure fitting.

    Preconditions:
    - ``fit_closure`` and ``fix_club_markers`` require ``static_seeds``.
    """
    if inputs.fit_closure and not inputs.static_seeds:
        raise ValueError("--fit-closure needs --static-seeds")
    if inputs.fix_club_markers and not inputs.static_seeds:
        raise ValueError("--fix-club-markers needs --static-seeds")

    from src.shared.python.motion_matching.pipeline.address_feet import (
        record_foot_progression,
    )
    from src.shared.python.motion_matching.pipeline.dynamics import segment_rms
    from src.shared.python.motion_matching.pipeline.lane import document_seed
    from src.shared.python.motion_matching.pipeline.reference import marker_errors

    lane = inputs.lane
    base_spec = inputs.base_spec
    # A driver is teed at address, so its sole hovers (#16386); irons stay at 0.
    lane.club_sole_clearance_m = driver_sole_clearance_target_m(base_spec)
    hip_spec = dict(inputs.hip_spec)
    hip_bytes = inputs.hip_bytes
    fixed = dict(inputs.fixed)
    seeds_all = dict(inputs.seeds_all)
    labels = inputs.labels
    log = inputs.log

    adapter, kin = lane.kinematics(hip_bytes, {**inputs.upper, **lane.leg_seeds()})
    q_seed = document_seed(dict(base_spec), kin)
    address = lane.best_address(kin, q_seed)
    address_report: dict[str, Any] = {
        "seed_offsets": {
            "marker_rms_m": address.marker_rms_m,
            "segment_rms_m": segment_rms(
                labels,
                marker_errors(kin, address.q[None, :], lane.points[:1]),
                lane.valid[:1],
            ),
        },
        "stance_spheres": lane.stance[0],
    }

    if inputs.static_seeds:
        address, kin, fixed, seeds_all, address_report["static_trial"] = (
            _static_trial_stage(inputs, fixed, seeds_all, q_seed)
        )
        adapter = kin.adapter

    if inputs.fit_closure:
        hip_spec, closure_report = fit_closure_from_address(
            lane,
            kin,
            hip_spec,
            address.q,
            girdle_seeds={**fixed, **seeds_all},
        )
        if inputs.hipcal_path:
            inputs.hipcal_path.write_text(
                json.dumps(hip_spec, indent=2, sort_keys=True) + "\n"
            )
            hip_bytes = inputs.hipcal_path.read_bytes()
        else:
            hip_bytes = json.dumps(hip_spec, sort_keys=True).encode()
        lane.bounds |= wrist_bounds()
        adapter, kin = lane.kinematics(hip_bytes, {**fixed, **seeds_all})
        address = _refine_address(
            lane, kin, address.q, {**fixed, **seeds_all}, report=address_report
        )
        closure_report["address_rms_after_m"] = address.marker_rms_m
        address_report["closure_fit"] = closure_report
        if log:
            log.info(
                "closure fit: weld turned %.1f deg, moved %.1f mm; address %.1f mm with "
                "wrists bounded",
                closure_report["rotation_change_deg"],
                closure_report["translation_change_m"] * 1e3,
                address.marker_rms_m * 1e3,
            )

    record_foot_progression(address_report, kin, address.q, lane.feet)
    address_knee.record_knee_flexion(
        address_report, kin, address.q, getattr(lane, "knees", None)
    )

    return AddressStageResult(
        address=address,
        address_report=address_report,
        adapter=adapter,
        kin=kin,
        fixed=fixed,
        seeds_all=seeds_all,
        hip_spec=hip_spec,
        hip_bytes=hip_bytes,
    )
