"""CLI runner for engine-independent motion-matching ground support pipeline."""

from __future__ import annotations

import argparse
import importlib
from collections.abc import Sequence
from dataclasses import dataclass, replace
import json
import logging
from pathlib import Path
import time
from typing import Any, Literal

import numpy as np

from src.shared.python.contracts import precondition
from src.shared.python.motion_matching import (
    full_body_forward_dynamics as fs,
)
from src.shared.python.motion_matching.club_face_target import (
    FACE_FRAME,
    FACE_ORIENTATION_WEIGHT,
    HEAD_TRIAD_LABELS,
    face_fit_summary,
    model_face_normals,
    observe_capture_face,
)
from src.shared.python.motion_matching.full_body_spec import (
    validate_full_body_spec,
)
from src.shared.python.motion_matching.hip_calibration import (
    pelvis_alignment_from_spec,
)
from src.shared.python.motion_matching.pipeline.address import (
    AddressStageInputs,
    HipCalibrationOptions,
    add_hip_zero_twist_argument,
    add_knee_flexion_argument,
    knee_targets_from_args,
    prepare_hip_spec,
    _refine_address,
    record_calibrated_address,
    solve_address_stage,
)
from src.shared.python.motion_matching.pipeline.address_club import (
    iron_tracking_address,
    seated_iron_spec,
)
from src.shared.python.motion_matching.pipeline.address_feet import (
    CANONICAL_FOOT_PROGRESSION,
    build_foot_targets,
    foot_progression_series,
    model_feet_deg,
    seed_feet,
    split_address_coordinates,
)
from src.shared.python.motion_matching.pipeline.address_feet import (
    MODES as FOOT_PROGRESSION_MODES,
)
from src.shared.python.motion_matching.pipeline.constants import (
    CANDIDATE,
    CAPTURE_NAMES,
    CONSISTENCY_PRIOR,
    DEFAULT_IK_RESTART_POLICY,
    DEFAULT_MJX_ITERATIONS,
    IK_RESTART_POLICIES,
    REFERENCE_CUTOFF_HZ,
    SHOOTING_RELAXATION,
    SPEC,
    TRACKING_CUTOFF_HZ,
    UPPER_SPEC,
    capture_path,
)
from src.shared.python.motion_matching.pipeline.trajectory_optimiser import (
    TRAJECTORY_OPTIMISERS,
    run_trajectory_optimiser,
    validate_trajectory_optimiser,
)
from src.shared.python.motion_matching.pipeline.dynamics import (
    DynamicsReportInputs,
    ShootingFitConfig,
    build_dynamics_report,
    lane_reference_zmp,
    replay,
    replay_sensitivity_block,
    score_reference,
    shooting_fit,
    zmp_filter,
)
from src.shared.python.motion_matching.pipeline.centroidal_filter import (
    centroidal_filter,
)
from src.shared.python.motion_matching.pipeline.finish_feasibility import (
    finish_feasibility_report,
)
from src.shared.python.motion_matching.pipeline.gaze_residual import (
    head_gaze_receipt,
)
from src.shared.python.motion_matching.pipeline.gaze_tracking import (
    NECK_REFERENCES,
    apply_fd_neck,
    fd_head_gaze_report,
    fd_neck_feedback,
)
from src.shared.python.motion_matching.pipeline.lane import (
    Lane,
    add_impulse_ramp_argument,
    add_trajectory_convergence_arguments,
    apply_lane_arguments,
    configure_lane,
    document_seed,
    expand_stance_for_width,
    fitted_grip,
    wrist_bounds,
)
from src.shared.python.motion_matching.pipeline.swing_placement import (
    add_placement_arguments,
    replace_run_markers,
)
from src.shared.python.motion_matching.pipeline.turn_split import (
    DEFAULT_SHOULDER_GIRDLE_WEIGHT,
    DEFAULT_THORAX_WEIGHT,
    add_turn_split_arguments,
    turn_split_active,
    turn_split_report,
)
from src.shared.python.motion_matching.pipeline.receipt import (
    BaseSpecProvenance,
    GroundSupportReceiptInputs,
    build_ground_support_receipt,
    log_pipeline_summary,
)
from src.shared.python.motion_matching.pipeline.reference import (
    IKReportInputs,
    build_ik_report,
    consistency_resolve,
    full_capture_ik,
    marker_errors,
    render_playback,
    smooth_lane,
    smooth_lane_into_receipt,
)
from src.shared.python.motion_matching.pipeline.weld_projection import (
    weld_consistent_track,
)
from src.shared.python.motion_matching.pipeline import bundle_stage
from src.shared.python.motion_matching.pipeline.marker_selection import (
    DEFAULT_LEG_SEED_SOURCE,
    add_marker_selection_argument,
    select_markers,
)
from src.shared.python.motion_matching.pipeline.plant import (
    get_plant,
)
from src.shared.python.motion_matching.segment_scale_search import (
    scaled_offsets,
    search_segment_scales,
)
from src.shared.python.motion_matching.tour_capture_contract import load_tour_capture

logger = logging.getLogger(__name__)


#: Receipt stride of the model toe-out time series (frames).
FOOT_SERIES_STRIDE = 6


def _positive_int(value: str) -> int:
    """Parse a positive integer for ``--mjx-iterations``."""
    try:
        val = int(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"Invalid integer: {value!r}") from e
    if val <= 0:
        raise argparse.ArgumentTypeError(f"--mjx-iterations must be > 0, got {val}")
    return val


def _nonnegative_float(value: str) -> float:
    """Parse a non-negative finite weight."""
    try:
        val = float(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"Invalid number: {value!r}") from e
    if not np.isfinite(val) or val < 0:
        raise argparse.ArgumentTypeError(f"weight must be >= 0, got {val}")
    return val


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the ground support pipeline runner."""
    parser = argparse.ArgumentParser(
        description="Ground-supported full-body pipeline runner with pluggable plant engines."
    )
    parser.add_argument("--out", type=Path, default=Path.cwd())
    parser.add_argument(
        "--replay-sensitivity",
        action="store_true",
        help="replay once more from a seeded 1e-6 offset and record the "
        "divergence growth before and after impact (#13112)",
    )
    parser.add_argument(
        "--replay-sensitivity-epsilon",
        type=_nonnegative_float,
        default=1e-6,
        help="size of the --replay-sensitivity reference offset (m or rad)",
    )
    parser.add_argument(
        "--address-only",
        action="store_true",
        help="stop after the calibrated address and write address_report.json",
    )
    parser.add_argument(
        "--spec",
        type=Path,
        default=SPEC,
        help="full-body document to start from (default: the qualified v2)",
    )
    parser.add_argument(
        "--skip-hip-calibration",
        action="store_true",
        help="keep the document's hip joints (anthropometric geometry places them)",
    )
    parser.add_argument(
        "--anthropometric",
        nargs=2,
        type=float,
        metavar=("STATURE_M", "MASS_KG"),
        help="build the de Leva candidate (unqualified) before calibration",
    )
    parser.add_argument(
        "--recalibrate-upper",
        action="store_true",
        help="calibrate the 25 upper-body offsets too (qualified offsets as prior)",
    )
    parser.add_argument(
        "--gaze-weight",
        type=_nonnegative_float,
        default=0.0,
        help=(
            "soft head-gaze residual weight (eyes on the ball until impact + "
            "0.03 s, then a 0.35 s release to the target line); 0 keeps the "
            "marker-faithful head (default)"
        ),
    )
    parser.add_argument(
        "--fd-neck",
        choices=list(NECK_REFERENCES),
        default="ik",
        help=(
            "neck reference for the forward-dynamics replay (OSV-3 #11729): "
            "ik keeps the marker-driven neck (default); gaze tracks the gaze "
            "schedule (modelled, not measured); gaze-closed also re-solves "
            "the neck target on the simulated torso during the replay"
        ),
    )
    parser.add_argument(
        "--capture",
        choices=list(CAPTURE_NAMES),
        default="driver",
        help="which canonical tour-average capture to match",
    )
    parser.add_argument(
        "--fit-closure",
        action="store_true",
        help="fit two-hand closure weld from address (needs --static-seeds)",
    )
    parser.add_argument(
        "--bound-wrists",
        action="store_true",
        help="impose human wrist/forearm ranges in IK without fitted grip rotation",
    )
    parser.add_argument(
        "--free-wrists",
        action="store_true",
        help="leave wrists/forearms unbounded even with fitted grip rotation",
    )
    parser.add_argument(
        "--shooting-fit",
        "--pelvis-ilc-passes",
        type=int,
        default=0,
        metavar="N",
        dest="shooting_fit",
        help=(
            "pelvis iterative-learning correction on the tracked reference (FB-5): "
            "N replay/IK passes that nudge the pelvis command against measured drift; "
            "not a multiple-shooting BVP integrator"
        ),
    )
    parser.add_argument(
        "--shooting-gain",
        type=float,
        default=SHOOTING_RELAXATION,
        help="iterative-learning gain on pelvis command per shooting pass",
    )
    parser.add_argument(
        "--root-yaw-weight",
        type=_nonnegative_float,
        default=0.0,
        help="root-yaw target tracking weight for contact-aware shooting fit (#11672)",
    )
    parser.add_argument(
        "--zmp-filter",
        action="store_true",
        help="dynamics-filter reference to keep ZMP inside support polygon",
    )
    parser.add_argument(
        "--centroidal-filter",
        action="store_true",
        help="centroidal feasibility filter v2: full ZMP, vertical force and "
        "friction cone over the finish (runs after --zmp-filter)",
    )
    parser.add_argument(
        "--foot-half-width-m",
        type=float,
        default=None,
        help="add lateral heel/forefoot contact spheres at +/- this distance so "
        "the foot is a sole, not a centre line (#11671)",
    )
    parser.add_argument(
        "--torsional-patch-m",
        type=float,
        default=None,
        help="torsional (spin) friction patch radius applied at every loaded "
        "contact sphere (#11671)",
    )
    parser.add_argument(
        "--static-seeds",
        action="store_true",
        help="place every marker from a neutral-spine static trial",
    )
    parser.add_argument(
        "--fix-club-markers",
        action="store_true",
        help="keep the club cluster at the document's per-club offsets in the "
        "static trial (needs --static-seeds; #12221)",
    )
    parser.add_argument(
        "--engine",
        default="mujoco",
        help="plant physics engine (mujoco, drake, pinocchio)",
    )
    parser.add_argument(
        "--backend",
        choices=["mujoco", "pink"],
        default="mujoco",
        help="kinematic tracking backend engine (mujoco or pink)",
    )
    parser.add_argument(
        "--pink-step-mode",
        choices=["physical", "projection"],
        default="physical",
        help="integration step mode for Pink solver",
    )
    parser.add_argument(
        "--pink-solver",
        default="quadprog",
        help="QP solver backend for Pink",
    )
    parser.add_argument(
        "--pink-limit-policy",
        choices=["enforce", "ignore"],
        default="enforce",
        help="joint limit policy for Pink solver",
    )
    parser.add_argument(
        "--ik-backend",
        choices=["lm", "mujoco-minimize"],
        default="lm",
        help="MuJoCo marker IK backend (lm or mujoco-minimize)",
    )
    parser.add_argument(
        "--tracking",
        choices=["kkt", "mj-inverse", "wrench-qp"],
        default="kkt",
        help="computed-torque tracking backend (kkt, mj-inverse, or the opt-in "
        "contact-wrench QP wrench-qp, #11670)",
    )
    parser.add_argument(
        "--trajectory-optimiser",
        choices=sorted(TRAJECTORY_OPTIMISERS),
        default="none",
        help="trajectory optimisation backend (none, mjx-knots)",
    )
    parser.add_argument(
        "--mjx-iterations",
        type=_positive_int,
        default=DEFAULT_MJX_ITERATIONS,
        help="number of Adam iterations for MJX knot optimisation (default: 40)",
    )
    parser.add_argument(
        "--mjx-method",
        choices=["adam", "lbfgs"],
        default="adam",
        help="optimisation algorithm for MJX knot optimisation (adam or lbfgs)",
    )
    parser.add_argument(
        "--neural-mode",
        choices=["classical", "preview", "verified"],
        default="classical",
        help="neural-assisted matching mode (classical, preview, verified)",
    )
    parser.add_argument(
        "--neural-model",
        default=None,
        help="neural model identity from qualified roster (e.g. driven_double_pendulum)",
    )
    parser.add_argument(
        "--no-neural-fallback",
        action="store_true",
        help="disable classical fallback when neural proposal is rejected or unavailable",
    )
    parser.add_argument(
        "--neural-checkpoint",
        type=Path,
        default=None,
        help="optional explicit path to qualified neural model checkpoint",
    )
    parser.add_argument(
        "--foot-progression",
        choices=FOOT_PROGRESSION_MODES,
        default=CANONICAL_FOOT_PROGRESSION,
        help=(
            "address foot toe-out (OSV-4, #11730): 'style' (default, R3 #12683) "
            "turns the trail foot out to the owner's style target and keeps the "
            "lead foot on the capture; 'capture' sets each foot to the capture's "
            "measured toe-out (flagged 20 deg default where the markers are "
            "unreliable); 'default' forces 20 deg per foot; 'off' keeps the "
            "legacy multi-start result. Also squares the forefoot marker seeds "
            "and records model vs target angles and each target's source in "
            "the receipt."
        ),
    )
    parser.add_argument(
        "--face-weight",
        type=float,
        default=FACE_ORIENTATION_WEIGHT,
        help=(
            "weight of the club-face orientation residual (OSV-10, #11759): the "
            "IK pulls the rendered face normal onto the one the capture head "
            "triad implies; 0 restores the marker-only fit"
        ),
    )
    parser.add_argument(
        "--ik-restart-policy",
        choices=IK_RESTART_POLICIES,
        default=DEFAULT_IK_RESTART_POLICY,
        help=(
            "trajectory IK restarts (#12042): 'free' jittered restarts, "
            "'continuous' restarts that keep the prior on the previous frame "
            "and reject a joint step above the peak joint speed, 'anchored' "
            "restarts that only keep the prior on the previous frame, 'off'"
        ),
    )
    parser.add_argument(
        "--ik-posture-prior-weight",
        type=_nonnegative_float,
        default=0.0,
        help=(
            "weight of a weak prior pulling the toes and shoulder/forearm axial "
            "rotation toward the address pose in the trajectory IK (#12042); "
            "0 disables it (default)"
        ),
    )
    add_turn_split_arguments(parser)
    add_trajectory_convergence_arguments(parser)
    add_impulse_ramp_argument(parser)
    add_placement_arguments(parser)
    add_hip_zero_twist_argument(parser)
    add_knee_flexion_argument(parser)
    add_marker_selection_argument(parser)
    bundle_stage.add_bundle_arguments(parser)
    return parser


def _attach_face_report(
    ik_report: dict[str, Any],
    lane: Lane,
    cal_res: Any,
    q_pair: tuple[np.ndarray, np.ndarray],
    weight: float,
) -> None:
    """Add the face residual's receipt block when the residual was active,
    and the impact split (GCV-20) always."""
    ik_report["impact_split"] = lane.impact_split_report()
    if lane.face_observability is not None:
        ik_report["face_observability"] = lane.face_observability.to_receipt()
    if lane.face_targets is not None:
        ik_report["face_orientation"] = _face_orientation_report(
            lane, cal_res, *q_pair, weight
        )
    elif weight > 0 and lane.face_unavailable_reason:
        ik_report["face_orientation"] = {
            "weight": weight,
            "frame": FACE_FRAME,
            "triad": list(HEAD_TRIAD_LABELS),
            "targeted_frames": 0,
            "available": False,
            "reason": lane.face_unavailable_reason,
        }


def _face_orientation_report(
    lane: Lane, cal_res: Any, q_ik: np.ndarray, q_ref: np.ndarray, weight: float
) -> dict[str, Any]:
    """Receipt block of the face residual: weight and model-vs-capture fit."""
    report: dict[str, Any] = {
        "weight": weight,
        "frame": FACE_FRAME,
        "triad": list(HEAD_TRIAD_LABELS),
        "targeted_frames": sum(t is not None for t in lane.face_targets or ()),
    }
    if not hasattr(cal_res.kin, "body_poses"):
        report["reason"] = "IK provider has no body_poses; fit not measured"
        return report
    capture, _ = observe_capture_face(
        lane.points, lane.valid, lane.labels, cal_res.attachments, cal_res.scaled_spec
    )
    for name, q in (("ik", q_ik), ("reference", q_ref)):
        model = model_face_normals(cal_res.kin, q, cal_res.scaled_spec)
        report[name] = face_fit_summary(model, capture)
    return report


@dataclass(frozen=True)
class PipelineContext:
    """Working context and configuration for pipeline stages."""

    args: argparse.Namespace
    out_dir: Path
    c3d_path: Path
    engine: str
    log: logging.Logger
    t_start: float
    neural_receipt: dict[str, Any] | None = None


def _init_pipeline(args: argparse.Namespace) -> PipelineContext:
    """Validate backend availability and initialize directories and logging."""
    if args.backend == "pink":
        from src.shared.python.motion_matching.pipeline.lane import (
            probe_pink_capability,
        )

        available, diag = probe_pink_capability()
        if not available:
            raise RuntimeError(
                f"Pink backend requested but not available: {diag['reason']}"
            )
    if args.backend == "pink" and getattr(args, "ik_backend", "lm") != "lm":
        raise RuntimeError(
            "Pink backend cannot be combined with --ik-backend mujoco-minimize"
        )
    if args.backend == "pink" and getattr(args, "tracking", "kkt") != "kkt":
        raise RuntimeError("Pink backend cannot be combined with --tracking mj-inverse")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return PipelineContext(
        args=args,
        out_dir=out_dir,
        c3d_path=capture_path(args.capture),
        engine=getattr(args, "engine", "mujoco"),
        log=logging.getLogger("ground_support"),
        t_start=time.perf_counter(),
    )


@dataclass(frozen=True)
class _CalibrateAndScaleResult:
    scaled_spec: dict[str, Any]
    spec_bytes: bytes
    address_report: dict[str, Any]
    adapter: Any
    kin: Any
    sim: Any
    address2: Any
    attachments: Any
    offsets: Any
    calibration: Any
    calibration2: Any
    hip_report: dict[str, Any]
    qualification_note: str


def _validate_scaled_spec(
    args: argparse.Namespace,
    base_spec: dict[str, Any],
    scaled_spec: dict[str, Any],
    upper_base: dict[str, Any],
) -> None:
    """Validate a scaled spec unless the run is anthropometric or already unqualified."""
    if not args.anthropometric and "unqualified" not in str(
        base_spec.get("upper_body_qualification", "")
    ):
        validate_full_body_spec(scaled_spec, upper_base)


def _pin_width_spheres(args: Any, lane: Lane, hip_spec: dict[str, Any]) -> None:
    """Pin lateral foot spheres in the IK stance when a foot width is set."""
    if getattr(args, "foot_half_width_m", None) is not None:
        lane.stance = expand_stance_for_width(
            lane.stance, [s["name"] for s in hip_spec["contact"]["spheres"]]
        )


def _calibrate_and_scale(
    ctx: PipelineContext,
    lane: Lane,
    base_spec: dict[str, Any],
    upper_base: dict[str, Any],
    upper: dict[str, tuple[str, tuple[float, float, float]]],
    labels: tuple[str, ...],
) -> _CalibrateAndScaleResult:
    """Execute hip calibration, address solve, segment scale search, and leg calibration."""
    args = ctx.args
    log = ctx.log
    hipcal_path = ctx.out_dir / "full_body_spec_hipcal.json"
    scaled_path = ctx.out_dir / "full_body_spec_hipcal_scaled.json"

    # The alignment of the spec being rewritten, never another spec's build
    # receipt: a foreign alignment rotates both hips (#12109).
    alignment_old = (
        pelvis_alignment_from_spec(base_spec) if not args.skip_hip_calibration else None
    )
    hip_spec, qualification_note, hip_report, fixed, seeds_all = prepare_hip_spec(
        lane,
        base_spec,
        upper_base,
        labels,
        upper,
        alignment_old,
        options=HipCalibrationOptions(
            skip_hip_calibration=args.skip_hip_calibration,
            anthropometric=tuple(args.anthropometric) if args.anthropometric else None,
            recalibrate_upper=args.recalibrate_upper,
            foot_half_width_m=getattr(args, "foot_half_width_m", None),
            torsional_patch_m=getattr(args, "torsional_patch_m", None),
            hip_zero_twist=getattr(args, "hip_zero_twist", "capture"),
        ),
    )
    hipcal_path.write_text(
        json.dumps(hip_spec, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    hip_bytes = hipcal_path.read_bytes()
    _pin_width_spheres(args, lane, hip_spec)
    lane.plant = get_plant(ctx.engine, hip_spec)

    stage2 = solve_address_stage(
        AddressStageInputs(
            lane=lane,
            base_spec=base_spec,
            hip_spec=hip_spec,
            hip_bytes=hip_bytes,
            upper=upper,
            fixed=fixed,
            seeds_all=seeds_all,
            labels=labels,
            hipcal_path=hipcal_path,
            static_seeds=args.static_seeds,
            fit_closure=args.fit_closure,
            fix_club_markers=args.fix_club_markers,
            log=log,
        )
    )
    address, address_report = stage2.address, stage2.address_report
    fixed, seeds_all, hip_spec = stage2.fixed, stage2.seeds_all, stage2.hip_spec

    offsets, calibration = lane.calibrate_legs(hip_bytes, fixed, seeds_all, address.q)
    scaled_spec, femur_scale, tibia_scale, scale_table = search_segment_scales(
        lane, hip_spec, fixed, offsets, address.q, log=log
    )
    _validate_scaled_spec(args, base_spec, scaled_spec, upper_base)
    scaled_path.write_text(
        json.dumps(scaled_spec, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    spec_bytes = scaled_path.read_bytes()
    lane.plant = get_plant(ctx.engine, scaled_spec)
    offsets, calibration2 = lane.calibrate_legs(
        spec_bytes, fixed, scaled_offsets(offsets, femur_scale, tibia_scale), address.q
    )
    attachments = {**fixed, **offsets}
    adapter, kin = lane.kinematics(
        spec_bytes, attachments, ik_backend=getattr(args, "ik_backend", "lm")
    )
    sim = fs.FullBodySimulator(adapter)
    address2 = _refine_address(lane, kin, address.q, attachments, report=address_report)
    record_calibrated_address(
        address_report, sim, kin, address2, lane, labels, adapter, spec=scaled_spec
    )
    return _CalibrateAndScaleResult(
        scaled_spec,
        spec_bytes,
        address_report,
        adapter,
        kin,
        sim,
        address2,
        attachments,
        offsets,
        calibration,
        calibration2,
        hip_report,
        qualification_note,
    )


class _PinkFrameFit:
    def __init__(self, closure_error_m: float, marker_rms_m: float) -> None:
        """Record one Pink frame's closure error and marker RMS."""
        self.closure_error_m = float(closure_error_m)
        self.marker_rms_m = float(marker_rms_m)


def _solve_pink_ik(
    ctx: PipelineContext,
    lane: Lane,
    kin: Any,
    scaled_spec: dict[str, Any],
    labels: tuple[str, ...],
    initial_q: np.ndarray,
) -> tuple[
    np.ndarray, np.ndarray, list[Any], list[Any], np.ndarray, np.ndarray, dict[str, Any]
]:
    """Solve kinematic trajectory using Pink constrained IK."""
    from src.engines.physics_engines.pinocchio.python.pink_trajectory import (
        PinkTrajectoryService,
    )
    from src.shared.python.motion_matching.constrained_ik import (
        IKOptions,
        IKTrajectoryRequest,
    )

    args = ctx.args
    pink_service = PinkTrajectoryService(scaled_spec)
    time_s = np.asarray(lane.times, dtype=np.float64)
    points = np.asarray(lane.points, dtype=np.float64)
    valid = np.asarray(lane.valid, dtype=bool)

    solve_req = IKTrajectoryRequest(
        initial_q=initial_q,
        time_s=time_s,
        marker_targets=points,
        validity_mask=valid,
        labels=labels,
        model_name=str(scaled_spec.get("name", "golf_humanoid")),
        posture_target=initial_q,
    )
    ik_opts = IKOptions(
        step_mode=args.pink_step_mode,
        solver=args.pink_solver,
        limit_policy=args.pink_limit_policy,
    )
    pink_result = pink_service.solve_trajectory(solve_req, ik_opts)
    q_ik = pink_result.configurations
    errors = marker_errors(kin, q_ik, lane.points)

    fits = [
        _PinkFrameFit(
            closure_error_m=(
                float(r.weld_translation_error_m)
                if np.isfinite(r.weld_translation_error_m)
                else 0.0
            ),
            marker_rms_m=(
                float(np.mean(list(r.marker_errors_m.values())))
                if r.marker_errors_m
                and all(np.isfinite(list(r.marker_errors_m.values())))
                else 0.0
            ),
        )
        for r in pink_result.frame_residuals
    ]
    q_smooth = smooth_lane(q_ik, lane, REFERENCE_CUTOFF_HZ)
    audit_result = pink_service.audit_trajectory(q_smooth, solve_req, ik_opts)
    all_converged = bool(pink_result.passed)
    rate_limits_respected = bool(
        all(len(a.exceeded_joints) == 0 for a in audit_result.rate_audits)
    )
    max_ratio = float(
        max((a.max_velocity_ratio for a in audit_result.rate_audits), default=0.0)
    )
    is_qualified = bool(all_converged and audit_result.passed and rate_limits_respected)

    closure_residual_m = float(
        max(
            (
                float(r.weld_translation_error_m)
                for r in pink_result.frame_residuals
                if np.isfinite(r.weld_translation_error_m)
            ),
            default=float("nan"),
        )
    )
    if not np.isfinite(closure_residual_m):
        closure_residual_m = float("inf")
    closure_budget_m = 1.0e-4
    if is_qualified and closure_residual_m > closure_budget_m:
        is_qualified = False
    constrained_ik_dict = {
        "backend_name": "pink",
        "solver": args.pink_solver,
        "model_name": str(scaled_spec.get("name", "golf_humanoid")),
        "capture_name": args.capture,
        "step_mode": args.pink_step_mode,
        "limit_policy": args.pink_limit_policy,
        "task_policy": "dual_grip_hard_equality",
        "time_semantics": (
            "strict_physical_elapsed_dt"
            if args.pink_step_mode == "physical"
            else "uniform_fixed_dt"
        ),
        "frame_count": int(lane.frames),
        "frame_success_count": int(np.sum(pink_result.frame_success)),
        "all_frames_converged": all_converged,
        "first_failed_frame": pink_result.first_failed_frame,
        "per_frame_status": [bool(x) for x in pink_result.frame_success],
        "max_velocity_ratio": max_ratio,
        "closure_residual_m": closure_residual_m,
        "closure_residual_budget_m": closure_budget_m,
        "is_qualified": is_qualified,
        "qualification_state": "qualified" if is_qualified else "disqualified",
    }
    q_ref = q_smooth
    ref_fits = [
        _PinkFrameFit(
            closure_error_m=(
                float(r.weld_translation_error_m)
                if np.isfinite(r.weld_translation_error_m)
                else 0.0
            ),
            marker_rms_m=(
                float(np.mean(list(r.marker_errors_m.values())))
                if r.marker_errors_m
                and all(np.isfinite(list(r.marker_errors_m.values())))
                else 0.0
            ),
        )
        for r in audit_result.frame_residuals
    ]
    ref_errors = marker_errors(kin, q_ref, lane.points)
    return q_ik, q_ref, fits, ref_fits, errors, ref_errors, constrained_ik_dict


def _solve_trajectory_ik(
    ctx: PipelineContext,
    lane: Lane,
    kin: Any,
    scaled_spec: dict[str, Any],
    labels: tuple[str, ...],
    initial_q: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[Any],
    list[Any],
    np.ndarray,
    np.ndarray,
    dict[str, Any] | None,
]:
    """Solve full capture IK trajectory via selected kinematic backend."""
    if ctx.args.backend == "pink":
        return _solve_pink_ik(ctx, lane, kin, scaled_spec, labels, initial_q)
    q_ik, fits = full_capture_ik(lane, kin, initial_q)
    errors = marker_errors(kin, q_ik, lane.points)
    q_smooth = smooth_lane(q_ik, lane, REFERENCE_CUTOFF_HZ)
    q_ref, ref_fits = consistency_resolve(
        lane, kin, q_smooth, prior_weight=CONSISTENCY_PRIOR, iterations=30
    )
    ref_errors = marker_errors(kin, q_ref, lane.points)
    return q_ik, q_ref, fits, ref_fits, errors, ref_errors, None


def _targets_and_solve(
    ctx: PipelineContext,
    lane: Lane,
    cal_res: _CalibrateAndScaleResult,
    labels: tuple[str, ...],
) -> tuple[Any, ...]:
    """Set the club and turn targets from the attachments, then solve the swing."""
    args = ctx.args
    lane.set_club_targets(cal_res.attachments, cal_res.scaled_spec, args.face_weight)
    lane.set_turn_split(
        cal_res.attachments,
        getattr(args, "thorax_weight", DEFAULT_THORAX_WEIGHT),
        getattr(args, "shoulder_girdle_weight", DEFAULT_SHOULDER_GIRDLE_WEIGHT),
    )
    return _solve_trajectory_ik(
        ctx, lane, cal_res.kin, cal_res.scaled_spec, labels, cal_res.address2.q
    )


def _save_dynamics_record(
    out_dir: Path,
    record: Any,
    sim_errors: np.ndarray,
    lane: Lane,
    q_track: np.ndarray,
) -> None:
    """Write ``dynamics_record.npz``.

    The NPZ also keeps the tracked reference (``q_track`` on ``track_time_s``)
    so same-input bundles can be rebuilt from a run directory (#11607).
    """
    np.savez(
        out_dir / "dynamics_record.npz",
        time_s=record.time_s,
        q=record.q,
        v=record.v,
        tau=record.tau,
        normal_force_n=record.normal_force_n,
        weight_fraction=record.weight_fraction,
        cop_m=record.centre_of_pressure_m,
        inside=record.inside_support_polygon,
        lowest_sphere_height_m=record.lowest_sphere_height_m,
        sim_errors_m=sim_errors,
        q_track=q_track,
        track_time_s=lane.times,
    )


def _render_backend_errors() -> tuple[type[BaseException], ...]:
    """Exception types that mean "no usable OpenGL/render backend".

    ``mujoco.FatalError`` is what ``mujoco.Renderer`` raises on a headless host
    without a GL platform library (#12855). ``ImportError`` covers a missing
    optional renderer dependency.
    """
    errors: list[type[BaseException]] = [ImportError]
    try:
        # Resolved by name: shared motion matching must not import mujoco
        # statically (engine-neutral import-graph gate).
        mujoco = importlib.import_module("mujoco")
        errors.append(mujoco.FatalError)
    except (ImportError, AttributeError):
        pass
    return tuple(errors)


def _render_playbacks(
    out_dir: Path,
    cal_res: _CalibrateAndScaleResult,
    kin: Any,
    lane: Lane,
    q_ref: np.ndarray,
    sim_q: np.ndarray,
) -> str | None:
    """Render IK and tracking playback GIFs (best-effort diagnostics).

    The playback looks at the capture's first-frame marker centroid and runs
    at the capture's own rate. GIFs are diagnostics, not the match result, so
    a missing OpenGL context (headless host, #12855) skips rendering instead of
    aborting the pipeline. Only render-backend errors are caught.

    Returns:
        ``None`` when both GIFs were rendered, otherwise the skip reason.
    """
    lookat = np.nanmean(lane.points[0], axis=0)
    names = tuple(kin.coordinate_order)
    try:
        for q, name in ((q_ref, "ik_playback.gif"), (sim_q, "tracking_playback.gif")):
            render_playback(
                cal_res.spec_bytes,
                names,
                q,
                lookat,
                out_dir / name,
                rate_hz=lane.rate_hz,
            )
    except _render_backend_errors() as exc:
        reason = f"{type(exc).__name__}: {exc}"
        logger.warning(
            "playback GIFs skipped: no usable OpenGL context "
            "(set MUJOCO_GL=egl|osmesa or run under xvfb-run): %s",
            reason,
        )
        return reason
    return None


def _write_receipt(out_dir: Path, receipt: dict[str, Any]) -> None:
    """Write the pipeline receipt as JSON."""
    (out_dir / "receipt.json").write_text(
        json.dumps(receipt, indent=2, default=float) + "\n", encoding="utf-8"
    )


def _attach_turn_block(
    receipt: dict[str, Any],
    ctx: PipelineContext,
    lane: Lane,
    kin: Any,
    q_ref: np.ndarray,
    cal_res: _CalibrateAndScaleResult,
    ik_report: dict[str, Any],
) -> None:
    """Record shoulder/trunk/pelvis turn (markers vs model FK) on ``receipt``.

    Model lines use the shared spec forward kinematics with the receipt's
    calibrated attachments (hip centres, shoulder centres, thorax markers).
    Descriptive only (issue #12042); a failure to evaluate is recorded, not raised.
    """
    from src.shared.python.motion_matching.tour_capture_contract import (  # noqa: PLC0415
        load_tour_capture,
    )
    from src.shared.python.motion_matching.turn_receipt import (  # noqa: PLC0415
        attach_turn_block,
    )
    from src.shared.python.swing_comparison.turn import (  # noqa: PLC0415
        spec_model_points,
        unavailable_turn_block,
    )

    try:
        spec = json.loads(cal_res.spec_bytes.decode("utf-8"))
        offsets = {
            label: (att["body"], att["offset_m"])
            for label, att in ik_report.get("attachments_m", {}).items()
        }
        points = spec_model_points(
            spec,
            q_ref,
            coordinate_names=tuple(kin.coordinate_order),
            marker_offsets=offsets or None,
        )
        capture = load_tour_capture(ctx.c3d_path)
    except (KeyError, ValueError, TypeError, OSError) as exc:
        ctx.log.warning("turn block inputs unavailable: %s", exc)
        receipt["turn"] = unavailable_turn_block(f"inputs_failed: {exc!r}")
        return
    attach_turn_block(
        receipt,
        capture,
        model_time_s=lane.times,
        model_points=points,
        model_source="mujoco_ik_reference_spec_fk",
    )


def _settle_neural_receipt(
    receipt: dict[str, Any], proposal: dict[str, Any] | None
) -> None:
    """Record what actually seeded the run in the receipt's ``neural`` block."""
    from src.tools.motion_matching.neural_cli import reconcile_neural_receipt

    block = receipt.get("neural")
    if isinstance(block, dict):
        reconcile_neural_receipt(block, proposal)
    elif proposal is not None:
        receipt["neural"] = {"proposal": proposal}


def _apply_trajectory_optimiser(
    args: argparse.Namespace,
    out_dir: Path,
    receipt: dict[str, Any],
    *,
    lane: Lane,
    kin: Any,
    sim: Any,
) -> None:
    """Run the selected trajectory optimiser and record its summary in ``receipt``.

    An optimised reference is rescored through the shared ``sim`` so its
    numbers are comparable with the unoptimised and shooting runs; a stage
    that reports success without writing the reference is an error. The
    receipt's ``neural`` block is settled to the proposal outcome, so it
    never claims a preview that did not seed the run (and strict preview
    fails closed when no proposal was applied).
    """
    trajectory_optimiser = validate_trajectory_optimiser(
        getattr(args, "trajectory_optimiser", "none")
    )
    if trajectory_optimiser == "none":
        _settle_neural_receipt(receipt, None)
        return
    # The MJX exporter reads receipt.json, so write it once before the stage;
    # the caller writes it again with the stage summary.
    _write_receipt(out_dir, receipt)
    raw_method = getattr(args, "mjx_method", "adam")
    method: Literal["adam", "lbfgs"] = "lbfgs" if raw_method == "lbfgs" else "adam"
    neural_mode = getattr(args, "neural_mode", "classical")
    allow_fallback = not bool(getattr(args, "no_neural_fallback", False))
    proposal_initializer = None
    checkpoint = getattr(args, "neural_checkpoint", None)
    if neural_mode == "preview" and checkpoint is not None:
        from src.shared.python.motion_matching.inverse.ood_rejection import (
            try_load_regressor_initializer,
        )
        from src.shared.python.motion_matching.proposal_initializer import (
            UnavailableProposalInitializer,
        )

        loaded, error = try_load_regressor_initializer(checkpoint)
        proposal_initializer = loaded or UnavailableProposalInitializer(
            error or "invalid regressor checkpoint"
        )
    opt_summary = run_trajectory_optimiser(
        trajectory_optimiser,
        out_dir,
        iterations=getattr(args, "mjx_iterations", DEFAULT_MJX_ITERATIONS),
        method=method,
        neural_mode=neural_mode,
        allow_fallback=allow_fallback,
        proposal_initializer=proposal_initializer,
    )
    if opt_summary is not None:
        npz_path = out_dir / "mjx_optimised_reference.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"optimiser wrote no reference: {npz_path}")
        q_opt = np.load(npz_path)["q"]
        opt_summary["shared_simulator_replay"] = score_reference(
            lane, kin, sim, q_opt, tracking_backend=getattr(args, "tracking", "kkt")
        )
        receipt["trajectory_optimiser"] = opt_summary
        _settle_neural_receipt(receipt, opt_summary.get("neural_proposal"))


def _feasibility_filters(
    args: argparse.Namespace,
    context: tuple[Lane, Any, Any, logging.Logger],
    q_track: np.ndarray,
    zmp: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    """Run the optional cart-table and centroidal feasibility filters in order."""
    lane, kin, sim, log = context
    zmp_report: dict[str, Any] | None = None
    centroidal_report: dict[str, Any] | None = None
    if args.zmp_filter:
        q_track, zmp, zmp_report = zmp_filter(lane, kin, sim, q_track, zmp, log)
    if getattr(args, "centroidal_filter", False):
        q_track, zmp, centroidal_report = centroidal_filter(
            lane, kin, sim, q_track, zmp, log
        )
    return q_track, zmp, zmp_report, centroidal_report


def _maybe_shooting_fit(
    args: argparse.Namespace,
    context: tuple[Lane, Any, Any, logging.Logger],
    q_track: np.ndarray,
    q_ref: np.ndarray,
    zmp: dict[str, Any],
    tracking: str,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any] | None]:
    """Run the optional multiple-shooting refit stage."""
    lane, kin, sim, log = context
    shooting_report: dict[str, Any] | None = None
    if args.shooting_fit > 0:
        q_track, zmp, shooting_report = shooting_fit(
            lane,
            kin,
            sim,
            q_track,
            q_ref,
            log,
            ShootingFitConfig(
                iterations=args.shooting_fit,
                gain=args.shooting_gain,
                tracking_backend=tracking,
                root_yaw_weight=getattr(args, "root_yaw_weight", 0.0),
            ),
        )
    return q_track, zmp, shooting_report


@dataclass(frozen=True)
class _FinalizeInputs:
    """Artifacts, kinematic solutions and replay states to finalize the receipt."""

    ik_report: dict[str, Any]
    cal_res: _CalibrateAndScaleResult
    weld_report: dict[str, Any]
    q_ref: np.ndarray
    q_track: np.ndarray | None = None
    sim_q: np.ndarray | None = None
    neck_solve: Any = None
    fd_neck: str = "ik"
    neck_feedback: Any = None


def _finalize_receipt(
    ctx: PipelineContext,
    receipt: dict[str, Any],
    context: tuple[Lane, Any, Any, logging.Logger],
    inputs: _FinalizeInputs,
) -> None:
    """Attach engine/gaze/weld metadata, run the optimiser stage and persist
    the receipt."""
    lane, kin, sim, log = context
    receipt["engine"] = ctx.engine
    receipt["head_gaze"] = head_gaze_receipt(lane, kin, inputs.q_ref)
    if (
        "dynamics" in receipt
        and inputs.q_track is not None
        and inputs.sim_q is not None
    ):
        receipt["dynamics"]["head_gaze"] = fd_head_gaze_report(
            lane,
            kin,
            inputs.q_ref,
            inputs.q_track,
            inputs.sim_q,
            inputs.neck_solve,
            inputs.fd_neck,
            feedback=inputs.neck_feedback,
        )
    receipt["tracking_weld_projection"] = inputs.weld_report
    _attach_turn_block(
        receipt, ctx, lane, kin, inputs.q_ref, inputs.cal_res, inputs.ik_report
    )
    _apply_trajectory_optimiser(
        ctx.args, ctx.out_dir, receipt, lane=lane, kin=kin, sim=sim
    )
    _write_receipt(ctx.out_dir, receipt)
    log_pipeline_summary(
        log,
        receipt,
        inputs.ik_report,
        inputs.cal_res.calibration,
        inputs.cal_res.calibration2,
    )


def _fd_neck(
    args: Any, lane: Lane, kin: Any, q_ref: np.ndarray, q_track: np.ndarray
) -> tuple[str, np.ndarray, Any, Any]:
    """(mode, q_track, neck solve, closed-loop hook) for ``--fd-neck``."""
    mode = getattr(args, "fd_neck", "ik")
    q_track, solve = apply_fd_neck(mode, lane, kin, q_ref, q_track)
    return mode, q_track, solve, fd_neck_feedback(mode, lane, kin, q_ref)


def _ground_support_receipt(
    ctx: PipelineContext,
    cal_res: _CalibrateAndScaleResult,
    spec: tuple[dict[str, Any], BaseSpecProvenance | None],
    lane: Lane,
    kin: Any,
    q_ref: np.ndarray,
    ik_report: dict[str, Any],
    dynamics_report: dict[str, Any],
) -> dict[str, Any]:
    """Assemble the ground-support receipt from the run's provenance and reports.

    ``spec`` is the (possibly foot-seeded) base spec and the provenance of
    the committed document it came from (#12820).
    """
    args = ctx.args
    base_spec, provenance = spec
    return build_ground_support_receipt(
        GroundSupportReceiptInputs(
            backend=args.backend,
            ik_backend=getattr(args, "ik_backend", "lm"),
            tracking_backend=getattr(args, "tracking", "kkt"),
            base_spec=base_spec,
            provenance=provenance,
            spec_path=Path(args.spec),
            scaled_path=ctx.out_dir / "full_body_spec_hipcal_scaled.json",
            hipcal_path=ctx.out_dir / "full_body_spec_hipcal.json",
            recalibrate_upper=args.recalibrate_upper,
            anthropometric=args.anthropometric,
            qualification_note=cal_res.qualification_note,
            spec_bytes=cal_res.spec_bytes,
            hip_report=cal_res.hip_report,
            candidate_bytes=CANDIDATE.read_bytes(),
            c3d_path=ctx.c3d_path,
            capture_name=args.capture,
            lane=lane,
            address_report=cal_res.address_report,
            ik_report=ik_report,
            dynamics_report=dynamics_report,
            kin=kin,
            q_ref=q_ref,
            elapsed_s=time.perf_counter() - ctx.t_start,
            neural=ctx.neural_receipt,
        )
    )


def _maybe_replay_sensitivity(
    args: Any,
    plant: tuple[Lane, Any, Any],
    tracks: tuple[np.ndarray, np.ndarray],
    dynamics_report: dict[str, Any],
    replay_options: dict[str, Any],
) -> None:
    """Add the opt-in ``replay_sensitivity`` block (#13112) in place."""
    if not getattr(args, "replay_sensitivity", False):
        return
    lane, kin, sim = plant
    q_track, sim_q = tracks
    dynamics_report["replay_sensitivity"] = replay_sensitivity_block(
        sim,
        lane,
        kin,
        (q_track, sim_q),
        dynamics_report["fd_phase"],
        replay_options=replay_options,
        epsilon=args.replay_sensitivity_epsilon,
    )


def _prepare_track(
    ctx: PipelineContext,
    lane: Lane,
    kin: Any,
    sim: Any,
    q_ref: np.ndarray,
    ik_report: dict[str, Any],
    cal_res: _CalibrateAndScaleResult,
) -> tuple[Any, ...]:
    """Filter, neck-solve and replay ``q_ref``; return track and reports."""
    args = ctx.args
    tracking = getattr(args, "tracking", "kkt")
    q_track = smooth_lane_into_receipt(q_ref, lane, TRACKING_CUTOFF_HZ, sim, ik_report)
    if getattr(lane, "ball_impact", None) is not None:
        q_track = iron_tracking_address(
            q_track, lane, sim, kin, cal_res.scaled_spec, cal_res.address2.q, ik_report
        )
    zmp = lane_reference_zmp(sim, lane, q_track)
    q_track, zmp, zmp_filter_report, centroidal_report = _feasibility_filters(
        args, (lane, kin, sim, ctx.log), q_track, zmp
    )
    # After the filters, which re-pose the body; the ZMP keeps the IK neck.
    fd_neck, q_track, neck_solve, hook = _fd_neck(args, lane, kin, q_ref, q_track)
    q_track, zmp, shooting_report = _maybe_shooting_fit(
        args, (lane, kin, sim, ctx.log), q_track, q_ref, zmp, tracking
    )
    q_track, weld_report = weld_consistent_track(kin, cal_res.scaled_spec, q_track)
    record, sim_q = replay(
        sim, lane, q_track, tracking_backend=tracking, reference_hook=hook
    )
    return (
        q_track,
        zmp,
        record,
        sim_q,
        hook,
        weld_report,
        zmp_filter_report,
        centroidal_report,
        shooting_report,
        neck_solve,
        fd_neck,
        tracking,
    )


def _record_iron_wrist_bounds(
    cal_res: _CalibrateAndScaleResult,
    base_spec: dict[str, Any],
    kin: Any,
    sim_q: np.ndarray,
) -> None:
    """Record calibrated/replay wrist-bound flags for iron7 runs."""
    if (base_spec.get("club") or {}).get("name") != "iron7":
        return
    order = list(kin.coordinate_order)
    cal_res.address_report["wrist_within_bounds"] = {
        stage: {
            name: bool(lo <= q[order.index(name)] <= hi)
            for name, (lo, hi) in wrist_bounds().items()
            if name in order
        }
        for stage, q in (("calibrated", cal_res.address2.q), ("replay", sim_q[0]))
    }


def _simulate_and_receipt(
    ctx: PipelineContext,
    lane: Lane,
    kin: Any,
    sim: Any,
    adapter: Any,
    labels: tuple[str, ...],
    q_ref: np.ndarray,
    cal_res: _CalibrateAndScaleResult,
    base_spec: dict[str, Any],
    ik_report: dict[str, Any],
    provenance: BaseSpecProvenance | None = None,
) -> dict[str, Any]:
    """Execute forward dynamics tracking replay, renders, and receipt generation."""
    args = ctx.args
    (
        q_track,
        zmp,
        record,
        sim_q,
        hook,
        weld_report,
        zmp_filter_report,
        centroidal_report,
        shooting_report,
        neck_solve,
        fd_neck,
        tracking,
    ) = _prepare_track(ctx, lane, kin, sim, q_ref, ik_report, cal_res)
    _record_iron_wrist_bounds(cal_res, base_spec, kin, sim_q)
    finish = finish_feasibility_report(
        sim,
        times_track=lane.times,
        q_track=q_track,
        record=record,
        zmp=zmp,
        ground=lane.ground,
        q_ik=q_ref,
    )
    dynamics_report, sim_errors = build_dynamics_report(
        DynamicsReportInputs(
            lane=lane,
            kin=kin,
            adapter=adapter,
            labels=labels,
            record=record,
            sim_q=sim_q,
            q_ref=q_ref,
            zmp=zmp,
            zmp_filter_report=zmp_filter_report,
            centroidal_filter_report=centroidal_report,
            shooting_report=shooting_report,
            tracking_backend=tracking,
            finish_feasibility=finish,
            club_spec=cal_res.scaled_spec,
            club_attachments=cal_res.attachments,
        )
    )
    _maybe_replay_sensitivity(
        args,
        (lane, kin, sim),
        (q_track, sim_q),
        dynamics_report,
        {"tracking_backend": tracking, "reference_hook": hook},
    )
    _save_dynamics_record(ctx.out_dir, record, sim_errors, lane, q_track)
    render_skipped = _render_playbacks(ctx.out_dir, cal_res, kin, lane, q_ref, sim_q)
    receipt = _ground_support_receipt(
        ctx,
        cal_res,
        (base_spec, provenance),
        lane,
        kin,
        q_ref,
        ik_report,
        dynamics_report,
    )
    if render_skipped:
        receipt["render_skipped"] = render_skipped
    _finalize_receipt(
        ctx,
        receipt,
        (lane, kin, sim, ctx.log),
        _FinalizeInputs(
            ik_report=ik_report,
            cal_res=cal_res,
            weld_report=weld_report,
            q_ref=q_ref,
            q_track=q_track,
            sim_q=sim_q,
            neck_solve=neck_solve,
            fd_neck=fd_neck,
            neck_feedback=hook,
        ),
    )
    return receipt


def _save_ik_trajectory(
    ctx: PipelineContext,
    lane: Lane,
    coordinates: Sequence[str],
    q_ik: np.ndarray,
    q_ref: np.ndarray,
    errors: np.ndarray,
    ref_errors: np.ndarray,
) -> None:
    """Persist the IK and reference trajectories with their column names."""
    np.savez(
        ctx.out_dir / "ik_trajectory.npz",
        time_s=lane.times,
        q=q_ik,
        q_ref=q_ref,
        errors_m=errors,
        ref_errors_m=ref_errors,
        valid=lane.valid,
        marker_labels=np.array(lane.labels, dtype=str),
        coordinate_names=np.array(coordinates, dtype=str),
    )


@dataclass(frozen=True)
class CalibratedRun:
    """Pipeline state after hip calibration, the address solve and leg scaling."""

    ctx: PipelineContext
    lane: Lane
    base_spec: dict[str, Any]
    labels: tuple[str, ...]
    cal_res: _CalibrateAndScaleResult
    provenance: BaseSpecProvenance | None = None


def _bundle_adjust(
    args: argparse.Namespace,
    lane: Lane,
    labels: tuple[str, ...],
    cal: _CalibrateAndScaleResult,
) -> _CalibrateAndScaleResult:
    """Opt-in marker-offset bundle adjustment (#15296): the calibration with
    adjusted attachments and rebuilt kinematics; ``cal`` itself without the flag."""
    settings = bundle_stage.stage_settings(args)
    if settings is None:
        return cal
    sole = bundle_stage.stated_sole(cal.scaled_spec)
    fitted = bundle_stage.adjust(
        lane, cal.kin, cal.attachments, cal.address2.q, settings, sole
    )
    adapter, kin = lane.kinematics(
        cal.spec_bytes, fitted.attachments, ik_backend=getattr(args, "ik_backend", "lm")
    )
    sim = fs.FullBodySimulator(adapter)
    report = cal.address_report
    address = _refine_address(
        lane, kin, fitted.address_q, fitted.attachments, report=report
    )
    record_calibrated_address(
        report, sim, kin, address, lane, labels, adapter, spec=cal.scaled_spec
    )
    report["bundle_adjustment"] = fitted.report
    return replace(
        cal,
        adapter=adapter,
        kin=kin,
        sim=sim,
        address2=address,
        attachments=fitted.attachments,
        offsets={label: fitted.attachments[label] for label in cal.offsets},
    )


@precondition(lambda args: args is not None, "args must not be None")
def calibrate_run(args: argparse.Namespace) -> CalibratedRun:
    """Run the pipeline through the calibrated address (no trajectory or dynamics)."""
    ctx = _init_pipeline(args)
    base_spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    upper_base = json.loads(UPPER_SPEC.read_text(encoding="utf-8"))
    capture = load_tour_capture(ctx.c3d_path)
    chosen = select_markers(
        base_spec, capture.labels, getattr(args, "leg_seeds", DEFAULT_LEG_SEED_SOURCE)
    )
    upper, labels = chosen.attachments, chosen.labels

    plant = get_plant(ctx.engine, base_spec)
    lane = Lane(labels, ctx.c3d_path, capture=capture, plant=plant)
    lane.document_leg_seeds = chosen.leg_seeds
    configure_lane(lane, base_spec)
    mode = getattr(args, "foot_progression", "off")
    lane.feet = build_foot_targets(lane, mode)
    lane.knees = knee_targets_from_args(lane, base_spec, args)
    provenance = BaseSpecProvenance.of(base_spec)  # pre-seeding hash (#12820)
    if lane.feet is not None:
        seed_kin = plant.create_ik(lane.leg_seeds())
        seeded, seed = seed_feet(
            base_spec, seed_kin, lane.feet, document_seed(base_spec, seed_kin)
        )
        provenance = BaseSpecProvenance.of(base_spec, mode, seed)
        base_spec = seeded
    seated = seated_iron_spec(base_spec)
    lane.seated_iron = seated is not base_spec
    base_spec = seated
    if args.bound_wrists and args.free_wrists:
        raise ValueError("--bound-wrists and --free-wrists exclude each other")
    if args.bound_wrists or (fitted_grip(base_spec) and not args.free_wrists):
        lane.bounds |= wrist_bounds()
        ctx.log.info("wrists and forearms bounded to the human ranges in the IK")
    lane.set_girdle_range(getattr(args, "ik_girdle_range_deg", None))

    lane.gaze_weight = float(getattr(args, "gaze_weight", 0.0))

    cal_res = _calibrate_and_scale(ctx, lane, base_spec, upper_base, upper, labels)
    if chosen.report():  # only a non-default selection: default receipts keep
        cal_res.address_report["marker_selection"] = chosen.report()
    cal_res = _bundle_adjust(args, lane, labels, cal_res)
    return CalibratedRun(ctx, lane, base_spec, labels, cal_res, provenance)


def _neural_receipt_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve neural CLI flags through the motion-matching controller (#12970)."""
    from src.tools.motion_matching.neural_cli import (
        build_neural_receipt,
        enforce_neural_gate,
        prepare_ground_support_neural,
    )

    request, disposition = prepare_ground_support_neural(args)
    enforce_neural_gate(disposition)
    return build_neural_receipt(request, disposition)


def run_address_stage(args: argparse.Namespace) -> dict[str, Any]:
    """Return the calibrated address report (``foot_progression`` included).

    Adds ``hip_coordinates_deg``: the six hip coordinates at the calibrated
    address, so a coordinate at its range limit is visible in the report.

    The address stage runs no neural inference and writes no receipt, so the
    neural disposition (#12970) is resolved only by :func:`run_pipeline`.
    """
    cal_res = calibrate_run(args).cal_res
    report = cal_res.address_report
    names = list(cal_res.kin.coordinate_order)
    report["hip_coordinates_deg"] = {
        name: float(np.degrees(cal_res.address2.q[names.index(name)]))
        for name in names
        if name.startswith("hip_")
    }
    angles, translations = split_address_coordinates(names, cal_res.address2.q)
    report["address_coordinates_deg"] = angles
    report["address_translations_m"] = translations
    # Compare native coordinates directly in radians so a boundary value
    # cannot cross its IK limit through degree conversion.
    report["wrist_check"] = {
        name: {
            "angle_deg": angles[name],
            "limits_deg": np.degrees([lo, hi]).tolist(),
            "within_bounds": bool(lo <= cal_res.address2.q[names.index(name)] <= hi),
        }
        for name, (lo, hi) in wrist_bounds().items()
        if name in angles
    }
    out = Path(args.out) / "address_report.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
    return report


@precondition(lambda args: args is not None, "args must not be None")
def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the full-body ground support matching pipeline."""
    neural_receipt = _neural_receipt_from_args(args)
    run = calibrate_run(args)
    ctx, lane, base_spec, labels, cal_res = (
        replace(run.ctx, neural_receipt=neural_receipt),
        run.lane,
        run.base_spec,
        run.labels,
        run.cal_res,
    )
    lane.set_restart_policy(
        getattr(args, "ik_restart_policy", DEFAULT_IK_RESTART_POLICY)
    )
    lane.posture_prior_weight = getattr(args, "ik_posture_prior_weight", 0.0)
    lane.set_trajectory_convergence(
        getattr(args, "ik_iterations", None),
        getattr(args, "ik_spin_prior_weight", None),
    )
    apply_lane_arguments(lane, args)
    solved = _targets_and_solve(ctx, lane, cal_res, labels)
    placement_reports: list[dict[str, Any]] = []
    for _ in range(getattr(args, "placement_passes", 0)):
        # Markers re-placed from the swing just solved, then solved again.
        cal_res, placed = replace_run_markers(lane, cal_res, solved[0], args)
        placed["swing_marker_rms_before_m"] = float(np.sqrt(np.nanmean(solved[4] ** 2)))
        placement_reports.append(placed)
        solved = _targets_and_solve(ctx, lane, cal_res, labels)
    q_ik, q_ref, fits, ref_fits, errors, ref_errors, constrained_ik_dict = solved

    if lane.feet is not None:
        cal_res.address_report["foot_progression"]["trajectory"] = {
            "stride_frames": FOOT_SERIES_STRIDE,
            "finish_model_deg": model_feet_deg(cal_res.kin, q_ik[-1], lane.feet),
            "series_model_deg": foot_progression_series(
                cal_res.kin, q_ik, lane.feet, FOOT_SERIES_STRIDE
            ),
        }

    ik_report = build_ik_report(
        IKReportInputs(
            lane=lane,
            kin=cal_res.kin,
            adapter=cal_res.adapter,
            labels=labels,
            attachments=cal_res.attachments,
            offsets=cal_res.offsets,
            calibration=cal_res.calibration,
            calibration2=cal_res.calibration2,
            scaled_spec=cal_res.scaled_spec,
            scale_table=[],
            femur_scale=1.0,
            tibia_scale=1.0,
            q_ik=q_ik,
            fits=fits,
            errors=errors,
            q_smooth=q_ref,
            q_ref=q_ref,
            ref_fits=ref_fits,
            ref_errors=ref_errors,
            constrained_ik=constrained_ik_dict,
        )
    )
    lane.select_release_cutoff(cal_res.kin, cal_res.scaled_spec, q_ref)
    _attach_face_report(ik_report, lane, cal_res, (q_ik, q_ref), args.face_weight)
    ik_report["restart_policy"] = lane.restart_report()
    if lane.convergence_report():
        ik_report["trajectory_convergence"] = lane.convergence_report()
    if placement_reports:
        ik_report["swing_placement"] = placement_reports
    if turn_split_active(lane):
        ik_report["turn_split"] = turn_split_report(lane)
    names = cal_res.kin.coordinate_order
    _save_ik_trajectory(ctx, lane, names, q_ik, q_ref, errors, ref_errors)

    return _simulate_and_receipt(
        ctx,
        lane,
        cal_res.kin,
        cal_res.sim,
        cal_res.adapter,
        labels,
        q_ref,
        cal_res,
        base_spec,
        ik_report,
        run.provenance,
    )


def main() -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()
    if args.address_only:
        run_address_stage(args)
        return
    run_pipeline(args)


if __name__ == "__main__":
    main()
