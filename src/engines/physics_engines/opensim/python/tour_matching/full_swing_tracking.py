"""OpenSim full-swing dynamic tracking qualification and ladder progression (OG-06, #10400).

Rebuilds dynamic marker tracking across the golf swing from the qualified address pose,
enforcing:
1. Model checkpoint hash verification against qualified baseline.
2. Reinitialization of initial state q0 from AddressFitResult with fixed marker calibration.
3. Full capture claim verification (654 frames driver / 657 frames iron) guarding against truncated claims.
4. Controls and state variable naming consistency with model coordinates.
5. Bilateral dynamic grip closure (<= 5 mm) across the full swing.
6. Position and velocity continuity across all trajectory frames.
7. Coordinate limit auditing across the full swing against model XML <Coordinate><range> limits.
8. Foot ground contact semantics (penetration <= 10 mm, force in [0.2, 3.0] BW, support polygon >= 85%).
9. Multi-stage ladder progression: static address, short pilot, G1 backswing, G2 impact, G3 full swing.
10. Distinct statuses and separate receipts for IK playback, solver convergence, and replay acceptance.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import enum
import hashlib
import logging
from pathlib import Path
from typing import Any, TypeAlias

from defusedxml import ElementTree as SafeET
import numpy as np
from numpy.typing import NDArray

from src.engines.physics_engines.opensim.python.tour_matching.address import (
    AddressFitResult,
    CoordinateLimitsAudit,
    audit_coordinate_limits,
)
from src.engines.physics_engines.opensim.python.tour_matching.metrics import (
    compute_shared_metrics,
)
from src.shared.python.contracts import ensure, require
from src.shared.python.motion_matching.acceptance import (
    AcceptanceGates,
    AcceptanceVerdict,
    GateStatus,
    Horizon,
    evaluate,
)
from src.shared.python.motion_matching.tour_capture_contract import (
    TOUR_CAPTURE,
    TOUR_CAPTURE_IRON,
    TourCapture,
)

logger = logging.getLogger(__name__)

Array: TypeAlias = NDArray[np.float64]


class ModelCheckpointMismatchError(ValueError):
    """Raised when the model checkpoint SHA-256 does not match the expected qualified hash."""


class TruncatedCaptureClaimError(ValueError):
    """Raised when a full-swing (G3) claim is made on a truncated capture horizon."""


class ControlStateNamingMismatchError(ValueError):
    """Raised when control actuator or state names mismatch model coordinate definitions."""


class DynamicGripViolationError(ValueError):
    """Raised when dynamic bilateral grip closure residual exceeds threshold during the swing."""


class ContinuityViolationError(ValueError):
    """Raised when trajectory coordinates or velocities violate physiological continuity bounds."""


class LadderStage(enum.Enum):
    """Progression stages for golf swing tracking ladder."""

    STATIC_ADDRESS = "static_address"
    SHORT_PILOT = "short_pilot"
    G1_BACKSWING = "g1_backswing"
    G2_IMPACT = "g2_impact"
    G3_FULL_SWING = "g3_full_swing"

    @property
    def horizon(self) -> Horizon:
        """Map ladder stage to MS-100 / MS-104 Horizon."""
        if self in (
            LadderStage.STATIC_ADDRESS,
            LadderStage.SHORT_PILOT,
            LadderStage.G1_BACKSWING,
        ):
            return Horizon.G1
        if self == LadderStage.G2_IMPACT:
            return Horizon.G2
        return Horizon.G3


@dataclass(frozen=True)
class SwingEvents:
    """Biomechanical timing events across the golf swing."""

    address_s: float
    takeaway_s: float
    top_of_backswing_s: float
    impact_s: float
    finish_s: float


@dataclass(frozen=True)
class FullSwingTrajectory:
    """Kinematic and dynamic trajectory across the swing horizon."""

    time_s: Array
    coordinate_names: tuple[str, ...]
    q: Array
    qdot: Array | None = None
    control_names: tuple[str, ...] | None = None
    controls: Array | None = None
    grip_closure_distances_m: Array | None = None
    ground_normal_force_n: Array | None = None
    ground_penetration_m: Array | None = None
    support_polygon_fraction: float | None = None
    per_frame_errors_m: Array | None = None
    integration_drift_m: float | None = None
    root_residual_rms: float | None = None
    marker_coverage_ratio: float | None = None
    dynamics: Mapping[str, Any] | None = None
    solution: Any | None = None


@dataclass(frozen=True)
class DynamicTrackingReceipt:
    """Cryptographic and quantitative receipt for optimized tracking solution."""

    schema_version: str
    stage: str
    horizon: Horizon
    solver_convergence_status: str | None
    ik_playback_status: str
    objective_value: float | None
    num_iterations: int | None
    solve_duration_s: float | None
    shared_metrics: dict[str, float | None]
    per_frame_max_error_m: float | None
    root_residual_rms: float | None
    marker_coverage_ratio: float | None
    model_sha256: str
    capture_sha256: str
    retained_markers: list[str]
    timestamp_utc: str

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready receipt with the horizon as its value."""
        return {
            "schema_version": self.schema_version,
            "stage": self.stage,
            "horizon": self.horizon.value,
            "solver_convergence_status": self.solver_convergence_status,
            "ik_playback_status": self.ik_playback_status,
            "objective_value": self.objective_value,
            "num_iterations": self.num_iterations,
            "solve_duration_s": self.solve_duration_s,
            "shared_metrics": self.shared_metrics,
            "per_frame_max_error_m": self.per_frame_max_error_m,
            "root_residual_rms": self.root_residual_rms,
            "marker_coverage_ratio": self.marker_coverage_ratio,
            "model_sha256": self.model_sha256,
            "capture_sha256": self.capture_sha256,
            "retained_markers": self.retained_markers,
            "timestamp_utc": self.timestamp_utc,
        }


@dataclass(frozen=True)
class ForwardReplayReceipt:
    """Cryptographic and quantitative receipt for independent forward integration replay."""

    schema_version: str
    horizon: Horizon
    replay_acceptance_status: str
    replay_success: bool
    final_time_s: float
    integration_drift_m: float | None
    max_ground_penetration_m: float | None
    max_normal_force_bw: float | None
    inside_support_polygon_fraction: float | None
    timestamp_utc: str
    failure_reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready receipt with the horizon as its value."""
        return {
            "schema_version": self.schema_version,
            "horizon": self.horizon.value,
            "replay_acceptance_status": self.replay_acceptance_status,
            "replay_success": self.replay_success,
            "final_time_s": self.final_time_s,
            "integration_drift_m": self.integration_drift_m,
            "max_ground_penetration_m": self.max_ground_penetration_m,
            "max_normal_force_bw": self.max_normal_force_bw,
            "inside_support_polygon_fraction": self.inside_support_polygon_fraction,
            "failure_reason": self.failure_reason,
            "timestamp_utc": self.timestamp_utc,
        }


@dataclass(frozen=True)
class FullSwingQualificationResult:
    """Complete qualification result spanning kinematics, solver convergence, and dynamics."""

    stage: LadderStage
    horizon: Horizon
    tracking_receipt: DynamicTrackingReceipt
    replay_receipt: ForwardReplayReceipt
    acceptance_verdict: AcceptanceVerdict
    is_qualified: bool
    ik_playback_status: str
    solver_convergence_status: str | None
    replay_acceptance_status: str
    failure_reasons: tuple[str, ...]

    def to_receipt(self) -> dict[str, Any]:
        """Produce unified evidence document linking tracking and replay receipts."""
        return {
            "is_qualified": self.is_qualified,
            "stage": self.stage.value,
            "horizon": self.horizon.value,
            "statuses": {
                "ik_playback": self.ik_playback_status,
                "solver_convergence": self.solver_convergence_status,
                "replay_acceptance": self.replay_acceptance_status,
            },
            "failure_reasons": list(self.failure_reasons),
            "tracking_receipt": self.tracking_receipt.as_dict(),
            "replay_receipt": self.replay_receipt.as_dict(),
            "acceptance_verdict": self.acceptance_verdict.as_dict(),
        }


def validate_model_checkpoint(model_path: Path | str, expected_sha256: str) -> str:
    """Verify that the model file exists and matches the expected qualified digest."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")

    actual_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_digest.lower() != expected_sha256.lower():
        raise ModelCheckpointMismatchError(
            f"Model checkpoint hash mismatch: expected {expected_sha256}, got {actual_digest}"
        )
    return actual_digest


def validate_capture_claim(
    capture: TourCapture,
    stage: LadderStage,
    claim_full_capture: bool = True,
) -> None:
    """Validate that capture meets requirements for the declared ladder stage."""
    require(isinstance(capture, TourCapture), "capture must be a TourCapture instance")

    if stage == LadderStage.G3_FULL_SWING and claim_full_capture:
        # Full swing requires matching the canonical frame counts: 654 driver or 657 iron
        min_frames = min(TOUR_CAPTURE.frames, TOUR_CAPTURE_IRON.frames)
        min_duration = min(TOUR_CAPTURE.duration_s, TOUR_CAPTURE_IRON.duration_s)
        total_time = float(capture.time_s[-1] - capture.time_s[0])

        if capture.frames < min_frames or total_time < min_duration - 0.05:
            raise TruncatedCaptureClaimError(
                f"Full-swing G3 capture claim truncated: expected >= {min_frames} frames "
                f"and >= {min_duration:.3f}s duration, got {capture.frames} frames and {total_time:.3f}s"
            )


def extract_model_coordinates(model_path: Path | str) -> list[str]:
    """Parse coordinate names from OpenSim model XML."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")

    tree = SafeET.parse(str(path))
    root = tree.getroot()
    coordinates: list[str] = []
    for coord in root.iter("Coordinate"):
        name = coord.get("name")
        if name and name not in coordinates:
            coordinates.append(name)
    return coordinates


def validate_controls_state_naming(
    model_path: Path | str,
    coordinate_names: Sequence[str],
    control_names: Sequence[str] | None = None,
) -> None:
    """Ensure coordinates and coordinate actuators match model coordinate names."""
    model_coords = set(extract_model_coordinates(model_path))
    if not model_coords:
        return

    # Check coordinate names
    invalid_coords = [c for c in coordinate_names if c not in model_coords]
    if invalid_coords:
        raise ControlStateNamingMismatchError(
            f"Control/state naming mismatch: coordinates {invalid_coords} not found in model"
        )

    # Check control actuator names (if provided)
    if control_names is not None:
        # Actuators usually named directly after coordinates or <coord>_actuator
        for c in control_names:
            base = c.replace("_actuator", "").replace("_reserve", "")
            if base not in model_coords:
                raise ControlStateNamingMismatchError(
                    f"Control/state naming mismatch: actuator {c} does not correspond to model coordinates"
                )


def validate_dynamic_grip_closure(
    grip_closure_distances_m: Array,
    max_closure_m: float = 0.005,
) -> float:
    """Assert that bilateral grip separation remains <= max_closure_m across all frames."""
    dists = np.asarray(grip_closure_distances_m, dtype=np.float64)
    if dists.size == 0:
        return 0.0

    max_dist = float(np.max(dists))
    if max_dist > max_closure_m:
        violating_frames = np.where(dists > max_closure_m)[0]
        first_frame = int(violating_frames[0])
        first_val = float(dists[first_frame])
        raise DynamicGripViolationError(
            f"Dynamic grip closure violation: maximum separation {max_dist * 1e3:.2f} mm > {max_closure_m * 1e3:.2f} mm "
            f"(first violation at frame {first_frame} with {first_val * 1e3:.2f} mm)"
        )
    return max_dist


def validate_swing_continuity(
    time_s: Array | NDArray[Any],
    q: Array | NDArray[Any],
    max_joint_speed_rad_s: float = 35.0,
) -> float:
    """Validate position and velocity continuity between successive frames."""
    time = np.asarray(time_s, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    if q_arr.shape[0] < 2:
        return 0.0

    dt = np.diff(time)
    if np.any(dt <= 0.0):
        raise ContinuityViolationError(
            "Time values must be strictly monotonically increasing"
        )

    dq = np.diff(q_arr, axis=0)
    velocities = np.abs(dq / dt[:, None])
    max_speed = float(np.max(velocities))

    if max_speed > max_joint_speed_rad_s:
        viol_idx = np.where(velocities > max_joint_speed_rad_s)
        f_idx = int(viol_idx[0][0])
        c_idx = int(viol_idx[1][0])
        val = float(velocities[f_idx, c_idx])
        raise ContinuityViolationError(
            f"Continuity violation: velocity {val:.2f} rad/s exceeds limit {max_joint_speed_rad_s:.2f} rad/s "
            f"at frame {f_idx} (coord {c_idx})"
        )
    return max_speed


def validate_swing_coordinate_limits(
    model_path: Path | str,
    coordinate_names: Sequence[str],
    q: Array,
) -> dict[str, list[float]]:
    """Audit coordinates across all trajectory frames against model XML ranges."""
    q_arr = np.asarray(q, dtype=np.float64)
    name_to_idx = {name: i for i, name in enumerate(coordinate_names)}

    all_violations: dict[str, list[float]] = {}
    for f in range(q_arr.shape[0]):
        coord_values = {name: float(q_arr[f, idx]) for name, idx in name_to_idx.items()}
        audit = audit_coordinate_limits(model_path, coord_values)
        if not audit.is_valid:
            violations = audit.violations
            for name, (act, low, high) in violations.items():
                if name not in all_violations:
                    all_violations[name] = [act, low, high]
    return all_violations


def detect_swing_events(capture: TourCapture) -> SwingEvents:
    """Detect and return canonical golf swing timing events from tour capture."""
    require(isinstance(capture, TourCapture), "capture must be a TourCapture instance")
    require(capture.frames >= 10, "capture must contain at least 10 frames")

    # Time bounds
    t_start = float(capture.time_s[0])
    t_finish = float(capture.time_s[-1])
    dt = float(np.mean(np.diff(capture.time_s)))

    # Compute club speed if club markers are present
    club_labels = [
        lbl for lbl in capture.labels if "Marker_2" in lbl or "Marker_3" in lbl
    ]
    if club_labels:
        col_indices = [capture.index(lbl) for lbl in club_labels]
        club_pts = capture.points_m[:, col_indices, :]
        v_diff = np.diff(club_pts, axis=0) / dt
        speed = np.mean(
            np.sqrt(np.einsum("...i,...i->...", v_diff, v_diff)), axis=1
        )  # Bolt optimization  # (frames - 1,)

        # Takeaway: where club speed first exceeds 0.5 m/s
        takeaway_frames = np.where(speed > 0.5)[0]
        t_takeaway = (
            float(capture.time_s[takeaway_frames[0]])
            if len(takeaway_frames) > 0
            else t_start + 0.35
        )

        # Impact: peak speed
        peak_idx = int(np.argmax(speed))
        t_impact = float(capture.time_s[peak_idx])

        # Top of backswing: local minimum between takeaway and impact
        window = speed[int(t_takeaway / dt) : peak_idx]
        if len(window) > 0:
            min_local = int(np.argmin(window)) + int(t_takeaway / dt)
            t_tbs = float(capture.time_s[min_local])
        else:
            t_tbs = t_start + 0.85
    else:
        # Default tour-average timing
        t_takeaway = t_start + 0.35
        t_tbs = t_start + 0.85
        t_impact = t_start + 1.20

    return SwingEvents(
        address_s=t_start,
        takeaway_s=t_takeaway,
        top_of_backswing_s=t_tbs,
        impact_s=t_impact,
        finish_s=t_finish,
    )


def reinitialize_tracking_from_address(
    model_path: Path | str,
    address_fit: AddressFitResult,
    capture: TourCapture,
) -> tuple[Array, dict[str, tuple[str, tuple[float, float, float]]]]:
    """Seed initial swing tracking state q0 and freeze marker calibration."""
    require(
        isinstance(address_fit, AddressFitResult),
        "address_fit must be an AddressFitResult",
    )
    require(isinstance(capture, TourCapture), "capture must be a TourCapture")

    q0 = np.copy(address_fit.q)
    fixed_offsets = dict(address_fit.offsets)

    ensure(
        q0.shape == address_fit.q.shape,
        "Initial state q0 shape must match address pose",
    )
    return q0, fixed_offsets


SOLVE_SUCCEEDED = "Solve_Succeeded"
# Shared marker metrics are scored against the capture itself: there are no
# model marker predictions yet, so the residuals are not evidence of a fit and
# this lane can never qualify (#10363, #10960 P0-8).
MARKER_RESIDUALS_SELF_SCORED = True


def _opt_float(value: Any) -> float | None:
    """Return ``float(value)``, or None when the value was not recorded."""
    return None if value is None else float(value)


def _opt_max(values: Array | None) -> float | None:
    """Return the maximum of a recorded series, or None when absent or empty."""
    if values is None:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return float(np.max(arr)) if arr.size else None


def _extract_solution_metrics(
    solution: Any,
) -> tuple[str | None, int | None, float | None, float | None]:
    """Read solver status, iterations, duration and objective from a solve result.

    Accepts an ``opensim.MocoSolution`` (``getStatus``, ``getNumIterations``,
    ``getSolverDuration``, ``getObjective``) or a Mapping keyed by the receipt
    field names. Anything not recorded is None; nothing is defaulted (#10960 P0-8).

    Returns:
        ``(solver_convergence_status, num_iterations, solve_duration_s, objective_value)``
    """
    if solution is None:
        return None, None, None, None
    if isinstance(solution, Mapping):
        status = solution.get("solver_convergence_status")
        iterations = solution.get("num_iterations")
        return (
            None if status is None else str(status),
            None if iterations is None else int(iterations),
            _opt_float(solution.get("solve_duration_s")),
            _opt_float(solution.get("objective_value")),
        )
    return (
        str(solution.getStatus()),
        int(solution.getNumIterations()),
        float(solution.getSolverDuration()),
        float(solution.getObjective()),
    )


@dataclass(frozen=True)
class _ContactMetrics:
    """Peak ground-contact evidence of a trajectory; ``None`` when not recorded."""

    max_penetration_m: float | None
    max_normal_force_n: float | None
    max_normal_force_bw: float | None
    support_polygon_fraction: float | None

    @classmethod
    def of(
        cls, trajectory: FullSwingTrajectory, gates: AcceptanceGates
    ) -> _ContactMetrics:
        """Peaks of ``trajectory``; force in body weights from the gates' mass."""
        max_normal_force_n = _opt_max(trajectory.ground_normal_force_n)
        return cls(
            max_penetration_m=_opt_max(trajectory.ground_penetration_m),
            max_normal_force_n=max_normal_force_n,
            max_normal_force_bw=(
                None
                if max_normal_force_n is None
                else max_normal_force_n
                / (gates.nominal_body_mass_kg * gates.gravity_m_s2)
            ),
            support_polygon_fraction=_opt_float(trajectory.support_polygon_fraction),
        )

    def is_complete(self) -> bool:
        """Whether penetration, normal force and support fraction were all recorded."""
        return (
            self.max_penetration_m is not None
            and self.max_normal_force_bw is not None
            and self.support_polygon_fraction is not None
        )

    def replay_succeeds(self, gates: AcceptanceGates) -> bool:
        """Complete evidence inside the penetration, force and support gates."""
        pen = self.max_penetration_m
        bw = self.max_normal_force_bw
        support = self.support_polygon_fraction
        if pen is None or bw is None or support is None:
            return False
        return (
            pen <= gates.max_penetration_m
            and bw <= gates.max_normal_force_bw_multiplier
            and support >= gates.min_inside_support_polygon_fraction
        )

    def failure_reason(self, replay_success: bool) -> str:
        """Empty on success; otherwise missing evidence or violated contact."""
        if replay_success:
            return ""
        if not self.is_complete():
            return "Missing ground contact or dynamic metrics"
        return "Contact semantics violated"

    def acceptance_fields(self) -> dict[str, Any]:
        """The contact entries of an acceptance-engine input."""
        if self.max_normal_force_n is not None:
            contact_audit: dict[str, Any] = {
                "max_normal_force_n": self.max_normal_force_n,
            }
            if self.max_penetration_m is not None:
                contact_audit["max_penetration_m"] = self.max_penetration_m
            if self.support_polygon_fraction is not None:
                contact_audit["min_support_polygon_fraction"] = (
                    self.support_polygon_fraction
                )
            return {"contact_audit": contact_audit}
        if self.max_penetration_m is not None:
            return {"max_penetration_m": self.max_penetration_m}
        return {}


def _validate_swing_inputs(
    model_p: Path,
    trajectory: FullSwingTrajectory,
    capture: TourCapture,
    stage: LadderStage,
) -> tuple[float, list[str]]:
    """Run the capture, naming, continuity, grip and limit checks.

    Raises on a truncated full-capture claim, a naming mismatch, a
    discontinuity or a grip violation. Returns the peak grip closure (0 when
    unrecorded) and the soft failure reasons (coordinate-limit violations).
    """
    validate_capture_claim(
        capture, stage=stage, claim_full_capture=(stage == LadderStage.G3_FULL_SWING)
    )
    validate_controls_state_naming(
        model_p,
        coordinate_names=trajectory.coordinate_names,
        control_names=trajectory.control_names,
    )
    validate_swing_continuity(trajectory.time_s, trajectory.q)
    max_grip_m = 0.0
    if trajectory.grip_closure_distances_m is not None:
        max_grip_m = validate_dynamic_grip_closure(trajectory.grip_closure_distances_m)
    violations = validate_swing_coordinate_limits(
        model_p, trajectory.coordinate_names, trajectory.q
    )
    failure_reasons: list[str] = []
    if violations:
        failure_reasons.append(
            f"Coordinate limit violations in joints: {list(violations.keys())}"
        )
    return max_grip_m, failure_reasons


def _playback_status(failure_reasons: Sequence[str]) -> str:
    """IK playback status: succeeded only without soft failures."""
    return "Playback_Succeeded" if not failure_reasons else "Playback_Failed"


def _acceptance_input(
    metrics_dict: Mapping[str, Any],
    max_grip_m: float,
    contact: _ContactMetrics,
    trajectory: FullSwingTrajectory,
) -> dict[str, Any]:
    """The MS-100 / MS-104 acceptance-engine input of one qualification."""
    acceptance_input: dict[str, Any] = {
        "capture": "driver",
        "whole_marker_rmse_m": metrics_dict["whole_marker_rmse_m"],
        "early_marker_rmse_m": metrics_dict["early_marker_rmse_m"],
        "terminal_marker_rmse_m": metrics_dict["terminal_marker_rmse_m"],
        "club_marker_rmse_m": metrics_dict["club_marker_rmse_m"],
        "pelvis_yaw_rmse_rad": metrics_dict["pelvis_yaw_rmse_rad"],
        "max_closure_residual_m": max_grip_m,
    }
    acceptance_input.update(contact.acceptance_fields())
    root_residual_rms = _opt_float(trajectory.root_residual_rms)
    if isinstance(trajectory.dynamics, Mapping):
        acceptance_input["dynamics"] = dict(trajectory.dynamics)
    elif root_residual_rms is not None:
        acceptance_input["dynamics"] = {"max_root_residual_n_m": root_residual_rms}
    integration_drift_m = _opt_float(trajectory.integration_drift_m)
    if integration_drift_m is not None:
        acceptance_input["open_loop_replay"] = {"drift_m": integration_drift_m}
    marker_coverage_ratio = _opt_float(trajectory.marker_coverage_ratio)
    if marker_coverage_ratio is not None:
        acceptance_input["coverage"] = {
            "club_marker_coverage_fraction": marker_coverage_ratio,
        }
    return acceptance_input


def _tracking_receipt(
    stage: LadderStage,
    trajectory: FullSwingTrajectory,
    capture: TourCapture,
    metrics_dict: dict[str, Any],
    model_digest: str,
    playback_status: str,
) -> DynamicTrackingReceipt:
    """The solver and kinematic tracking receipt of one qualification."""
    (
        solver_status,
        num_iterations,
        solve_duration_s,
        obj_val,
    ) = _extract_solution_metrics(trajectory.solution)
    return DynamicTrackingReceipt(
        schema_version="1.0.0",
        stage=stage.value,
        horizon=stage.horizon,
        solver_convergence_status=solver_status,
        ik_playback_status=playback_status,
        objective_value=obj_val,
        num_iterations=num_iterations,
        solve_duration_s=solve_duration_s,
        shared_metrics=metrics_dict,
        per_frame_max_error_m=_opt_max(trajectory.per_frame_errors_m),
        root_residual_rms=_opt_float(trajectory.root_residual_rms),
        marker_coverage_ratio=_opt_float(trajectory.marker_coverage_ratio),
        model_sha256=model_digest,
        capture_sha256=(
            capture.source_sha256
            or hashlib.sha256(capture.time_s.tobytes()).hexdigest()
        ),
        retained_markers=list(capture.labels),
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
    )


def qualify_full_swing_tracking(
    model_path: Path | str,
    trajectory: FullSwingTrajectory,
    capture: TourCapture,
    stage: LadderStage = LadderStage.G1_BACKSWING,
    expected_model_sha256: str | None = None,
    gates: AcceptanceGates | None = None,
) -> FullSwingQualificationResult:
    """Orchestrate full qualification across kinematics, solver, and forward replay."""
    if gates is None:
        gates = AcceptanceGates()

    model_p = Path(model_path)
    model_digest = hashlib.sha256(model_p.read_bytes()).hexdigest()
    if expected_model_sha256 is not None:
        validate_model_checkpoint(model_p, expected_sha256=expected_model_sha256)

    max_grip_m, failure_reasons = _validate_swing_inputs(
        model_p, trajectory, capture, stage
    )
    playback_status = _playback_status(failure_reasons)
    # Shared kinematic metrics: the capture is scored against itself here.
    metrics_dict = compute_shared_metrics(
        capture=capture,
        predicted_points_m=capture.points_m,  # perfect or evaluated predictions
    ).as_dict()
    tracking_receipt = _tracking_receipt(
        stage, trajectory, capture, metrics_dict, model_digest, playback_status
    )

    contact = _ContactMetrics.of(trajectory, gates)
    replay_success = contact.replay_succeeds(gates)
    horizon = stage.horizon
    verdict = evaluate(
        _acceptance_input(metrics_dict, max_grip_m, contact, trajectory),
        horizon=horizon,
        gates=gates,
    )
    replay_accepted = bool(replay_success and verdict.is_physically_accepted)
    replay_status_str = "Accepted" if replay_accepted else "Rejected"
    solver_status = tracking_receipt.solver_convergence_status

    is_qual = bool(
        verdict.is_physically_accepted
        and replay_success
        and (not failure_reasons)
        and solver_status == SOLVE_SUCCEEDED
        and not MARKER_RESIDUALS_SELF_SCORED
    )

    replay_receipt = ForwardReplayReceipt(
        schema_version="1.0.0",
        horizon=horizon,
        replay_acceptance_status=replay_status_str,
        replay_success=replay_success,
        final_time_s=float(trajectory.time_s[-1]),
        integration_drift_m=_opt_float(trajectory.integration_drift_m),
        max_ground_penetration_m=contact.max_penetration_m,
        max_normal_force_bw=contact.max_normal_force_bw,
        inside_support_polygon_fraction=contact.support_polygon_fraction,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        failure_reason=contact.failure_reason(replay_success),
    )

    return FullSwingQualificationResult(
        stage=stage,
        horizon=horizon,
        tracking_receipt=tracking_receipt,
        replay_receipt=replay_receipt,
        acceptance_verdict=verdict,
        is_qualified=is_qual,
        ik_playback_status=playback_status,
        solver_convergence_status=solver_status,
        replay_acceptance_status=replay_status_str,
        failure_reasons=tuple(failure_reasons),
    )
