"""Solve swing-family requests on the MuJoCo flexible-shaft model (#17860).

One solver binds one baseline. It morphs the arc, retimes the body, integrates
the passive shaft, closes strike and face by bounded IK, requires step halving
and allocates joint loads. A failure keeps its numbers and returns no swing.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh
from scipy.spatial.transform import Rotation

from src.shared.python.core.physics_constants import GOLF_BALL_RADIUS_M
from src.shared.python.motion_matching import club_face_target as face
from src.shared.python.motion_matching.pipeline.constants import (
    TRAIL_ARM_WELD_COORDINATES,
)
from src.shared.python.motion_matching.pipeline.weld_projection import (
    weld_consistent_track,
)
from src.shared.python.swing_comparison.arc_morph import ArcGeometry, calibrate_arc
from src.shared.python.swing_comparison.delivery import (
    DeliveredHead,
    Delivery,
    DeliveryFailure,
    DeliverySettings,
    GeometrySettings,
    ImpactTrim,
    converge_at_tempo,
    converge_delivery,
)
from src.shared.python.swing_comparison.flexible_baseline import FlexibleBaseline
from src.shared.python.swing_comparison.metrics import (
    KINEMATIC_SEGMENTS,
    KinematicSequenceMetrics,
    SegmentKinematicPeak,
)
from src.shared.python.swing_comparison.operator_phase import SwingPhases, ramp
from src.shared.python.swing_comparison.operator_pipeline import (
    OperatorResult,
    SwingChannels,
    compose_operators,
)
from src.shared.python.swing_comparison.passive_replay import (
    PassiveChain,
    PassiveResponse,
    first_contact,
)
from src.shared.python.swing_comparison.shaft_convergence import (
    HalvingReport,
    SwingOutcome,
    step_limit_s,
    timestep_halving,
)
from src.shared.python.swing_comparison.support_loads import (
    ROOT_TOLERANCE,
    frame_loads,
)
from src.shared.python.swing_comparison.swing_family import (
    AchievedParams,
    SwingFamilySpec,
    SwingLibraryRecord,
)
from src.shared.python.swing_comparison.variation import (
    MPH_TO_MPS,
    SwingLoads,
    SwingSample,
    SwingVariationBundle,
    ValidityStatus,
    normalized_phase,
)

Array = NDArray[np.float64]

TEMPO_BRACKET = (0.7, 1.8)
ARC_BRACKET = (-0.6, 0.6)
#: Fraction of the WP-20 step limit used for the coarse solve.
STEP_FRACTION = 0.9
STRIKE_TOLERANCE_MM = 1.0
FACE_TOLERANCE_DEG = 0.25
#: Search bound on the commanded correction, not an admission limit. The shaft
#: bends back against part of it, so commands exceed the strike error they fix.
MAX_OFFSET_MM = 120.0
MAX_ANGLE_DEG = 15.0
TRIM_DAMPING = 0.9
#: Trim least squares: strike and azimuth rows, then joint change, each relative
#: to one radian of loft or lie change.
TRIM_STIFFNESS = 1e3
TRIM_JOINT_WEIGHT = 0.1
CONTACT_GAP_M = 1e-3
MAX_CORRECTION_STEP_RAD = math.radians(1.5)
SEQUENCE_FRAMES = ("Hip", "Spine", "LS", "Grip")
#: Trunk turn above the pelvis scales the hand arc without moving the feet or
#: opening the grip. Arm elevation would need its own closed-chain projection.
ARC_COORDINATE = "TorsoInput"
#: Joints that share an impact trim, all above the planted legs.
TRIM_JOINTS = (
    "SpineInputX",
    "SpineInputY",
    "TorsoInput",
    "LScapInputX",
    "LScapInputY",
    "LSInputX",
    "LSInputY",
    "LSInputZ",
    "LEInput",
    "LFInput",
    "LWInputX",
    "LWInputY",
)


class UnsupportedRequest(ValueError):
    """The request uses an operator this adapter does not connect to the model."""


class Impact(NamedTuple):
    """Ball position, incoming path direction and face normal to reproduce."""

    face_m: Array
    direction: Array
    normal: Array

    @property
    def ball_center_m(self) -> tuple[float, float, float]:
        centre = self.face_m + float(GOLF_BALL_RADIUS_M) * self.direction
        x, y, z = centre.tolist()
        return x, y, z

    @property
    def axes(self) -> tuple[Array, Array]:
        """Horizontal and upward unit axes perpendicular to the path."""
        across = np.cross(self.direction, (0.0, 0.0, 1.0))
        side = np.asarray(across / np.linalg.norm(across), dtype=np.float64)
        return side, np.asarray(np.cross(side, self.direction), dtype=np.float64)


class Loads(NamedTuple):
    """Allocated actuator torques and the root load the feet cannot supply."""

    torque_nm: Array
    root_n: Array

    @property
    def peaks_nm(self) -> Array:
        return np.abs(self.torque_nm).max(axis=0)


@dataclass(frozen=True, eq=False)
class SolvedCase:
    """Record, optional comparison bundle and the numbers behind the outcome."""

    record: SwingLibraryRecord
    bundle: SwingVariationBundle | None
    diagnostics: dict[str, Any]


def _halving(
    club: str, solve: Callable[[float], DeliveredHead], step_s: float
) -> HalvingReport:
    """Judge delivered heads with the WP-20 per-club limits."""

    def outcome(step: float) -> SwingOutcome:
        head = solve(step)
        return SwingOutcome(
            head.head_speed_mph,
            head.peak_strain,
            head.peak_joint_loads_nm,
            head.max_frequency_hz,
        )

    return timestep_halving(club, outcome, step_s)


def _azimuth_deg(normal: Array) -> float:
    return math.degrees(math.atan2(normal[1], normal[0]))


class FlexibleSwingSolver:
    """Compile the baseline model once and solve any number of requests."""

    def __init__(self, baseline: FlexibleBaseline) -> None:
        self.baseline = baseline
        self.chain = PassiveChain(baseline.spec_bytes)
        self.preview = baseline.preview()
        self.grid = SwingPhases(
            np.array([s.phase for s in self.preview.samples]),
            baseline.top,
            baseline.impact,
        )
        self.shaft = self.chain.spec["club"]["shaft"]
        frequency = self.max_frequency_hz(baseline.body_q[[0, baseline.impact]])
        self.step_s = STEP_FRACTION * step_limit_s(frequency)
        contact = self.chain.spec["contact"]["parameters"]
        self._friction = float(contact["static_friction"])
        self.reference = self._reference()

    # -- model geometry -----------------------------------------------------

    def _pose(self, body_q: Array) -> Array:
        """Specification-order coordinates with a straight shaft."""
        return np.concatenate((body_q, np.zeros(len(self.chain.shaft_names))))

    def _column(self, name: str) -> int:
        return self.chain.body_names.index(name)

    def max_frequency_hz(self, body_q: Array) -> float:
        """Highest shaft mode at the given poses with the body prescribed."""
        chain = self.chain
        stiffness = np.diag(chain.shaft_stiffness)
        block = np.ix_(chain.bend, chain.bend)
        squared = []
        for row in body_q:
            q = np.zeros(chain.nv)
            q[chain.body] = row
            mass, _ = chain.compute_mass_and_bias(q, np.zeros(chain.nv))
            squared.append(eigh(stiffness, mass[block], eigvals_only=True)[-1])
        return math.sqrt(max(squared)) / (2 * math.pi)

    def project(self, body_q: Array) -> Array:
        """Close the grip with the trail arm. Closed rows return unchanged."""
        bends = np.zeros((len(body_q), len(self.chain.shaft_names)))
        closed, _ = weld_consistent_track(
            self.chain.kinematics, self.chain.spec, np.hstack((body_q, bends))
        )
        return closed[:, : body_q.shape[1]]

    def _frames(self, body_q: Array, names: tuple[str, ...]) -> tuple[Array, Array]:
        """World rotations (n, k, 3, 3) and origins (n, k, 3) of named frames."""
        kin = self.chain.kinematics
        rows = [kin.body_poses(self._pose(q), names) for q in body_q]
        rotations = np.array([[row[n][0] for n in names] for row in rows])
        return rotations, np.array([[row[n][1] for n in names] for row in rows])

    def _geometry(self, body_q: Array) -> ArcGeometry:
        """Measure the hand path, clubhead path and downswing peak order."""
        rotations, origins = self._frames(body_q, (*SEQUENCE_FRAMES, "Clubhead"))
        times, top = self.baseline.time_s, self.baseline.top
        end = self.baseline.impact + 1
        peaks = []
        for k, segment in enumerate(KINEMATIC_SEGMENTS):
            turn = Rotation.from_matrix(rotations[:, k])
            speed = (turn[:-1].inv() * turn[1:]).magnitude() / np.diff(times)
            frame = top + int(np.argmax(speed[top:end]))
            peaks.append(
                SegmentKinematicPeak(
                    segment, math.degrees(speed[frame]), float(times[frame]), frame
                )
            )
        order = tuple(p.name for p in sorted(peaks, key=lambda p: p.peak_frame))
        pelvis, thorax, lead_arm, club = peaks
        sequence = KinematicSequenceMetrics(
            pelvis=pelvis,
            thorax=thorax,
            lead_arm=lead_arm,
            club=club,
            order=order,
            is_proximal_to_distal=order == KINEMATIC_SEGMENTS,
            thorax_proxy="model_spine_frame",
        )
        return ArcGeometry(origins[:, 3], origins[:, 4], sequence)

    def _channels(self, body_q: Array) -> SwingChannels:
        rotations, origins = self._frames(body_q, ("Hip", "Grip"))
        return SwingChannels(
            origins[:, 0],
            origins[:, 1],
            rotations[:, 1],
            body_q[:, self._column("LWInputX")],
            body_q[:, self._column("LFInput")],
        )

    # -- body path ----------------------------------------------------------

    def body_path(self, spec: SwingFamilySpec) -> tuple[Array, OperatorResult]:
        """Compose the operators and return the closed body samples."""
        neutral = SwingFamilySpec(club=spec.club)
        for name in (
            "lateral_shift_scale",
            "plane_tilt_deg",
            "lag_delta_deg",
            "face_rotation_scale",
        ):
            if getattr(spec, name) != getattr(neutral, name):
                raise UnsupportedRequest(f"No model projection for {name}")
        path = self.baseline.body_q

        def morph(_: SwingChannels, scale: float) -> SwingChannels:
            nonlocal path
            turn = np.zeros(path.shape[1])
            column = self._column(ARC_COORDINATE)
            turn[column] = path[self.baseline.top, column] - path[0, column]
            path = calibrate_arc(
                self.preview,
                scale=scale,
                direction=tuple(turn.tolist()),
                bracket=ARC_BRACKET,
                project=self.project,
                measure=self._geometry,
            ).body_q
            return self._channels(path)

        result = compose_operators(
            self.grid,
            self._channels(path),
            spec,
            project=lambda channels: channels,
            calibrate_arc=morph,
        )
        return path, result

    def placed_face(self, body_q: Array) -> tuple[Rotation, Array]:
        """World head rotation and face centre of one pose with a straight shaft."""
        kin, frame = self.chain.kinematics, face.FACE_FRAME
        rotation, origin = kin.body_poses(self._pose(body_q), [frame])[frame]
        centre = origin + rotation @ face.face_centre_in_frame(self.chain.spec)
        return Rotation.from_matrix(rotation), centre

    def trimmed(self, body_q: Array, trim: ImpactTrim) -> Array:
        """Move the impact face by a trunk and lead-arm correction.

        The correction grows from the top. Strike and azimuth follow the trim.
        Loft and lie are held softly against joint motion: letting them drift
        turns the bent tip away from the target, and holding them exactly pulls
        the trail arm to the end of its reach.
        """
        if trim == ImpactTrim():
            return body_q
        side, up = self.reference.axes
        columns = [self._column(name) for name in TRIM_JOINTS]
        native = body_q[self.baseline.impact]
        pose = native.copy()
        start, centre = self.placed_face(pose)
        goal = centre + (trim.x_mm * side + trim.y_mm * up) / 1e3
        turned = Rotation.from_rotvec([0, 0, math.radians(trim.face_deg)]) * start
        weights = np.array([1.0, 1.0, TRIM_STIFFNESS])

        def error(row: Array) -> Array:
            rotation, point = self.placed_face(row)
            return np.concatenate(
                (
                    TRIM_STIFFNESS * (point - goal),
                    weights * (rotation * turned.inv()).as_rotvec(),
                    TRIM_JOINT_WEIGHT * (row - native)[columns],
                )
            )

        for _ in range(30):
            residual = error(pose)
            jac = np.empty((residual.size, len(columns)))
            for k, column in enumerate(columns):
                probe = pose.copy()
                probe[column] += 1e-6
                jac[:, k] = (error(probe) - residual) / 1e-6
            step = np.linalg.lstsq(jac, residual, rcond=None)[0]
            pose[columns] -= step
            if np.abs(step).max() < 1e-8:
                break
        else:
            raise ValueError("Impact trim IK did not converge")
        phase, top, hit = self.grid.phase, self.grid.top, self.grid.impact
        window = ramp(phase, phase[top], phase[hit])
        moved = body_q + np.outer(window, pose - native)
        return self._follow(moved)

    def _follow(self, body_q: Array) -> Array:
        """Close the grip along the swing, seeding each sample from the last.

        The trail arm has more joints than the weld constrains. Closing each
        sample alone can pick another arm posture and jump between samples.
        """
        columns = [self._column(name) for name in TRAIL_ARM_WELD_COORDINATES]
        closed = body_q.copy()
        carried: Array = np.zeros(len(columns))
        for k in range(self.baseline.top + 1, len(closed)):
            closed[k, columns] += carried
            closed[k] = self.project(closed[k : k + 1])[0]
            correction = closed[k, columns] - body_q[k, columns]
            if np.abs(correction - carried).max() > MAX_CORRECTION_STEP_RAD:
                raise ValueError(f"The trail arm jumps at sample {k}")
            carried = correction
        return closed

    # -- dynamics -----------------------------------------------------------

    def replay(self, body_q: Array, alpha: float, step_s: float) -> PassiveResponse:
        return self.chain.respond(body_q, self.baseline.time_s / alpha, step_s)

    def _reference(self) -> Impact:
        """Place the ball on the baseline's own solved flexible face path."""
        run = self.replay(self.baseline.body_q, 1.0, self.step_s / 2)
        hit = self.baseline.impact
        velocity = CubicSpline(self.baseline.time_s, run.face_m)(
            self.baseline.time_s[hit], 1
        )
        return Impact(
            run.face_m[hit], velocity / np.linalg.norm(velocity), run.face_normal[hit]
        )

    def _crossing(self, run: PassiveResponse) -> tuple[Array, Array]:
        """Face centre and normal where the path crosses the impact plane."""
        ref = self.reference
        depth = (run.face_m - ref.face_m) @ ref.direction
        found = [
            k
            for k in range(self.baseline.top, len(depth) - 1)
            if depth[k] < 0 <= depth[k + 1]
        ]
        if not found:
            raise ValueError("The face never crosses the impact plane")

        def at(k: int, rows: Array) -> Array:
            s = depth[k] / (depth[k] - depth[k + 1])
            return (1 - s) * rows[k] + s * rows[k + 1]

        points = [at(k, run.face_m) - ref.face_m for k in found]
        best = int(np.argmin([np.linalg.norm(p) for p in points]))
        return points[best], at(found[best], run.face_normal)

    def impact_errors(
        self, run: PassiveResponse, alpha: float
    ) -> tuple[float, tuple[float, float], float]:
        """Return speed (mph), strike error (mm) and face error (deg).

        Speed is taken at first contact with a ball moved to the delivered
        strike point, so an off-centre trial still has a speed to steer by.
        The accepted trajectory must hit the real ball (see _strike).
        """
        miss, normal = self._crossing(run)
        side, up = self.reference.axes
        speed = self._speed_mph(run, alpha, run.face_m - miss)
        face = _azimuth_deg(normal) - _azimuth_deg(self.reference.normal)
        strike = (1e3 * float(miss @ side), 1e3 * float(miss @ up))
        return speed, strike, math.remainder(face, 360)

    def _speed_mph(self, run: PassiveResponse, alpha: float, path: Array) -> float:
        times = self.baseline.time_s / alpha
        hit = first_contact(
            times, path, self.baseline.top, self.reference.ball_center_m
        )
        velocity = CubicSpline(times, run.face_m)(hit.time_s, 1)
        return float(np.linalg.norm(velocity)) / MPH_TO_MPS

    def peak_strain(self, run: PassiveResponse) -> float:
        """Outer-fibre bending strain: section radius times bend per segment."""
        links, profile = self.shaft["n_links"], self.shaft["profile"]
        if self.shaft["torsion"]:
            raise ValueError("Strain is defined for the bending chain only")
        bends = run.q[:, self.chain.bend].reshape(len(run.q), links, 2)
        station = (np.arange(links) + 0.5) / links
        butt, tip = profile["butt_diameter_m"], profile["tip_diameter_m"]
        radius = (butt + (tip - butt) * station) / 2
        curvature = np.linalg.norm(bends, axis=2) * links / self.shaft["span_m"]
        return float((curvature * radius).max())

    def loads(self, run: PassiveResponse) -> Loads:
        """Minimum-effort torques over unilateral, friction-limited feet."""
        chain = self.chain
        rows = [
            frame_loads(
                chain,
                (run.q[i], run.v[i], run.a[i]),
                chain.contact_gaps_m(run.q[i]) <= CONTACT_GAP_M,
                self._friction,
            )
            for i in range(len(run.q))
        ]
        return Loads(
            np.array([r.torque_nm for r in rows]), np.array([r.root for r in rows])
        )

    # -- requests -----------------------------------------------------------

    def _settings(self, spec: SwingFamilySpec) -> GeometrySettings:
        fields = {
            "spec": spec,
            "shaft_model_id": self.baseline.shaft_model_id,
            "step_s": self.step_s,
            "strike_tolerance_mm": STRIKE_TOLERANCE_MM,
            "face_tolerance_deg": FACE_TOLERANCE_DEG,
            "max_offset_mm": MAX_OFFSET_MM,
            "max_angle_deg": MAX_ANGLE_DEG,
            "damping": TRIM_DAMPING,
        }
        if spec.target_chs_mph is None:
            return GeometrySettings.model_validate(fields)
        return DeliverySettings.model_validate(fields | {"bracket": TEMPO_BRACKET})

    def deliver(
        self, body_q: Array, spec: SwingFamilySpec, trials: list[dict[str, Any]]
    ) -> Delivery:
        """Close speed, strike and face. Every trial's numbers go into trials."""

        def replay(trim: ImpactTrim, alpha: float, step_s: float) -> DeliveredHead:
            path = self.trimmed(body_q, trim)
            run = self.replay(path, alpha, step_s)
            speed, strike, face = self.impact_errors(run, alpha)
            head = DeliveredHead(
                shaft_model="flexible",
                shaft_model_id=self.baseline.shaft_model_id,
                head_speed_mph=speed,
                strike_error_mm=strike,
                face_error_deg=face,
                peak_strain=self.peak_strain(run),
                peak_joint_loads_nm=tuple(self.loads(run).peaks_nm.tolist()),
                max_frequency_hz=self.max_frequency_hz(path[:: len(path) // 20]),
            )
            trials.append(
                {
                    "trim": trim.model_dump(),
                    "alpha": alpha,
                    "step_s": step_s,
                    "head_speed_mph": speed,
                    "strike_error_mm": strike,
                    "face_error_deg": face,
                    "peak_strain": head.peak_strain,
                }
            )
            return head

        settings = self._settings(spec)
        if isinstance(settings, DeliverySettings):
            return converge_delivery(settings, replay, _halving)
        return converge_at_tempo(settings, spec.tempo_scale or 1.0, replay, _halving)

    def limit_excess_deg(self, body_q: Array) -> dict[str, float]:
        """Largest excursion beyond each limited joint range, in degrees."""
        excess = {}
        for name, (low, high) in self.chain.spec["coordinate_ranges_deg"].items():
            angle = np.degrees(body_q[:, self._column(name)])
            beyond = max(low - angle.min(), angle.max() - high)
            if beyond > 0:
                excess[name] = float(beyond)
        return excess

    def solve(self, row: SwingLibraryRecord) -> SolvedCase:
        """Return completed data or a failed record. Neither is ever verified."""
        spec, base = row.requested_params, self.baseline
        if (
            spec.club != base.club
            or row.shaft_model_id != base.shaft_model_id
            or row.unretimed_ref_id != base.baseline_id
        ):
            raise ValueError("The request names another club, shaft or baseline")
        trials: list[dict[str, Any]] = []
        notes: dict[str, Any] = {"step_s": self.step_s, "trials": trials}
        if row.retiming_mode != "uniform":
            return _failed(row, notes, "unsupported: nonuniform retiming")
        try:
            path, operators = self.body_path(spec)
        except UnsupportedRequest as exc:
            return _failed(row, notes, f"unsupported: {exc}")
        except ValueError as exc:
            return _failed(row, notes, f"body_path: {exc}")
        try:
            done = self.deliver(path, spec, trials)
            body = self.trimmed(path, done.trim)
            alpha = done.achieved_retiming_alpha
            run = self.replay(body, alpha, self.step_s / 2)
            bundle, loads = self._bundle(row, body, run, alpha)
        except (DeliveryFailure, ValueError) as exc:
            return _failed(row, notes, f"delivery: {exc}")
        excess = self.limit_excess_deg(body)
        root = np.abs(loads.root_n).max(axis=0)
        names = [self.chain.coordinate_order[i] for i in self.chain.actuated_indices]
        notes |= {
            "alpha": alpha,
            "trim": done.trim.model_dump(),
            "head": done.head.model_dump(),
            "halving": asdict(done.report),  # type: ignore[call-overload]
            "joint_limit_excess_deg": excess,
            "root_residual_force_n": float(root[:3].max()),
            "root_residual_moment_nm": float(root[3:].max()),
            "peak_joint_torque_nm": dict(
                zip(names, loads.peaks_nm.tolist(), strict=True)
            ),
        }
        achieved = AchievedParams.model_validate(
            operators.achieved_params.model_dump()
            | {
                "achieved_chs_mph": bundle.achieved_chs_mph,
                "peak_wrist_torque_nm": max(
                    peak
                    for name, peak in zip(names, loads.peaks_nm.tolist(), strict=True)
                    if name.startswith(("LW", "RW"))
                ),
                "max_force_residual_n": notes["root_residual_force_n"],
                "max_moment_residual_nm": notes["root_residual_moment_nm"],
            }
        )
        reason = _limiting(excess, notes)
        record = SwingLibraryRecord.model_validate(
            row.model_dump()
            | {
                "execution_status": "completed",
                "validity_badge": "diagnostic_failed" if reason else "unverified",
                "limiting_constraint": reason,
                "achieved_params": achieved.model_dump(),
                "achieved_retiming_alpha": alpha,
                "provenance_hash": self._provenance(row, bundle),
            }
        )
        return SolvedCase(record, bundle, notes)

    def _bundle(
        self,
        row: SwingLibraryRecord,
        body: Array,
        run: PassiveResponse,
        alpha: float,
    ) -> tuple[SwingVariationBundle, Loads]:
        """Require contact with the real ball, then attach states and loads."""
        base = self.baseline
        times = base.time_s / alpha
        ball = self.reference.ball_center_m
        hit = first_contact(times, run.face_m, base.top, ball)
        loads = self.loads(run)
        clock = tuple(times.tolist())
        phase = normalized_phase(clock, top_index=base.top, impact_index=hit.index)
        samples = tuple(
            SwingSample(
                time_s=clock[i],
                phase=phase[i],
                body_q=tuple(body[i].tolist()),
                shaft_q=tuple(run.q[i, self.chain.bend].tolist()),
                loads=SwingLoads(joint_torques_nm=tuple(loads.torque_nm[i].tolist())),
            )
            for i in range(len(clock))
        )
        bundle = SwingVariationBundle(
            schema_version="1.0",
            bundle_id=row.record_id,
            baseline_id=base.baseline_id,
            shaft_model="flexible",
            shaft_model_id=base.shaft_model_id,
            spec_hash=row.requested_params.content_sha256(),
            # A synthetic body path stays a fixture however it was solved.
            source="fixture" if base.source == "fixture" else "solver",
            validity=ValidityStatus.MODEL_DEPENDENT,
            arc_length_scale=row.requested_params.arc_length_scale,
            achieved_chs_mph=self._speed_mph(run, alpha, run.face_m),
            failure_reason=None,
            samples=samples,
            top_index=base.top,
            impact_index=hit.index,
        )
        return bundle, loads

    def _provenance(self, row: SwingLibraryRecord, bundle: SwingVariationBundle) -> str:
        parts = (
            row.content_sha256(),
            self.baseline.content_sha256(),
            self.step_s,
            bundle.content_sha256(),
        )
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def _limiting(excess: dict[str, float], notes: dict[str, Any]) -> str | None:
    """Name every necessary physics check that failed, with its number."""
    failed = []
    if excess:
        name = max(excess, key=lambda key: excess[key])
        failed.append(f"joint_limit: {name} {excess[name]:.1f} deg over")
    force, moment = notes["root_residual_force_n"], notes["root_residual_moment_nm"]
    if max(force, moment) > ROOT_TOLERANCE:
        failed.append(f"root_balance: {force:.3g} N, {moment:.3g} N m unsupported")
    return "; ".join(failed) or None


def _failed(row: SwingLibraryRecord, notes: dict[str, Any], reason: str) -> SolvedCase:
    record = SwingLibraryRecord.model_validate(
        row.model_dump()
        | {
            "execution_status": "solver_failed",
            "validity_badge": "diagnostic_failed",
            "limiting_constraint": reason,
        }
    )
    return SolvedCase(record, None, notes | {"failure": reason})
