"""Lane configuration, capture stance detection, and kinematic bounds."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.shared.python.engine_core.engine_availability import is_engine_available
from src.shared.python.motion_matching import posture_metrics as post
from src.shared.python.motion_matching.club_face_target import merge_axis_targets
from src.shared.python.motion_matching.club_observability import (
    FaceObservability,
    audit_face_observability,
)
from src.shared.python.motion_matching.contact_law import GroundPlane
from src.shared.python.motion_matching.full_body_ik import BaseFullBodyIK
from src.shared.python.motion_matching.knee_axial_rotation import knee_axial_bounds_rad
from src.shared.python.motion_matching.pipeline.address_feet import planted_stance
from src.shared.python.motion_matching.pipeline.plant import (
    MatchingPlant,
    get_plant,
)
from src.shared.python.motion_matching.ground_support import (
    calibrate_ground_height,
    capture_to_native_world,
)
from src.shared.python.motion_matching.pipeline.constants import (
    BOUND_WIDENING,
    CALIBRATION_STRIDE,
    CONTACT_STIFFNESS_N_M,
    DEFAULT_IK_RESTART_POLICY,
    ELBOW_PIT_MARKERS,
    ELBOW_PIT_WEIGHT,
    HEAD_MARKER_WEIGHT,
    IK_RESTART_POLICIES,
    IK_UNBOUNDED,
    LEG_LABELS,
    POSTURE_PRIOR_COORDINATES,
    PRIOR,
    RESTART_MAX_JOINT_SPEED_RAD_S,
    SPIN_COORDINATES,
    SPIN_PRIOR,
    STANCE_TOLERANCE_M,
    TOE_SPHERES,
    TOE_STANDOFF_M,
    TRACKING_CUTOFF_HZ,
    TRAJECTORY_RESTART_MARGIN_M,
    TRAJECTORY_RESTART_THRESHOLD_M,
    TRAJECTORY_RESTARTS,
    WRIST_COORDINATES,
    rate_from_times,
    square_forefoot_seeds,
)
from src.shared.python.motion_matching.pipeline.marker_selection import (
    base_leg_seeds,
)
from src.shared.python.motion_matching.range_of_motion import (
    HUMAN_RANGES_DEG,
    LOWER_LIMB_RANGES_DEG,
)
from src.shared.python.motion_matching.tour_capture_contract import (
    MARKER_SEGMENTS,
    TourCapture,
    load_tour_capture,
)


def stance_spheres(
    points: np.ndarray, valid: np.ndarray, labels: tuple[str, ...]
) -> list[tuple[str, ...]]:
    """Per frame, the contact spheres judged to be on the ground from marker heights.

    Preconditions:
    - ``points`` must be a 3D float array of shape (frames, markers, 3).
    - ``valid`` must be a 2D boolean array of shape (frames, markers).
    - ``labels`` must have length matching the second dimension of ``points``.

    Postcondition: returns a list of sphere name tuples of length ``frames``.
    """
    if points.ndim != 3 or points.shape[2] != 3:
        raise ValueError("points must be a 3D array of shape (frames, markers, 3)")
    if valid.shape != points.shape[:2]:
        raise ValueError("valid shape must match points (frames, markers)")
    if len(labels) != points.shape[1]:
        raise ValueError("labels length must match points markers count")

    heights = np.where(valid, points[:, :, 2], np.nan)
    low = np.where(
        np.isfinite(heights), heights - heights[0] < STANCE_TOLERANCE_M, False
    )

    def column(label: str) -> np.ndarray:
        return (
            low[:, labels.index(label)]
            if label in labels
            else np.zeros(points.shape[0], dtype=bool)
        )

    out: list[tuple[str, ...]] = []
    for k in range(points.shape[0]):
        pinned: list[str] = []
        for side in ("r", "l"):
            prefix = side.upper()
            if column(f"{prefix}AnkleOut")[k]:
                pinned.append(f"heel_{side}")
            if column(f"{prefix}ToeIn")[k] and column(f"{prefix}ToeOut")[k]:
                pinned.append(f"forefoot_{side}")
                pinned.append(f"toe_{side}")
        out.append(tuple(pinned))
    return out


def add_toe_spheres(document: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``document`` with toe spheres."""
    if "contact" not in document:
        raise ValueError("document must contain a 'contact' block")
    contact = dict(document["contact"])
    stiffness = (
        contact["parameters"]["stiffness_n_m"]
        if "subject" in document
        else CONTACT_STIFFNESS_N_M
    )
    contact["parameters"] = {**contact["parameters"], "stiffness_n_m": stiffness}
    names = {sphere["name"] for sphere in contact["spheres"]}
    extra = [
        {"name": n, "body": b, "position_m": list(p), "radius_m": r}
        for n, (b, p, r) in TOE_SPHERES.items()
        if n not in names
    ]
    contact["spheres"] = list(contact["spheres"]) + extra
    out = dict(document)
    out["contact"] = contact
    prov = str(document.get("provenance", ""))
    out["provenance"] = (
        f"{prov} | toe contact spheres added on calcanei; stiffness {stiffness:.0e} N/m"
    )
    return out


FOOT_WIDTH_STEMS = ("heel", "forefoot")
TORSION_TRANSITION_RAD_S = 0.5


def add_foot_width_spheres(
    document: dict[str, Any],
    half_width_m: float,
    torsional_patch_m: float | None = None,
) -> dict[str, Any]:
    """Return a copy of ``document`` whose feet are wide, not a centre line (#11671).

    The heel and forefoot spheres get a lateral pair at ``+/- half_width_m``
    along the calcaneus z axis (named ``<stem>_zp_<side>`` and
    ``<stem>_zn_<side>``, so a foot side is still the name suffix). With three
    spheres on one line a foot has no lateral or torsional support; the pair
    turns the line into a sole. ``torsional_patch_m`` additionally records a
    spin-friction patch radius that engines apply as a moment about the ground
    normal at every loaded sphere.

    Preconditions: ``half_width_m`` finite and positive; ``torsional_patch_m``
    ``None`` or finite and nonnegative. Postconditions: the input is unchanged;
    applying the function twice with the same width equals applying it once.
    """
    if not np.isfinite(half_width_m) or half_width_m <= 0:
        raise ValueError("half_width_m must be finite and positive")
    if torsional_patch_m is not None and (
        not np.isfinite(torsional_patch_m) or torsional_patch_m < 0
    ):
        raise ValueError("torsional_patch_m must be None or finite and nonnegative")
    if "contact" not in document:
        raise ValueError("document must contain a 'contact' block")
    contact = dict(document["contact"])
    spheres = list(contact["spheres"])
    names = {sphere["name"] for sphere in spheres}
    for sphere in list(spheres):
        stem, _, side = sphere["name"].rpartition("_")
        if stem not in FOOT_WIDTH_STEMS or side not in ("r", "l"):
            continue
        for tag, sign in (("zp", 1.0), ("zn", -1.0)):
            name = f"{stem}_{tag}_{side}"
            if name in names:
                continue
            position = list(sphere["position_m"])
            position[2] = position[2] + sign * float(half_width_m)
            spheres.append({**sphere, "name": name, "position_m": position})
    contact["spheres"] = spheres
    note = f"foot width +/-{half_width_m * 1e3:.0f} mm on heel and forefoot"
    out = dict(document)
    out["contact"] = contact
    prov = str(document.get("provenance", ""))
    out["provenance"] = prov if note in prov else f"{prov} | {note}"
    if torsional_patch_m is not None:
        out = add_torsional_friction(out, torsional_patch_m)
    return out


def add_torsional_friction(
    document: dict[str, Any], patch_radius_m: float
) -> dict[str, Any]:
    """Return a copy of ``document`` whose contact spheres resist spinning (#11671).

    Records ``contact.torsion`` so the MuJoCo adapter applies a spin-friction
    moment ``-mu f_n r tanh(w_n / w0)`` about the ground normal at every loaded
    sphere. It changes no geometry, so a fitted pre-impact trajectory stays valid.

    Preconditions: ``patch_radius_m`` finite and nonnegative.
    """
    if not np.isfinite(patch_radius_m) or patch_radius_m < 0:
        raise ValueError("torsional_patch_m must be None or finite and nonnegative")
    if "contact" not in document:
        raise ValueError("document must contain a 'contact' block")
    out = dict(document)
    out["contact"] = {
        **document["contact"],
        "torsion": {
            "patch_radius_m": float(patch_radius_m),
            "transition_rad_s": TORSION_TRANSITION_RAD_S,
        },
    }
    note = f"torsional patch {patch_radius_m * 1e3:.0f} mm"
    prov = str(document.get("provenance", ""))
    out["provenance"] = prov if note in prov else f"{prov} | {note}"
    return out


def expand_stance_for_width(
    stance: Sequence[Sequence[str]], sphere_names: Sequence[str]
) -> list[tuple[str, ...]]:
    """Pin the lateral foot-width spheres wherever their centre-line sphere is pinned.

    Without this the IK keeps the heel and forefoot on the ground but may tilt
    the sole, so a lateral sphere hangs in the air or digs in and the plant
    rolls the foot (#11671). Postcondition: every output frame contains its
    input frame, plus the existing ``<stem>_zp_<side>`` / ``<stem>_zn_<side>``
    siblings of each pinned heel or forefoot sphere.
    """
    available = set(sphere_names)
    out: list[tuple[str, ...]] = []
    for frame in stance:
        pinned = list(frame)
        for name in frame:
            stem, _, side = name.rpartition("_")
            if stem not in FOOT_WIDTH_STEMS:
                continue
            for tag in ("zp", "zn"):
                sibling = f"{stem}_{tag}_{side}"
                if sibling in available and sibling not in pinned:
                    pinned.append(sibling)
        out.append(tuple(pinned))
    return out


def fitted_grip(document: dict[str, Any]) -> bool:
    """True when the document's hands carry a grip identified from motion.

    With ``subject.grip_provenance`` (HRG-GR2, #13203) only a parameter whose
    source is ``rom_set_identified`` counts: a declared or default grip has
    nonzero rotations too but is not a fit, so it must not inherit the
    fitted-grip lane behaviour. A document without provenance (every spec
    built before GR2) keeps the legacy rule, a nonzero rotation.
    """
    subject = document.get("subject", {})
    provenance = subject.get("grip_provenance")
    if provenance is not None:
        return any(v == "rom_set_identified" for v in provenance.values())
    rotation = subject.get("grip_rotation_deg") or {}
    return any(abs(v) > 0 for angles in rotation.values() for v in angles)


def document_bounds(document: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """Radian IK bounds declared by an anthropometric document."""
    ranges = document.get("coordinate_ranges_deg", {})
    for name, (lo, hi) in ranges.items():
        if lo >= hi:
            raise ValueError(
                f"ranges low < high violated for coordinate {name}: [{lo}, {hi}]"
            )
    return {
        name: (float(np.radians(lo)), float(np.radians(hi)))
        for name, (lo, hi) in ranges.items()
        if name not in IK_UNBOUNDED and not name.endswith(("_r", "_l"))
    }


def wrist_bounds() -> dict[str, tuple[float, float]]:
    """Human wrist and forearm ranges as radian IK bounds."""
    return {
        name: (float(np.radians(lo)), float(np.radians(hi)))
        for name, (lo, hi) in HUMAN_RANGES_DEG.items()
        if name in WRIST_COORDINATES
    }


def document_seed(
    document: dict[str, Any],
    kin: Any,
    candidate: dict[str, Any] | None = None,
) -> np.ndarray:
    """Start pose: the document's address seed (anthropometric geometry) or
    the qualified candidate's coordinates (native geometry)."""
    q = np.zeros(len(kin.coordinate_order))
    seed = document.get("address_seed_deg")
    if candidate is not None:
        for name, value in zip(
            candidate["coordinate_names"], candidate["q0"], strict=True
        ):
            if seed is None or name.startswith(("Translation", "HipInput")):
                q[kin.coordinate_order.index(name)] = value
    for name, value in (seed or {}).items():
        q[kin.coordinate_order.index(name)] = float(np.radians(value))
    return q


def configure_lane(lane: Lane, document: dict[str, Any]) -> None:
    """Document-dependent solver settings: declared ranges, the spin priors and
    address constraints of anthropometric documents, full head weight when a
    neck carries the head."""
    lane.bounds |= document_bounds(document) | knee_axial_bounds_rad(document)
    if "address_seed_deg" in document:
        lane.anthropometric = True
        lane.prior_weights = dict.fromkeys(SPIN_COORDINATES, SPIN_PRIOR)
    if "NeckInputZ" in document.get("coordinate_order", ()):
        lane.marker_weights = {}


#: Shoulder-girdle coordinates and the widest symmetric range every document
#: girdle range contains (the narrowest document limit is 20 degrees).
GIRDLE_COORDINATES: tuple[str, ...] = tuple(
    f"{s}ScapInput{a}" for s in ("L", "R") for a in ("X", "Y")
)
GIRDLE_RANGE_MAX_DEG: float = 20.0


def trajectory_weld_options(lane: Lane) -> dict[str, Any]:
    """Weight translation separately from rotation on the seated iron swing."""
    if getattr(lane, "seated_iron", False) is not True:
        return {}
    return {
        "redistribute_bounds": True,
        "closure_weight": 400.0,
        "closure_rotation_weight": 100.0,
    }


class Lane:
    """Capture, ground, stance and bounds shared by every stage."""

    #: Re-solve bounded LM steps only on the selected seated iron trajectory.
    seated_iron: bool = False
    #: How the tracking reference crossed impact (#16082 Option B); set by
    #: ``smooth_lane``.
    impulse_ramp_report: dict[str, Any] | None = None
    #: Opt-in for that ramp; off until reference and plant latch agree (#16131).
    impulse_ramp_enabled: bool = False
    #: Sole height the address IK pulls to (#16386): 10 mm for a teed
    #: driver, zero (ground contact) for every other club.
    club_sole_clearance_m: float = 0.0

    def __init__(
        self,
        labels: tuple[str, ...] | None = None,
        c3d: Path | str | None = None,
        *,
        capture: TourCapture | None = None,
        plant: MatchingPlant | None = None,
    ) -> None:
        self.plant = plant
        if capture is not None:
            self.c3d = Path(c3d) if c3d is not None else Path("synthetic.c3d")
            c = capture.subset(labels) if labels is not None else capture
            self.labels = tuple(c.labels)
        elif c3d is not None:
            self.c3d = Path(c3d)
            if labels is None:
                raise ValueError("labels must be provided with c3d")
            self.labels = tuple(labels)
            c = load_tour_capture(self.c3d).subset(self.labels)
        else:
            raise ValueError("Either c3d or capture must be provided")

        self.points = capture_to_native_world(c.points_m)
        self.valid = c.valid.copy()
        self.times = np.asarray(c.time_s, dtype=float)
        self.frames = int(c.frames)
        self.ground_cal = calibrate_ground_height(
            self.points,
            self.valid,
            self.labels,
            LEG_LABELS[4:],
            standoff_m=TOE_STANDOFF_M,
        )
        self.ground = GroundPlane(
            normal=(0.0, 0.0, 1.0), height_m=self.ground_cal.height_m
        )
        self.stance = stance_spheres(self.points, self.valid, self.labels)
        self.bounds = {
            f"{joint}_{side}": (
                float(np.radians(lo * BOUND_WIDENING)),
                float(np.radians(hi * BOUND_WIDENING)),
            )
            for joint, (lo, hi) in LOWER_LIMB_RANGES_DEG.items()
            for side in ("r", "l")
        }
        self.calibration_frames = list(range(0, self.frames, CALIBRATION_STRIDE))
        self.marker_weights = {
            label: HEAD_MARKER_WEIGHT
            for label in MARKER_SEGMENTS["head"]
            if label in self.labels
        }
        self.prior_weights: dict[str, float] = {}
        self.anthropometric = False
        # Soft head-gaze residual (OSV-3, #11729); 0 keeps markers faithful.
        self.gaze_weight = 0.0
        self.gaze_face_offset_m = 0.0
        self.gaze_axis_targets_cache: list[Any] | None = None
        self.gaze_plan: Any = None
        #: Address toe-out targets (OSV-4); None keeps the legacy behaviour.
        self.feet: Any = None
        #: Leg seeds the document carries (#15296); None: built-in LEG_SEEDS.
        self.document_leg_seeds: Mapping[str, Any] | None = None
        #: Address knee-flexion targets (R4, #12684); None keeps the legacy fit.
        self.knees: Any = None
        #: Per-frame club-face orientation targets (OSV-10); None: marker-only.
        self.face_targets: list[dict[str, Any] | None] | None = None
        self.face_weight = 0.0
        #: Why a requested face residual is unavailable (#12030); None if not.
        self.face_unavailable_reason: str | None = None
        #: Face-angle observability audit of the capture (#10382); None until run.
        self.face_observability: FaceObservability | None = None
        #: Restart policy of the full-capture trajectory solve (#12042).
        self.restart_policy = DEFAULT_IK_RESTART_POLICY
        #: Weight of the address-pose posture prior (#12042); 0 disables it.
        self.posture_prior_weight = 0.0
        #: Iteration cap of each full-capture pose solve; None keeps the solver's.
        self.ik_iterations: int | None = None
        self.stance_slide = False
        #: Address pose targets of the bundle stage (#15296): ``{coordinate:
        #: (target_rad, weight)}`` on the first frame of the full-capture solve.
        self.address_pose_prior: dict[str, tuple[float, float]] = {}
        #: Soft stance anchor keywords of the full-capture solve (#15296).
        self.stance_anchor: dict[str, float] = {}
        self.girdle_range_deg: float | None = None
        self.spin_prior_override: float | None = None
        #: Last pre-contact capture frame (GCV-20); the reference low-pass is
        #: split there. None filters across impact (no club triad observed).
        self.impact_index: int | None = None
        self.impact_split_reason = "not computed"
        self.ball_impact: Any = None  # ImpactForce plan (GCV-20)
        self.impact_time_s: float | None = None
        #: Release-preserving pre-contact tracking cutoff (GCV-20); None keeps
        #: the base cutoff on both sides of impact.
        self.pre_contact_cutoff_hz: float | None = None
        self.release_cutoff: dict[str, Any] | None = None
        #: Thorax / shoulder-girdle turn split (#12042 slice 7); off until set.
        self.thorax_targets: list[dict[str, Any] | None] | None = None
        self.thorax_weight = 0.0
        self.split_marker_weights: dict[str, float] = {}
        self.shoulder_girdle_weight = 1.0

    def set_restart_policy(self, policy: str) -> None:
        """Select the trajectory IK restart policy (#12042), one of
        ``IK_RESTART_POLICIES``. It applies to full-capture solves only;
        calibration subsets keep the legacy restarts. Raises ``ValueError``
        for an unknown policy."""
        if policy not in IK_RESTART_POLICIES:
            known = ", ".join(IK_RESTART_POLICIES)
            raise ValueError(f"Unknown restart policy {policy!r}; expected {known}")
        self.restart_policy = policy

    def set_trajectory_convergence(
        self, iterations: int | None, spin_prior_weight: float | None
    ) -> None:
        """Opt-in convergence settings of the full-capture solve (#15296).

        ``iterations`` caps each frame's pose solve (the solver's own cap of 60
        stops fast frames short of their optimum); ``spin_prior_weight``
        replaces the weight that ties each spin coordinate to the previous
        frame (at 360 Hz the document's weight makes fast forearm rotation
        lag). ``None`` leaves either unchanged. Raises ``ValueError`` for a
        cap under 1 or a negative weight.
        """
        if iterations is not None and iterations < 1:
            raise ValueError(f"trajectory IK iterations must be >= 1, got {iterations}")
        if spin_prior_weight is not None and not spin_prior_weight >= 0:
            raise ValueError(f"spin prior weight must be >= 0, got {spin_prior_weight}")
        self.ik_iterations = iterations
        self.spin_prior_override = spin_prior_weight
        if spin_prior_weight is not None:
            self.prior_weights = dict.fromkeys(self.prior_weights, spin_prior_weight)

    def restart_settings(self, consecutive: bool = True) -> dict[str, Any]:
        """``solve_trajectory`` restart keywords for the active policy.

        ``consecutive`` is False for strided calibration subsets, whose frames
        are not one sample apart, so the joint-speed bound does not apply.
        """
        policy = self.restart_policy if consecutive else "free"
        capped = consecutive and self.ik_iterations is not None
        return ({"iterations": self.ik_iterations} if capped else {}) | {
            "restarts": 0 if policy == "off" else TRAJECTORY_RESTARTS,
            "restart_threshold_m": TRAJECTORY_RESTART_THRESHOLD_M,
            "restart_margin_m": TRAJECTORY_RESTART_MARGIN_M,
            "restart_max_step_rad": (
                RESTART_MAX_JOINT_SPEED_RAD_S / self.rate_hz
                if policy == "continuous"
                else None
            ),
            "restart_anchor_prior": policy in ("anchored", "stable", "continuous"),
            "restart_seed_per_frame": policy in ("seeded", "stable"),
        }

    def posture_prior(
        self, kin: BaseFullBodyIK, q_address: np.ndarray
    ) -> dict[str, tuple[float, float]] | None:
        """Address-pose posture prior on ``POSTURE_PRIOR_COORDINATES`` the
        model has (#12042); None while ``posture_prior_weight`` is 0."""
        weight = float(self.posture_prior_weight)
        if not np.isfinite(weight) or weight < 0:
            raise ValueError(f"posture prior weight must be >= 0, got {weight}")
        if weight == 0:
            return None
        order = tuple(kin.coordinate_order)
        return {
            name: (float(q_address[order.index(name)]), weight)
            for name in POSTURE_PRIOR_COORDINATES
            if name in order
        }

    def set_girdle_range(self, range_deg: float | None) -> None:
        """Bound ``GIRDLE_COORDINATES`` to +/- ``range_deg`` about neutral
        (#15296, off by default) in every solve that reads the lane's bounds.

        Unbounded, the girdle absorbs the static gap between the skeleton and
        the shoulder markers (the trail shoulder joint sat about 105 mm from
        neutral all swing); bounded, the marker offsets and the thorax take it.
        The range must lie inside every document girdle range, so it can only
        tighten: raises ``ValueError`` outside ``(0, GIRDLE_RANGE_MAX_DEG]``.
        """
        if range_deg is None:
            return
        if not 0.0 < range_deg <= GIRDLE_RANGE_MAX_DEG:
            raise ValueError(
                f"girdle range must be in (0, {GIRDLE_RANGE_MAX_DEG}] deg, "
                f"got {range_deg}"
            )
        self.girdle_range_deg = float(range_deg)
        limit = float(np.radians(range_deg))
        self.bounds |= dict.fromkeys(GIRDLE_COORDINATES, (-limit, limit))

    def stance_settings(self, consecutive: bool = True) -> dict[str, Any]:
        """Stance keywords of a solve. With ``stance_slide`` (#15296, off by
        default) the full-capture solve keeps the stance spheres on the ground
        but does not anchor them where they first touched: the anchor is 100
        times stiffer than a marker and the capture's feet roll and pivot by
        10 to 25 mm in the downswing. Calibration subsets stay planted."""
        stance = planted_stance(self)
        if not consecutive:
            return stance
        if not self.stance_slide:
            return stance | self.stance_anchor
        return stance | {"plant_stance": False, "anchor_stance_at_init": False}

    def set_stance_anchor(self, weight: float | None, slide_mm: float | None) -> None:
        """Soften the stance anchor of the full-capture solve and of its
        consistency re-solve (#15296, off by default): ``weight`` is that of a
        planted sphere's in-plane slide (1 is a marker; the legacy anchor is
        the ground weight, 100) and ``slide_mm`` the slide left free of it. The
        sphere stays on the ground at the ground weight either way; a sphere
        the capture lifts is released as before. With ``stance_slide`` the
        first solve has no anchor and only the re-solve is softened.
        Raises ``ValueError`` on a negative or non-finite value."""
        given = {"anchor_weight": weight, "anchor_slide_m": slide_mm}
        for value in given.values():
            if value is not None and not (np.isfinite(value) and value >= 0):
                raise ValueError(
                    f"stance anchor weight and slide must be finite and >= 0: {given}"
                )
        scale = {"anchor_weight": 1.0, "anchor_slide_m": 1e-3}
        self.stance_anchor = {
            key: scale[key] * float(value)
            for key, value in given.items()
            if value is not None
        }

    def address_pose_frames(
        self, frames: Sequence[int] | None
    ) -> list[dict[str, tuple[float, float]] | None] | None:
        """``address_pose_prior`` on the first frame of a full-capture solve;
        ``None`` without targets or for a calibration subset."""
        if frames is not None or not self.address_pose_prior:
            return None
        rest: list[dict[str, tuple[float, float]] | None] = [None] * (self.frames - 1)
        return [dict(self.address_pose_prior), *rest]

    def convergence_report(self) -> dict[str, Any]:
        """Receipt block of ``set_trajectory_convergence``; empty when not opted in."""
        opted = {
            "iterations": self.ik_iterations,
            "spin_prior_weight": self.spin_prior_override,
            "free_stance_slide": True if self.stance_slide else None,
            "stance_anchor_weight": self.stance_anchor.get("anchor_weight"),
            "stance_slide_mm": (
                None
                if "anchor_slide_m" not in self.stance_anchor
                else 1e3 * self.stance_anchor["anchor_slide_m"]
            ),
            "girdle_range_deg": self.girdle_range_deg,
        }
        return {key: value for key, value in opted.items() if value is not None}

    def restart_report(self) -> dict[str, Any]:
        """Receipt block naming the restart policy and its bound (#12042)."""
        settings = self.restart_settings()
        step = settings["restart_max_step_rad"]
        return {
            "policy": self.restart_policy,
            "restarts": settings["restarts"],
            "threshold_m": settings["restart_threshold_m"],
            "margin_m": settings["restart_margin_m"],
            "max_joint_speed_rad_s": (
                RESTART_MAX_JOINT_SPEED_RAD_S if step is not None else None
            ),
            "max_step_rad": step,
            "anchor_prior": settings["restart_anchor_prior"],
            "seed_per_frame": settings["restart_seed_per_frame"],
            "posture_prior_weight": float(self.posture_prior_weight),
        }

    def set_face_targets(
        self,
        attachments: Mapping[str, tuple[str, Sequence[float]]],
        spec: Mapping[str, Any],
        weight: float,
    ) -> None:
        """Enable the face-orientation residual (OSV-10, #11759) for the
        trajectory and consistency solves, from the calibrated head-triad
        ``attachments`` and the document's rendered face. Raises
        ``ValueError``/``TypeError`` for a negative or non-numeric weight."""
        from src.shared.python.motion_matching.club_face_target import (
            TriadShapeMismatchError,
            face_axis_targets,
            triad_offsets,
            validate_face_weight,
        )

        validate_face_weight(weight)
        self.face_weight = float(weight)
        self.face_observability = audit_face_observability(
            self.points, self.valid, self.labels, triad_offsets(attachments)
        )
        self.face_unavailable_reason = None
        try:
            targets = face_axis_targets(
                self.points, self.valid, self.labels, attachments, spec, weight=weight
            )
        except TriadShapeMismatchError as exc:
            # Triad offsets of another club: never fake a face target (#12030).
            self.face_targets = None
            self.face_unavailable_reason = str(exc)
            return
        self.face_targets = targets if any(targets) else None

    def set_club_targets(
        self,
        attachments: Mapping[str, tuple[str, Sequence[float]]],
        spec: Mapping[str, Any],
        face_weight: float,
    ) -> None:
        """Face-orientation targets (OSV-10) and the capture impact (GCV-20).

        Precondition: ``spec`` carries a club body; otherwise ``ValueError``
        names the spec source before any target is built (#12702).
        """
        from src.shared.python.motion_matching.club_face_target import (
            require_club_assembly,
        )

        require_club_assembly(spec)
        self.set_face_targets(attachments, spec, face_weight)
        self.set_impact_split(attachments, spec)

    def set_impact_split(
        self,
        attachments: Mapping[str, tuple[str, Sequence[float]]],
        spec: Mapping[str, Any],
    ) -> None:
        """Locate impact in the capture so smoothing does not cross it (GCV-20,
        #11767). Impact is the capture face centre's ball passage; when the
        club triad cannot be observed the split is unavailable and the reason
        is kept for the receipt (never a guessed frame)."""
        from src.shared.python.motion_matching.club_face_target import capture_impact
        from src.shared.python.motion_matching.impact_force import (
            PASSAGE_ARM_LEAD_S,
            ImpactForce,
        )

        try:
            hit = capture_impact(
                self.times, self.points, self.valid, self.labels, attachments, spec
            )
            # Armed before the capture impact; the replay's own face passage
            # starts the contact (``ImpactForce.at_address``).
            self.ball_impact = ImpactForce.for_spec(
                spec,
                t_start_s=max(hit.time_s - PASSAGE_ARM_LEAD_S, float(self.times[0])),
                swing_span_s=(float(self.times[0]), float(self.times[-1])),
                ball_centre_m=hit.ball_centre_m,
            )
            self.impact_time_s = hit.time_s
        except ValueError as exc:
            self.impact_index = None
            self.ball_impact = None
            self.impact_time_s = None
            self.impact_split_reason = f"unavailable: {exc}"
        else:
            self.impact_index = hit.frame_index
            self.impact_split_reason = "capture face-centre ball passage"

    def select_release_cutoff(
        self, kin: Any, spec: Mapping[str, Any], q_ref: np.ndarray
    ) -> None:
        """Pick the pre-contact tracking cutoff that keeps the reference's
        late release (GCV-20, #11767; DESIGN_DECISIONS section 11).

        Needs the capture impact split; without it, or when the reference's
        clubhead never passes the ball, the base cutoff stays and the reason
        is kept for the receipt.
        """
        from src.shared.python.motion_matching.club_face_target import (
            model_face_centres,
        )
        from src.shared.python.motion_matching.pipeline.release_cutoff import (
            release_preserving_cutoff,
        )

        self.pre_contact_cutoff_hz = None
        if self.impact_index is None:
            self.release_cutoff = {"source": "no impact split"}
            return
        try:
            result = release_preserving_cutoff(
                self.times,
                q_ref,
                self.impact_index,
                lambda q: model_face_centres(kin, q, spec),
                base_cutoff_hz=TRACKING_CUTOFF_HZ,
            )
        except ValueError as exc:
            self.release_cutoff = {"source": f"unavailable: {exc}"}
            return
        self.pre_contact_cutoff_hz = result.cutoff_hz
        self.release_cutoff = result.to_record()

    def impact_split_report(self) -> dict[str, Any]:
        """Receipt block describing where the reference low-pass is split."""
        report: dict[str, Any] = {"source": self.impact_split_reason}
        if self.impact_index is not None:
            report["frame"] = self.impact_index
            report["time_s"] = float(self.times[self.impact_index] - self.times[0])
        if self.impact_time_s is not None:
            report["impact_time_s"] = float(self.impact_time_s)
        if self.impulse_ramp_report is not None:
            report["impulse_ramp"] = self.impulse_ramp_report
        if self.pre_contact_cutoff_hz is not None:
            report["pre_contact_cutoff_hz"] = float(self.pre_contact_cutoff_hz)
        if self.release_cutoff is not None:
            report["release_cutoff"] = self.release_cutoff
        return report

    def set_turn_split(
        self,
        attachments: Mapping[str, tuple[str, Sequence[float]]],
        thorax_weight: float,
        shoulder_girdle_weight: float,
    ) -> None:
        """Enable the thorax-orientation residual and the shoulder-girdle
        marker weights (#12042 slice 7) for the trajectory re-solves. Call it
        after the address calibration so calibration stays marker-only.
        Raises ``ValueError``/``TypeError`` for a negative or non-numeric weight."""
        from src.shared.python.motion_matching.pipeline import turn_split

        self.thorax_targets = turn_split.thorax_axis_targets(
            self.points, self.valid, self.labels, attachments, thorax_weight
        )
        self.thorax_weight = float(thorax_weight) if self.thorax_targets else 0.0
        self.split_marker_weights = turn_split.shoulder_girdle_weights(
            self.labels, shoulder_girdle_weight
        )
        self.shoulder_girdle_weight = float(shoulder_girdle_weight)

    def leg_seeds(self) -> dict[str, tuple[str, Sequence[float]]]:
        """Leg marker seeds; forefoot markers squared when foot progression is on."""
        seeds = base_leg_seeds(self)
        return dict(seeds if self.feet is None else square_forefoot_seeds(seeds))

    @property
    def rate_hz(self) -> float:
        """Sample rate derived from capture timestamps (see ``rate_from_times``)."""
        return rate_from_times(self.times)

    def kinematics(
        self,
        spec_bytes: bytes | Mapping[str, Any],
        attachments: Mapping[str, tuple[str, Sequence[float]]],
        *,
        ik_backend: str = "lm",
    ) -> tuple[Any, Any]:
        """Instantiate the model and marker kinematics via MatchingPlant.

        Precondition: spec ground plane matches the toe calibration height.
        """
        if self.plant is None:
            self.plant = get_plant("mujoco", spec_bytes)
        ground_plane = self.plant.ground_plane
        ground = self.ground
        if abs(ground_plane.height_m - ground.height_m) > 1e-3:
            raise ValueError("Spec ground height disagrees with the toe calibration")
        ordered = {
            label: (
                attachments[label][0],
                (
                    float(attachments[label][1][0]),
                    float(attachments[label][1][1]),
                    float(attachments[label][1][2]),
                ),
            )
            for label in self.labels
            if label in attachments
        }
        from src.shared.python.motion_matching.pipeline.reference import (
            validate_ik_backend,
        )

        ik_backend = validate_ik_backend(ik_backend)
        kin = self.plant.create_ik(ordered, ik_backend=ik_backend)
        adapter = getattr(
            self.plant, "adapter", getattr(self.plant, "model", self.plant)
        )
        return adapter, kin

    def marker_pit(self, side: str, frames: Sequence[int]) -> np.ndarray | None:
        """Mean marker-derived elbow pit direction of ``side`` over ``frames``
        (None when the markers are missing or the elbow is straight)."""
        cols = [self.labels.index(m) for m in ELBOW_PIT_MARKERS[side]]
        pits: list[np.ndarray] = []
        for f in frames:
            if not self.valid[f, cols].all():
                continue
            pit = post.elbow_pit_direction(*self.points[f, cols])
            if pit is not None:
                pits.append(pit)
        if not pits:
            return None
        mean = np.mean(pits, axis=0)
        norm = float(np.linalg.norm(mean))
        return mean / norm if norm > 0 else None

    def pit_targets_for(
        self, frames: Sequence[int], weight: float
    ) -> dict[str, tuple[Sequence[float], Sequence[float], float]]:
        """Elbow-pit axis targets (``LS``/``RS``) for ``frames``; sides without a pit are omitted."""
        out: dict[str, tuple[Sequence[float], Sequence[float], float]] = {}
        for side in ("L", "R"):
            pit = self.marker_pit(side, frames)
            if pit is not None:
                out[f"{side}S"] = (
                    (1.0, 0.0, 0.0),
                    tuple(float(v) for v in pit),
                    weight,
                )
        return out

    def pit_targets_per_frame(self, weight: float) -> list[dict | None]:
        """One pit target set per capture frame (None where unobservable)."""
        return [self.pit_targets_for([f], weight) or None for f in range(self.frames)]

    def axis_targets(self, kin: BaseFullBodyIK, q_start: np.ndarray) -> list | None:
        """Per-frame axis targets: elbow pits plus the optional gaze residual.

        With ``gaze_weight > 0`` the gaze schedule is planned once from a
        marker-faithful pass (head markers keep their weights) and cached so
        the consistency re-solve uses the same targets.
        """
        pits = self.pit_targets_per_frame(0.01) if self.anthropometric else None
        if self.gaze_weight <= 0:
            return pits
        if self.gaze_axis_targets_cache is None:
            from src.shared.python.motion_matching.pipeline import gaze_residual as gr

            q0, _ = self._solve(kin, q_start, None, pits)
            # Plan from the smoothed pass so impact detection is not driven by
            # marker jitter in the speed signal.
            self.gaze_plan, q0 = gr.plan_from_pass(self, kin, q0)
            self.gaze_axis_targets_cache = gr.gaze_axis_targets(
                self.gaze_plan, kin, q0, self.times, self.gaze_weight
            )
        return merge_axis_targets(pits, self.gaze_axis_targets_cache)

    def trajectory(
        self,
        kin: BaseFullBodyIK,
        q_start: np.ndarray,
        frames: Sequence[int] | None = None,
    ) -> tuple[np.ndarray, list[Any]]:
        """IK solve over ``frames`` (pit targets only), or every frame with full axis targets."""
        if frames is not None:
            pits = self.pit_targets_per_frame(0.01) if self.anthropometric else None
            return self._solve(kin, q_start, frames, pits)
        return self._solve(kin, q_start, frames, self.axis_targets(kin, q_start))

    def _solve(
        self,
        kin: BaseFullBodyIK,
        q_start: np.ndarray,
        frames: Sequence[int] | None,
        axis_targets: list | None,
    ) -> tuple[np.ndarray, list[Any]]:
        return kin.solve_trajectory(
            self.points,
            self.valid,
            q_start,
            ground=self.ground,
            frames=frames,
            **(trajectory_weld_options(self) if frames is None else {}),
            prior_weight=PRIOR,
            **self.stance_settings(consecutive=frames is None),
            bounds=self.bounds,
            marker_weights={**self.marker_weights, **self.split_marker_weights},
            prior_weights=self.prior_weights,
            axis_targets_per_frame=merge_axis_targets(
                axis_targets, self.face_targets, self.thorax_targets
            ),
            posture_prior=None if frames else self.posture_prior(kin, q_start),
            posture_prior_per_frame=self.address_pose_frames(frames),
            **self.restart_settings(consecutive=frames is None),
        )

    def pinned_rms(
        self, spec_bytes: bytes, attachments: dict, q_start: np.ndarray
    ) -> float:
        """Marker RMS (m) of the calibration-frame solve for this spec and attachments."""
        from src.shared.python.motion_matching.pipeline.reference import marker_errors

        _, kin = self.kinematics(spec_bytes, attachments)
        frames = self.calibration_frames
        q, _ = self.trajectory(kin, q_start, frames=frames)
        errors = marker_errors(kin, q, self.points[frames])
        return float(np.sqrt(np.mean(errors[self.valid[frames]] ** 2)))

    def best_address(
        self,
        kin: Any,
        base: np.ndarray,
        *,
        neutral: bool = False,
        pit_weight: float = ELBOW_PIT_WEIGHT,
    ) -> Any:
        """Best address fit over the leg seeds."""
        from src.shared.python.motion_matching.pipeline.address import best_address

        return best_address(self, kin, base, neutral=neutral, pit_weight=pit_weight)

    def static_trial(
        self,
        spec_bytes: bytes,
        seeds: dict[str, tuple[str, Sequence[float]]],
        q_seed: np.ndarray,
        fixed_bodies: Sequence[str] = (),
    ) -> tuple[dict[str, tuple[str, tuple[float, float, float]]], Any, Any]:
        """Alternating static trial: neutral address fit and marker placement."""
        from src.shared.python.motion_matching.pipeline.address import static_trial

        return static_trial(self, spec_bytes, seeds, q_seed, fixed_bodies)

    def static_offsets(
        self,
        kin: Any,
        q: np.ndarray,
        seeds: dict[str, tuple[str, Sequence[float]]],
    ) -> dict[str, tuple[str, tuple[float, float, float]]]:
        """Static-trial placement of every seed marker at pose q."""
        from src.shared.python.motion_matching.pipeline.address import static_offsets

        return static_offsets(self, kin, q, seeds)

    def elbow_pit_targets(
        self, kin: Any, q: np.ndarray, weight: float
    ) -> dict[str, tuple[Sequence[float], Sequence[float], float]]:
        """Axis targets pulling upper arms toward address marker pit directions."""
        from src.shared.python.motion_matching.pipeline.address import elbow_pit_targets

        return elbow_pit_targets(self, kin, q, weight)

    def calibrate_legs(
        self,
        spec_bytes: bytes,
        upper: Mapping[str, tuple[str, Sequence[float]]],
        seeds: Mapping[str, tuple[str, Sequence[float]]],
        q_start: np.ndarray,
    ) -> tuple[dict[str, tuple[str, tuple[float, float, float]]], Any]:
        """Alternating marker calibration of seeds with stance pins."""
        from src.shared.python.motion_matching.pipeline.address import calibrate_legs

        return calibrate_legs(self, spec_bytes, upper, seeds, q_start)


def probe_pink_capability() -> tuple[bool, dict[str, Any]]:
    """Probe if Pink constrained IK solver and dependencies are available."""
    missing = [eng for eng in ("pink", "pinocchio") if not is_engine_available(eng)]
    if missing:
        msg = f"Required packages unavailable: {', '.join(missing)}"
        return False, {"available": False, "missing": missing, "reason": msg}
    return True, {"available": True, "missing": [], "reason": "ok"}


def add_trajectory_convergence_arguments(parser: Any) -> None:
    """``--ik-iterations``, ``--ik-spin-prior-weight`` and
    ``--ik-free-stance-slide`` and ``--ik-girdle-range-deg`` (#15296), all
    off by default."""
    parser.add_argument(
        "--ik-girdle-range-deg",
        type=float,
        default=None,
        help=(
            "bound the four shoulder-girdle coordinates to +/- this many degrees "
            "about neutral in every solve (default: the document's ranges)"
        ),
    )
    parser.add_argument(
        "--ik-free-stance-slide",
        action="store_true",
        help=(
            "full-capture solve: keep the stance spheres on the ground without "
            "anchoring them where they first touched (default: anchored)"
        ),
    )
    parser.add_argument(
        "--ik-stance-anchor-weight",
        type=float,
        default=None,
        help=(
            "full-capture solve and its consistency re-solve: weight of a planted "
            "stance sphere's in-plane slide, 1 being a marker (default: 100)"
        ),
    )
    parser.add_argument(
        "--ik-stance-slide-mm",
        type=float,
        default=None,
        help=(
            "full-capture solve and its consistency re-solve: slide of a planted "
            "stance sphere from its anchor that is left free, mm (default: 0)"
        ),
    )
    parser.add_argument(
        "--ik-iterations",
        type=int,
        default=None,
        help="iteration cap of each full-capture pose solve (default: the solver's 60)",
    )
    parser.add_argument(
        "--ik-spin-prior-weight",
        type=float,
        default=None,
        help=(
            "weight tying each arm spin coordinate to the previous frame in the "
            "full-capture solve (default: the document's)"
        ),
    )


def add_impulse_ramp_argument(parser: Any) -> None:
    """``--impulse-ramp``: opt in to the #16082 tracking ramp (default off)."""
    parser.add_argument(
        "--impulse-ramp",
        action="store_true",
        help="opt in to the #16082 exact impulse ramp in tracking references "
        "(off: it leads the plant impact latch by ~7.5 ms, #16131)",
    )


def apply_lane_arguments(lane: Lane, args: Any) -> None:
    """Hand ``lane`` the per-lane flags of ``args``: the free slide of the
    first full-capture solve and the soft anchor of every planted one
    (#15296), and the impulse-ramp opt-in (#16131)."""
    lane.impulse_ramp_enabled = bool(getattr(args, "impulse_ramp", False))
    lane.stance_slide = bool(getattr(args, "ik_free_stance_slide", False))
    lane.set_stance_anchor(
        getattr(args, "ik_stance_anchor_weight", None),
        getattr(args, "ik_stance_slide_mm", None),
    )


class PhaseDiagnosticsContractError(ValueError):
    """Invalid residuals, impact frame, or joint trajectories (DBC-15291)."""


@dataclass(frozen=True)
class SwingPhaseFitDiagnostics:
    pre_impact_marker_rms_m: float
    post_impact_marker_rms_m: float
    full_swing_marker_rms_m: float
    impact_frame: int
    n_frames: int
    whole_swing_saturation_fraction: dict[str, float]
    last_third_saturation_fraction: dict[str, float]


@dataclass(frozen=True)
class SwingAcceptanceVerdict:
    accepted: bool
    failure_codes: tuple[str, ...]


def _rms(res: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum(res * res, axis=-1))))


def compute_swing_phase_diagnostics(
    marker_residuals_m: np.ndarray,
    impact_frame: int,
    joint_angles_deg: Mapping[str, np.ndarray],
    rom_ranges_deg: Mapping[str, Any],
) -> SwingPhaseFitDiagnostics:
    """Pre/post/full marker RMS and saturation (POST-03); finite (T,M,3) input."""
    res = np.asarray(marker_residuals_m, dtype=np.float64)
    if res.ndim != 3 or res.shape[2] != 3 or res.shape[0] < 2:
        raise PhaseDiagnosticsContractError(
            f"residuals must be (T>=2,M,3), got {res.shape}"
        )
    if not np.all(np.isfinite(res)):
        raise PhaseDiagnosticsContractError("residuals must be finite")
    t = res.shape[0]
    if isinstance(impact_frame, (bool, np.bool_)) or not 0 <= int(impact_frame) < t - 1:
        raise PhaseDiagnosticsContractError(
            f"impact_frame {impact_frame} outside [0,{t - 1})"
        )
    k = int(impact_frame)
    whole: dict[str, float] = {}
    last: dict[str, float] = {}
    start_last = (2 * t) // 3
    for name, angles in joint_angles_deg.items():
        q = np.asarray(angles, dtype=np.float64).ravel()
        if q.shape != (t,) or not np.all(np.isfinite(q)):
            raise PhaseDiagnosticsContractError(f"{name} must be finite length-{t} deg")
        key = name if name in rom_ranges_deg else name[:-2]
        if key not in rom_ranges_deg:
            continue
        lo, hi = float(rom_ranges_deg[key][0]), float(rom_ranges_deg[key][1])
        eps = math.degrees(1e-4)
        sat = (q <= lo + eps) | (q >= hi - eps)
        whole[name] = float(np.mean(sat))
        last[name] = float(np.mean(sat[start_last:]))
    return SwingPhaseFitDiagnostics(
        pre_impact_marker_rms_m=_rms(res[: k + 1]),
        post_impact_marker_rms_m=_rms(res[k + 1 :]),
        full_swing_marker_rms_m=_rms(res),
        impact_frame=k,
        n_frames=t,
        whole_swing_saturation_fraction=whole,
        last_third_saturation_fraction=last,
    )


def evaluate_swing_acceptance(
    diagnostics: SwingPhaseFitDiagnostics,
    rom_ranges_deg: Mapping[str, Any],
) -> SwingAcceptanceVerdict:
    """Fail-closed gate (DBC-15291-POST-04): RMS caps + saturation cap."""
    from src.shared.python.motion_matching.range_of_motion import (
        assert_lower_limb_rom_not_widened,
    )

    assert_lower_limb_rom_not_widened(rom_ranges_deg)  # type: ignore[arg-type]
    codes: list[str] = []
    if diagnostics.pre_impact_marker_rms_m > 0.020:
        codes.append("PRE_IMPACT_RMS_EXCEEDED")
    if diagnostics.post_impact_marker_rms_m > 0.022:
        codes.append("POST_IMPACT_RMS_EXCEEDED")
    sats = list(diagnostics.whole_swing_saturation_fraction.values()) + list(
        diagnostics.last_third_saturation_fraction.values()
    )
    if sats and max(sats) > 0.50:
        codes.append("JOINT_LIMIT_SATURATION_EXCEEDED")
    return SwingAcceptanceVerdict(accepted=not codes, failure_codes=tuple(codes))
