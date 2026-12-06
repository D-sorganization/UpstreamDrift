"""Engine-free lead-hand capsule chain (HRG-GB2 first slice, #15124).

The hand starts flat in the ``hand_grip`` frame: ``+z`` is the club axis from
butt to head, and the palm faces the axis. The index proximal station lies on
the outward ray from that axis (the shaft is under the finger). The same axis
leaves the palm proximal to the pinky MCP. ``palm_finger_depth`` moves the
shaft from the fingers (0) into the palm (1), which seats the hand closer and
leaves less flexion to do.

Each finger then curls proximal to distal until its capsule meets the tapered
grip or an already placed finger. DIP flexion is ``2/3`` of PIP unless the
lead spec overrides that finger. The thumb and the trail hand are out of scope.

Joint limits are the conservative active-flexion ranges from Kapandji,
*The Physiology of the Joints*, Vol. 1 (1982): MCP 90°, PIP 100°, DIP 80°.
The DIP/PIP ratio is the extensor-mechanism coupling (Landsmeer).

Receipt schema ``hc-0.1.0`` (``schema_version`` 1), frame ``hand_grip``:

- ``builder_version``, ``spec_sha256``, ``curl_order``, ``handedness``
- ``bone_tolerance_m`` (0.5 mm), ``pad_tolerance_m`` (2 mm)
- ``stages[]`` with finger, joint, flexion_rad, status, clearances
- ``overall_status`` in ``OK``, ``GAP``, ``JOINT_LIMIT``, ``INFEASIBLE``
- ``gaps_m`` listed whenever the status is not ``OK``

Angles are radians internally. Spec angles stay in degrees.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.shared.python.grip_contact.grip_geometry import GripGeometry, get_grip_preset
from src.shared.python.grip_spec.types import GripSpec
from src.shared.python.hand_size import hand_mesh_scale
from src.shared.python.model_appearance.grip_hand_mesh import (
    DEFAULT_HAND_MESH_PARAMS,
    GRIP_RADIUS_RANGE_M,
)
from src.shared.python.model_appearance.hand_backends.posing import (
    FlatHandLandmarks,
    club_axis_in_hand,
)

Array = NDArray[np.float64]
Capsule = tuple[Array, Array, float]

FINGERS: Final[tuple[str, ...]] = ("index", "middle", "ring", "little")
MCP_FLEX_LIMIT_RAD: Final[float] = math.radians(90.0)
PIP_FLEX_LIMIT_RAD: Final[float] = math.radians(100.0)
DIP_FLEX_LIMIT_RAD: Final[float] = math.radians(80.0)
DEFAULT_DIP_OVER_PIP: Final[float] = 2.0 / 3.0
BONE_TOLERANCE_M: Final[float] = 0.0005
PAD_TOLERANCE_M: Final[float] = 0.002
# Extra radial gap at palm_finger_depth 0. At depth 0.5 the remaining 59 mm
# fits an adult little finger (72 mm) and not a 0.14 m hand (52 mm).
PALM_DEPTH_GAP_M: Final[float] = 0.118
BUILDER_VERSION: Final[str] = "hc-0.1.0"
SCHEMA_VERSION: Final[int] = 1
FRAME_NAME: Final[str] = "hand_grip"
_SAMPLES: Final[int] = 8
_MARCH_STEPS: Final[int] = 24

_LIMITS: Final[dict[str, float]] = {
    "mcp": MCP_FLEX_LIMIT_RAD,
    "pip": PIP_FLEX_LIMIT_RAD,
    "dip": DIP_FLEX_LIMIT_RAD,
}


class BuildStatus(Enum):
    """Per-stage and overall curl result."""

    OK = "OK"
    GAP = "GAP"
    JOINT_LIMIT = "JOINT_LIMIT"
    INFEASIBLE = "INFEASIBLE"


@dataclass(frozen=True)
class BuildStage:
    """One joint after the curl search."""

    finger: str
    joint: str
    flexion_rad: float
    status: BuildStatus
    min_clearance_m: float
    target_tolerance_m: float

    def to_dict(self) -> dict[str, object]:
        """JSON-ready stage record."""
        return {
            "finger": self.finger,
            "joint": self.joint,
            "flexion_rad": self.flexion_rad,
            "status": self.status.value,
            "min_clearance_m": self.min_clearance_m,
            "target_tolerance_m": self.target_tolerance_m,
        }


@dataclass(frozen=True)
class BuildReceipt:
    """Versioned lead-finger build receipt (schema 1)."""

    schema_version: int
    builder_version: str
    spec_sha256: str
    curl_order: tuple[str, ...]
    handedness: str
    bone_tolerance_m: float
    pad_tolerance_m: float
    stages: tuple[BuildStage, ...]
    overall_status: BuildStatus
    gaps_m: tuple[float, ...]
    frame: str = FRAME_NAME

    def to_dict(self) -> dict[str, object]:
        """Canonical field dict. Angles are radians; lengths are metres."""
        return {
            "schema_version": self.schema_version,
            "builder_version": self.builder_version,
            "spec_sha256": self.spec_sha256,
            "curl_order": list(self.curl_order),
            "handedness": self.handedness,
            "frame": self.frame,
            "bone_tolerance_m": self.bone_tolerance_m,
            "pad_tolerance_m": self.pad_tolerance_m,
            "stages": [stage.to_dict() for stage in self.stages],
            "overall_status": self.overall_status.value,
            "gaps_m": list(self.gaps_m),
        }

    def canonical_json(self) -> str:
        """Key-sorted JSON of :meth:`to_dict` for bitwise comparisons."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class HandChainBuild:
    """Lead-finger curl result. ``joint_angles_rad`` is keyed by finger."""

    stages: tuple[BuildStage, ...]
    joint_angles_rad: dict[str, dict[str, float]]
    gaps_m: tuple[float, ...]
    status: BuildStatus
    receipt: BuildReceipt


def _unit(vector: ArrayLike, name: str) -> Array:
    arr = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        raise ValueError(f"{name} must be non-zero")
    return arr / norm


def _rotate(vector: Array, axis: Array, angle: float) -> Array:
    """Right-handed rotation of ``vector`` about a unit ``axis``."""
    cosine, sine = math.cos(angle), math.sin(angle)
    return (
        vector * cosine
        + np.cross(axis, vector) * sine
        + axis * float(np.dot(axis, vector)) * (1.0 - cosine)
    )


def _segment_distance(a0: Array, a1: Array, b0: Array, b1: Array) -> float:
    """Euclidean distance between two finite segments."""
    d1 = a1 - a0
    d2 = b1 - b0
    r = a0 - b0
    aa = float(d1 @ d1)
    ee = float(d2 @ d2)
    if aa < 1e-14 and ee < 1e-14:
        return float(np.linalg.norm(r))
    if aa < 1e-14:
        tt = float(np.clip(-(r @ d2) / ee, 0.0, 1.0))
        return float(np.linalg.norm(a0 - (b0 + tt * d2)))
    if ee < 1e-14:
        ss = float(np.clip(-(r @ d1) / aa, 0.0, 1.0))
        return float(np.linalg.norm((a0 + ss * d1) - b0))
    bb = float(d1 @ d2)
    cc = float(d1 @ r)
    ff = float(d2 @ r)
    denom = aa * ee - bb * bb
    if denom < 1e-10 * aa * ee:
        ss = 0.5
        tt = float(np.clip((bb * ss + ff) / ee, 0.0, 1.0))
    else:
        ss = float(np.clip((bb * ff - cc * ee) / denom, 0.0, 1.0))
        tt = float(np.clip((bb * ss + ff) / ee, 0.0, 1.0))
    return float(np.linalg.norm((a0 + ss * d1) - (b0 + tt * d2)))


def _club_clearance(
    capsule: Capsule, geometry: GripGeometry, axial_origin_m: float
) -> float:
    """Minimum sampled clearance from a capsule to the tapered grip."""
    p0, p1, radius = capsule
    best = math.inf
    for i in range(_SAMPLES):
        point = p0 + (i / (_SAMPLES - 1)) * (p1 - p0)
        radial = math.hypot(float(point[0]), float(point[1]))
        grip_r = geometry.radius_at(axial_origin_m + float(point[2]))
        best = min(best, radial - grip_r - radius)
    return best


def _capsule_gap(capsule: Capsule, other: Capsule) -> float:
    return _segment_distance(capsule[0], capsule[1], other[0], other[1]) - (
        capsule[2] + other[2]
    )


def _finger_capsules(
    mcp: Array,
    rest: Array,
    flex_axis: Array,
    lengths: tuple[float, float, float],
    radius: float,
    angles: Mapping[str, float],
) -> tuple[Capsule, Capsule, Capsule]:
    origin = np.asarray(mcp, dtype=np.float64).copy()
    direction = np.asarray(rest, dtype=np.float64).copy()
    caps: list[Capsule] = []
    for joint, length in zip(("mcp", "pip", "dip"), lengths, strict=True):
        angle = float(angles[joint])
        if angle != 0.0:
            direction = _rotate(direction, flex_axis, angle)
        end = origin + direction * length
        caps.append((origin.copy(), end.copy(), radius))
        origin = end
    proximal, middle, distal = caps
    return proximal, middle, distal


def _require_spec(spec: GripSpec) -> GripSpec:
    if not isinstance(spec, GripSpec):
        raise TypeError(f"spec must be a GripSpec, got {type(spec).__name__}")
    return spec


def _lead_index_station(spec: GripSpec) -> float:
    """Return the lead index contact station on the grip's unit interval.

    Precondition: ``spec`` is a GripSpec. The station is already in ``[0, 1]``.
    Postcondition: the return value is that station as a float.
    """
    lead = spec.lead
    return float(lead.index_contact_station)


def _require_geometry(
    spec: GripSpec, geometry: GripGeometry | None
) -> tuple[GripGeometry, float]:
    resolved = get_grip_preset() if geometry is None else geometry
    if not isinstance(resolved, GripGeometry):
        raise TypeError(
            f"geometry must be a GripGeometry, got {type(resolved).__name__}"
        )
    radius = resolved.radius_at(spec.lead_below_butt_m)
    lo, hi = GRIP_RADIUS_RANGE_M
    if not lo <= radius <= hi:
        raise ValueError(f"grip radius {radius:.4f} m is outside {GRIP_RADIUS_RANGE_M}")
    return resolved, radius


def _coupling(spec: GripSpec) -> dict[str, float]:
    ratios = dict.fromkeys(FINGERS, DEFAULT_DIP_OVER_PIP)
    for name, ratio in spec.lead.joint_coupling_overrides:
        if name not in ratios:
            raise ValueError(f"unknown finger coupling override {name!r}")
        if isinstance(ratio, bool) or not isinstance(ratio, int | float):
            raise TypeError(f"coupling for {name} must be a real number")
        value = float(ratio)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"coupling for {name} must be finite and >= 0")
        ratios[name] = value
    return ratios


def _finger_order(spec: GripSpec) -> tuple[str, ...]:
    named = tuple(dict.fromkeys(name for name in spec.curl_order if name in FINGERS))
    if named:
        return named
    return FINGERS


def _pinky_offset(
    point: Array, direction: Array, little_mcp: Array, radial: Array, distal: Array
) -> float:
    denom = float(np.dot(direction, radial))
    if abs(denom) < 1e-8:
        raise ValueError("club axis does not cross the palm from index to pinky")
    tee = float(np.dot(little_mcp - point, radial) / denom)
    axis_at_little = point + tee * direction
    return float(np.dot(axis_at_little - little_mcp, distal))


def _merge(current: BuildStatus, new: BuildStatus) -> BuildStatus:
    rank = {
        BuildStatus.OK: 0,
        BuildStatus.GAP: 1,
        BuildStatus.JOINT_LIMIT: 2,
        BuildStatus.INFEASIBLE: 3,
    }
    return new if rank[new] > rank[current] else current


def _classify(clearance: float, tol: float, angle: float, limit: float) -> BuildStatus:
    if clearance < -tol:
        return BuildStatus.INFEASIBLE
    if clearance > tol:
        if angle >= limit - 1e-6:
            return BuildStatus.JOINT_LIMIT
        return BuildStatus.GAP
    return BuildStatus.OK


@dataclass
class HandChain:
    """Flat lead hand in ``hand_grip``, ready to curl onto the club.

    Preconditions: ``spec`` is a :class:`GripSpec` and the grip radius at
    ``lead_below_butt_m`` lies in ``GRIP_RADIUS_RANGE_M``.
    """

    spec: GripSpec
    geometry: GripGeometry
    palmar: Array
    grip_radius_m: float
    pinky_exit_distal_offset_m: float
    axial_origin_m: float
    mcps: dict[str, Array]
    lengths: dict[str, tuple[float, float, float]]
    radii: dict[str, float]
    rest_direction: Array
    flex_axis: Array
    dip_over_pip: dict[str, float]

    @classmethod
    def flat(cls, spec: GripSpec, geometry: GripGeometry | None = None) -> HandChain:
        """Place a straight hand over the club axis, seated just clear of it."""
        spec = _require_spec(spec)
        geometry, grip_radius = _require_geometry(spec, geometry)
        mesh = replace(
            DEFAULT_HAND_MESH_PARAMS,
            scale=hand_mesh_scale(spec.hand_size.length_m),
        )
        radial = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if spec.handedness == "left":
            radial = -radial
        distal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        palmar = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        span = spec.hand_size.breadth_m * 0.85
        index_len = mesh.phalanx_lengths_m["index"][0] * mesh.scale
        index_mcp = np.zeros(3, dtype=np.float64)
        little_mcp = -span * radial
        point, direction = club_axis_in_hand(
            FlatHandLandmarks(
                index_mcp=index_mcp,
                index_pip=index_mcp + index_len * distal,
                little_mcp=little_mcp,
                radial=radial,
                distal=distal,
                palmar=palmar,
            ),
            cross_angle_deg=spec.lead.club_cross_angle_deg,
            index_station=_lead_index_station(spec),
            pinky_palm_depth_m=spec.lead.pinky_side_palm_depth_m,
        )
        point = np.asarray(point, dtype=np.float64)
        direction = _unit(np.asarray(direction, dtype=np.float64), "club axis")
        offset = _pinky_offset(point, direction, little_mcp, radial, distal)
        # Capsules sit parallel to the club (+z), on the outward ray. Depth
        # moves that ray from the fingers toward the palm, so less curl remains.
        rest = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        palmar_w = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
        flex_axis = _unit(
            np.asarray(np.cross(rest, palmar_w), dtype=np.float64), "flex"
        )
        gap = (
            mesh.pad_clearance_m
            + (1.0 - spec.lead.palm_finger_depth) * PALM_DEPTH_GAP_M
        )
        mirror = -1.0 if spec.handedness == "left" else 1.0
        station = _lead_index_station(spec)
        lengths: dict[str, tuple[float, float, float]] = {}
        radii: dict[str, float] = {}
        mcps: dict[str, Array] = {}
        for i, finger in enumerate(FINGERS):
            raw = mesh.phalanx_lengths_m[finger]
            lengths[finger] = (
                raw[0] * mesh.scale,
                raw[1] * mesh.scale,
                raw[2] * mesh.scale,
            )
            radii[finger] = mesh.finger_radius_m[finger] * mesh.scale
            mcps[finger] = np.array(
                [
                    grip_radius + radii[finger] + gap,
                    mirror * (-i / 3.0) * span,
                    -station * lengths[finger][0],
                ],
                dtype=np.float64,
            )
        return cls(
            spec=spec,
            geometry=geometry,
            palmar=palmar_w,
            grip_radius_m=grip_radius,
            pinky_exit_distal_offset_m=offset,
            axial_origin_m=spec.lead_below_butt_m,
            mcps=mcps,
            lengths=lengths,
            radii=radii,
            rest_direction=rest,
            flex_axis=flex_axis,
            dip_over_pip=_coupling(spec),
        )

    @property
    def joint_angles_rad(self) -> dict[str, dict[str, float]]:
        """Flat pose: every lead-finger joint is extended."""
        return {finger: {"mcp": 0.0, "pip": 0.0, "dip": 0.0} for finger in FINGERS}

    def index_station_m(self) -> Array:
        """Point on the index proximal centerline at ``index_contact_station``."""
        p0, p1, _ = self.segment("index", "mcp", self.joint_angles_rad["index"])
        station = _lead_index_station(self.spec)
        return p0 + station * (p1 - p0)

    def segment(self, finger: str, joint: str, angles: Mapping[str, float]) -> Capsule:
        """Capsule of one phalanx. ``angles`` are that finger's flexion in radians."""
        if finger not in FINGERS:
            raise ValueError(f"unknown finger {finger!r}")
        if joint not in _LIMITS:
            raise ValueError(f"unknown joint {joint!r}")
        caps = _finger_capsules(
            self.mcps[finger],
            self.rest_direction,
            self.flex_axis,
            self.lengths[finger],
            self.radii[finger],
            angles,
        )
        return caps[("mcp", "pip", "dip").index(joint)]

    def curl_to_contact(self, extra_capsules: Sequence[Capsule] = ()) -> HandChainBuild:
        """Curl each lead finger until it meets the club or a placed capsule.

        Postcondition: every stage clearance is at least ``-tolerance``. A
        build that cannot meet that, or that stops short of contact, has a
        status other than ``OK`` and lists ``gaps_m``.
        """
        order = _finger_order(self.spec)
        placed: list[Capsule] = list(extra_capsules)
        stages: list[BuildStage] = []
        angles: dict[str, dict[str, float]] = {}
        overall = BuildStatus.OK
        for finger in order:
            solved, finger_stages = self._curl_finger(finger, placed)
            angles[finger] = solved
            stages.extend(finger_stages)
            for stage in finger_stages:
                overall = _merge(overall, stage.status)
            posed = _finger_capsules(
                self.mcps[finger],
                self.rest_direction,
                self.flex_axis,
                self.lengths[finger],
                self.radii[finger],
                solved,
            )
            placed.extend(posed)
        for finger in FINGERS:
            angles.setdefault(finger, {"mcp": 0.0, "pip": 0.0, "dip": 0.0})
        gaps = tuple(
            stage.min_clearance_m for stage in stages if stage.status != BuildStatus.OK
        )
        if overall != BuildStatus.OK and not gaps:
            raise AssertionError("a non-OK curl must list gaps")
        for stage in stages:
            if stage.min_clearance_m < -stage.target_tolerance_m - 1e-7:
                raise AssertionError(
                    f"{stage.finger} {stage.joint} penetrates by "
                    f"{-stage.min_clearance_m:.6f} m"
                )
            if stage.flexion_rad > _LIMITS[stage.joint] + 1e-9:
                raise AssertionError(f"{stage.finger} {stage.joint} exceeds its limit")
        receipt = BuildReceipt(
            schema_version=SCHEMA_VERSION,
            builder_version=BUILDER_VERSION,
            spec_sha256=self.spec.spec_sha256,
            curl_order=order,
            handedness=str(self.spec.handedness),
            bone_tolerance_m=BONE_TOLERANCE_M,
            pad_tolerance_m=PAD_TOLERANCE_M,
            stages=tuple(stages),
            overall_status=overall,
            gaps_m=gaps,
        )
        return HandChainBuild(
            stages=tuple(stages),
            joint_angles_rad=angles,
            gaps_m=gaps,
            status=overall,
            receipt=receipt,
        )

    def _curl_finger(
        self, finger: str, placed: Sequence[Capsule]
    ) -> tuple[dict[str, float], list[BuildStage]]:
        solved = {"mcp": 0.0, "pip": 0.0, "dip": 0.0}
        stages: list[BuildStage] = []
        solved["mcp"], mcp_stage = self._solve_joint(finger, "mcp", solved, placed)
        stages.append(mcp_stage)
        solved["pip"], pip_stage = self._solve_joint(finger, "pip", solved, placed)
        solved["dip"] = min(
            self.dip_over_pip[finger] * solved["pip"], DIP_FLEX_LIMIT_RAD
        )
        stages.append(pip_stage)
        distal_c = self._joint_clearance(finger, "dip", solved, placed)
        stages.append(
            BuildStage(
                finger=finger,
                joint="dip",
                flexion_rad=solved["dip"],
                status=_classify(
                    distal_c, PAD_TOLERANCE_M, solved["dip"], DIP_FLEX_LIMIT_RAD
                ),
                min_clearance_m=distal_c,
                target_tolerance_m=PAD_TOLERANCE_M,
            )
        )
        return solved, stages

    def _solve_joint(
        self,
        finger: str,
        joint: str,
        base: Mapping[str, float],
        placed: Sequence[Capsule],
    ) -> tuple[float, BuildStage]:
        limit = _LIMITS[joint]
        moved = ("mcp", "pip", "dip") if joint == "mcp" else ("pip", "dip")

        def at(angle: float) -> dict[str, float]:
            angles = dict(base)
            angles[joint] = angle
            if joint in ("mcp", "pip"):
                angles["dip"] = min(
                    self.dip_over_pip[finger] * angles["pip"], DIP_FLEX_LIMIT_RAD
                )
            return angles

        def watched(angle: float) -> list[tuple[str, float, float]]:
            """Segments this joint moves: (name, clearance, tolerance)."""
            angles = at(angle)
            rows: list[tuple[str, float, float]] = []
            for name in moved:
                band = PAD_TOLERANCE_M if name == "dip" else BONE_TOLERANCE_M
                rows.append(
                    (
                        name,
                        self._joint_clearance(finger, name, angles, placed),
                        band,
                    )
                )
            return rows

        def separated(angle: float) -> bool:
            return all(clearance > band for _, clearance, band in watched(angle))

        lo = 0.0
        if not separated(0.0):
            chosen = 0.0
        else:
            hi = limit / _MARCH_STEPS
            found = False
            while True:
                if not separated(min(hi, limit)):
                    hi = min(hi, limit)
                    found = True
                    break
                lo = min(hi, limit)
                if lo >= limit - 1e-12:
                    break
                hi = min(limit, hi + limit / _MARCH_STEPS)
            if not found:
                chosen = limit
            else:
                for _ in range(30):
                    mid = 0.5 * (lo + hi)
                    if separated(mid):
                        lo = mid
                    else:
                        hi = mid
                chosen = hi
        rows = watched(chosen)
        if any(clearance < -band for _, clearance, band in rows):
            chosen = lo
            rows = watched(chosen)
        own = next(row for row in rows if row[0] == joint)
        _, clearance, band = own
        return chosen, BuildStage(
            finger=finger,
            joint=joint,
            flexion_rad=chosen,
            status=_classify(clearance, band, chosen, limit),
            min_clearance_m=clearance,
            target_tolerance_m=band,
        )

    def _joint_clearance(
        self,
        finger: str,
        joint: str,
        angles: Mapping[str, float],
        placed: Sequence[Capsule],
    ) -> float:
        capsule = self.segment(finger, joint, angles)
        clearance = _club_clearance(capsule, self.geometry, self.axial_origin_m)
        for other in placed:
            clearance = min(clearance, _capsule_gap(capsule, other))
        return clearance


def build_hand_chain(
    spec: GripSpec, geometry: GripGeometry | None = None
) -> HandChainBuild:
    """Curl a flat lead hand onto ``geometry`` (the registered grip by default).

    Preconditions: ``spec`` is a :class:`GripSpec`; the grip radius at the
    lead station is inside ``GRIP_RADIUS_RANGE_M``.
    Postcondition: no returned phalanx is closer than its tolerance, and every
    joint is inside its limit. Otherwise ``status`` is not ``OK`` and
    ``gaps_m`` is non-empty.
    """
    return HandChain.flat(spec, geometry).curl_to_contact()
