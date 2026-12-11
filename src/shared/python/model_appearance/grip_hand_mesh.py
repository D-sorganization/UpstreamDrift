"""Rigid curled-finger hand mesh wrapped on the grip (OSV-2 slice 2, #11728).

A parametric finger-segment generator: a palm, four fingers of three phalanges
and a two-segment thumb, each a closed capsule (or, for the palm, a rounded
curved block), curled around the grip cylinder of the given radius in the
placement of :mod:`grip_pose`. The result is visual only: it is never used
for collision, mass or inertia, and no engine attaches it yet.

Hand-grip frame
---------------
The mesh is returned in the hand-grip frame, which is rigid in the hand body:
origin on the grip axis at the hand centre (``GripPose.distance_below_butt_m``
of that hand), ``z`` along the grip axis from the butt toward the head, ``x``
the :mod:`grip_pose` azimuth 0 (``-n``) and ``y`` azimuth 90 deg (``-t``). The
grip cylinder is therefore ``x**2 + y**2 = R**2``. Placing it in an engine is
the next slice: a translation of ``distance_below_butt_m`` down the shaft and
the club-frame rotation of the azimuth convention.

Wrapping
--------
Each phalanx of a finger is a straight capsule whose axis is tangent to the
circle of radius ``d = R + c + r`` about the grip axis (``r`` the finger
radius, ``c`` the pad clearance), so every phalanx pad touches the clearance
surface ``R + c`` at its tangent point and nowhere comes closer. Consecutive
tangent lines meet at the joints; the proximal phalanx's tangent point is its
midpoint, and each later tangent point is set so the joints coincide, which
puts most of the flexion at the proximal interphalangeal joint. The lead
fingers curl toward decreasing azimuth and the trail fingers toward
increasing azimuth: the two hands are mirror images about their V azimuths.
The thumb wraps on the opposite curl side from the fingers at the :mod:`grip_pose`
thumb azimuth (tangential capsules, not a shaft-aligned rod through the index).

Shells (#13997)
---------------
Palm strip to MCP; dorsum off-grip past knuckles; thumb-web patch on the palm
clearance band from index MCP toward the thumb.

Linked fingers (overlap, interlock) take the trail little finger off the grip
and over (or between) the lead index and middle fingers; it is then flagged
``on_grip=False`` and excluded from the grip clearance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.grip_contact.contact_topology import (
    ContactSite,
    site_grip_surface_gap_m,
)
from src.shared.python.model_appearance.geometry import (
    Mesh,
    closed_grid_mesh,
    concat_meshes,
)
from src.shared.python.model_appearance.grip_pose import (
    DEFAULT_GRIP_POSE,
    NEUTRAL_V_AZIMUTH_DEG,
    GripPose,
    GripStyle,
    Hand,
    topology_of_pose,
)

Array = NDArray[np.float64]

#: Fingers on the grip, from the head end of the hand to the butt end.
FINGER_NAMES: tuple[str, ...] = ("index", "middle", "ring", "little")
PHALANX_NAMES: tuple[str, ...] = ("proximal", "middle", "distal")
#: Acceptance band of the finger-pad-to-grip distance (#11728 Scope item 5).
MAX_PAD_CLEARANCE_M = 0.003
#: Admissible grip radius (a junior grip to an oversize putter grip).
GRIP_RADIUS_RANGE_M: tuple[float, float] = (0.008, 0.03)

#: Mapping from (hand, finger) to the canonical ContactTopology site name for non-trigger fingers.
_TOPOLOGY_SITE_MAP: dict[tuple[Hand, str], str] = {
    (Hand.LEAD, "index"): "lead_index",
    (Hand.TRAIL, "little"): "trail_little_finger",
}
#: Index of the distal phalanx segment in the 3-element list returned by _finger().
_DISTAL_INDEX: int = 2
#: Radial safety margin (m) ensuring on-grip tangent radius strictly exceeds cylinder + finger radius.
_SOLVER_ON_GRIP_RADIAL_MARGIN_M: float = 0.0001
#: Lower bound on tangent circle radius (m) for fingers lifted off the grip surface.
_SOLVER_MIN_OFF_GRIP_TANGENT_RADIUS_M: float = 0.005
#: Under-relaxation step factor for the secant/gradient update of the tangent radius.
_SOLVER_STEP_RELAXATION: float = 0.95
#: Maximum iterations for distal phalanx centroid radius convergence.
_SOLVER_MAX_ITERATIONS: int = 5
#: Convergence tolerance (m) on distal phalanx centroid radial distance to target site.
_SOLVER_TOLERANCE_M: float = 1e-6
#: Symmetric interior barrel ring stations in (0, 1) ensuring continuous azimuthal vertex coverage.
_PHALANX_BARREL_STATIONS: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8)
#: End the rounded palm/dorsum before the MCP capsule root. Their rounded
#: end caps otherwise bury the proximal capsules several millimetres deep.
_KNUCKLE_SHELL_INSET_RAD: float = math.radians(10.0)
#: A topology-placed finger outside the palm band or past this knuckle offset
#: from the palm's MCP edge gets its own palm strip.
_OWN_PALM_MIN_OFFSET_RAD: float = math.radians(1.0)


@dataclass(frozen=True)
class HandMeshParams:
    """Nominal adult hand dimensions (metres, degrees) for the generator.

    Finger radii and phalanx lengths are mid-range adult values; they are a
    visual parameterisation, not an anthropometric fit. ``scale`` scales every
    length and radius (not the clearances).
    """

    finger_radius_m: dict[str, float] = field(
        default_factory=lambda: {
            "index": 0.0080,
            "middle": 0.0082,
            "ring": 0.0078,
            "little": 0.0068,
        }
    )
    phalanx_lengths_m: dict[str, tuple[float, float, float]] = field(
        default_factory=lambda: {
            "index": (0.040, 0.024, 0.019),
            "middle": (0.045, 0.028, 0.020),
            "ring": (0.042, 0.027, 0.020),
            "little": (0.034, 0.020, 0.018),
        }
    )
    finger_gap_m: float = 0.0003
    pad_clearance_m: float = 0.001
    #: Azimuth of the knuckle (MCP) from the V, in the curl direction.
    mcp_from_v_deg: float = 110.0
    palm_thickness_m: float = 0.018
    palm_clearance_m: float = 0.0015
    #: Radial thickness of the dorsum shell; it overlaps the outer quarter of
    #: the palm and reaches past the knuckles.
    dorsum_thickness_m: float = 0.014
    thumb_radius_m: float = 0.0095
    #: Thumb segment ends along the grip axis, relative to the hand centre.
    thumb_stations_m: tuple[float, float, float] = (-0.026, -0.004, 0.016)
    #: Legacy shaft stations for the trail-palm-on-lead-thumb patch (HRG-H1, unchanged).
    thumb_patch_axis_stations_m: tuple[float, float, float] = (-0.012, 0.020, 0.046)
    #: Axial inset of the palm strip relative to the finger stack (metacarpals stay clear).
    palm_axial_inset_fraction: float = 0.6
    #: Extra tangent-circle radius for proximal phalanges only (clears palm shell).
    #: Merged default 0: with the knuckle-shell inset and the per-finger palm
    #: strips (#15146) the burying repair holds at 0, and the non-zero default
    #: pushed the proximal contact patches past the 0-3 mm pad-clearance bound.
    proximal_radial_offset_m: float = 0.0
    scale: float = 1.0
    sides: int = 16

    def __post_init__(self) -> None:
        """Check field invariants after initialization."""
        for name in ("finger_gap_m", "pad_clearance_m", "palm_clearance_m"):
            value = getattr(self, name)
            if not (math.isfinite(value) and 0.0 <= value <= MAX_PAD_CLEARANCE_M):
                raise ValueError(f"{name} must be in [0, 0.003] m, got {value!r}")
        if not (math.isfinite(self.scale) and 0.5 <= self.scale <= 1.5):
            raise ValueError(f"scale must be in [0.5, 1.5], got {self.scale!r}")
        if self.sides < 8:
            raise ValueError(f"sides must be >= 8, got {self.sides}")
        if not (0.3 <= self.palm_axial_inset_fraction <= 1.0):
            raise ValueError(
                "palm_axial_inset_fraction must be in [0.3, 1.0], "
                f"got {self.palm_axial_inset_fraction}"
            )
        if not (0.0 <= self.proximal_radial_offset_m <= 0.004):
            raise ValueError(
                "proximal_radial_offset_m must be in [0, 0.004] m, "
                f"got {self.proximal_radial_offset_m}"
            )
        if set(self.finger_radius_m) != set(FINGER_NAMES) or set(
            self.phalanx_lengths_m
        ) != set(FINGER_NAMES):
            raise ValueError(f"finger tables must cover exactly {FINGER_NAMES}")
        z0, z1, z2 = self.thumb_patch_axis_stations_m
        if not (z0 < z1 < z2):
            raise ValueError(
                f"thumb_patch_axis_stations_m must increase, got {self.thumb_patch_axis_stations_m}"
            )
        for finger, lengths in self.phalanx_lengths_m.items():
            proximal, middle, distal = lengths
            # Joint coincidence needs the middle phalanx to reach past the
            # proximal half-length and the distal to reach past what remains.
            if not (0.0 < proximal / 2.0 < middle < proximal / 2.0 + distal):
                raise ValueError(f"phalanx lengths of {finger} cannot wrap: {lengths}")


DEFAULT_HAND_MESH_PARAMS = HandMeshParams()


@dataclass(frozen=True)
class HandComponent:
    """One closed shell of the hand mesh (hand-grip frame)."""

    name: str
    finger: str  # FINGER_NAMES, "thumb", "palm", "dorsum" or "thumb_web"
    mesh: Mesh
    on_grip: bool


@dataclass(frozen=True)
class GripHandMesh:
    """A baked rigid hand in grip pose, with its placement metadata.

    Postconditions: ``mesh`` is the union of the component shells (each
    closed and outward wound); no on-grip vertex is inside the grip cylinder.
    """

    hand: Hand
    style: GripStyle
    grip_radius_m: float
    distance_below_butt_m: float
    v_azimuth_deg: float
    thumb_azimuth_deg: float
    curl_sign: int  # -1 lead (decreasing azimuth), +1 trail
    components: tuple[HandComponent, ...]
    mesh: Mesh
    min_pad_clearance_m: float

    def on_grip_depths_below_butt_m(self) -> dict[str, float]:
        """Axial centre of each on-grip finger, as distance below the butt."""
        depths = {}
        for part in self.components:
            if part.on_grip and part.name.endswith("_proximal"):
                if part.finger in FINGER_NAMES:
                    z = float(part.mesh.vertices[:, 2].mean())
                    depths[part.finger] = self.distance_below_butt_m + z
        return depths

    def on_grip_extent_below_butt_m(self) -> tuple[float, float]:
        """(nearest, farthest) distance below the butt of the on-grip shells."""
        z = np.concatenate(
            [p.mesh.vertices[:, 2] for p in self.components if p.on_grip]
        )
        return (
            self.distance_below_butt_m + float(z.min()),
            self.distance_below_butt_m + float(z.max()),
        )

    def fingertip_position(self, finger: str) -> np.ndarray:
        """Fingertip (distal phalanx centroid) in the hand-grip frame."""
        for part in self.components:
            if part.name == f"{finger}_distal":
                return np.asarray(part.mesh.vertices.mean(axis=0), dtype=float)
        raise KeyError(f"finger {finger!r} distal segment not found in components")

    def fingertip_in_grip_m(self, finger: str) -> np.ndarray:
        """Fingertip (distal phalanx centroid) in the shared grip frame (metres).

        Shared grip frame:
        x along the shaft from butt to head (metres),
        y = x_hand (rho * cos(theta)),
        z = y_hand (rho * sin(theta)).
        """
        tip = self.fingertip_position(finger)
        return np.array(
            [self.distance_below_butt_m + tip[2], tip[0], tip[1]], dtype=float
        )


# ------------------------------------------------------------------ primitives


def _radial(theta: float) -> Array:
    """Return the radial offset of a grip sample."""
    return np.array([math.cos(theta), math.sin(theta), 0.0])


def _tangential(theta: float) -> Array:
    """Return the tangential offset of a grip sample."""
    return np.array([-math.sin(theta), math.cos(theta), 0.0])


def capsule_mesh(
    start: Array,
    end: Array,
    radius: float,
    *,
    inward: Array,
    stations: tuple[float, ...] = (),
    sides: int = 16,
    cap_rings: int = 4,
) -> Mesh:
    """Closed capsule from ``start`` to ``end`` with one vertex column on ``inward``.

    ``inward`` (perpendicular to the axis) fixes the ring orientation so a
    vertex column lies on the side nearest the grip; ``stations`` are extra
    axial ring fractions in (0, 1) (the pad tangent point). Preconditions:
    positive radius and length, ``inward`` perpendicular to the axis.
    """
    p0, p1 = np.asarray(start, float), np.asarray(end, float)
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    if not (radius > 0.0 and length > 1e-9):
        raise ValueError("capsule needs a positive radius and length")
    a = axis / length
    u = np.asarray(inward, float)
    if abs(float(np.dot(u, a))) > 1e-9:
        raise ValueError("inward must be perpendicular to the capsule axis")
    u = u / np.linalg.norm(u)
    v = np.cross(a, u)
    phi = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    ring = np.outer(np.cos(phi), u) + np.outer(np.sin(phi), v)
    lat = np.linspace(0.0, 0.5 * math.pi, cap_rings + 1)[1:]
    fractions = sorted({0.0, 1.0, *(s for s in stations if 0.0 < s < 1.0)})
    grid = [p0 - radius * math.cos(t) * a + radius * math.sin(t) * ring for t in lat]
    grid += [p0 + f * axis + radius * ring for f in fractions[1:-1]]
    grid += [
        p1 + radius * math.cos(t) * a + radius * math.sin(t) * ring for t in lat[::-1]
    ]
    return closed_grid_mesh(np.asarray(grid), p0 - radius * a, p1 + radius * a)


def _rounded_block(
    inner_radius: float,
    thickness: float,
    theta: tuple[float, float],
    z: tuple[float, float],
    sides: int,
) -> Mesh:
    """Rounded curved block: a superellipse section swept about the grip axis.

    The section spans radii ``[inner_radius, inner_radius + thickness]`` and
    axial ``z``; it is swept from ``theta[0]`` to ``theta[1]`` (radians) and
    its ends shrink to rounded poles. Postcondition: no vertex is nearer the
    grip axis than ``inner_radius``.
    """
    r_c, h_r = inner_radius + 0.5 * thickness, 0.5 * thickness
    z_c, h_z = 0.5 * (z[0] + z[1]), 0.5 * (z[1] - z[0])
    phi = np.linspace(0.0, 2.0 * math.pi, 2 * sides, endpoint=False)
    c, s = np.cos(phi), np.sin(phi)
    sec_r = np.sign(c) * np.abs(c) ** 0.5  # superellipse, exponent 4
    sec_z = np.sign(s) * np.abs(s) ** 0.5
    lo, hi = min(theta), max(theta)
    # Mirrored sweeps can straddle an exact integer by floating-point noise.
    # Resolve the same angular sampling count for either winding direction.
    n_mid = max(8, math.ceil(round(math.degrees(hi - lo) / 4.0, 12)))
    end_scale = (0.55, 0.85, 0.97)
    pad = 0.5 * h_r / r_c  # angular reach of the rounded ends
    sweep = [(lo - pad * (1.0 - f), f) for f in end_scale]
    sweep += [(float(t), 1.0) for t in np.linspace(lo, hi, n_mid)]
    sweep += [(hi + pad * (1.0 - f), f) for f in end_scale[::-1]]
    grid = []
    for t, f in sweep:
        r = r_c + f * h_r * sec_r
        grid.append(
            np.column_stack([r * math.cos(t), r * math.sin(t), z_c + f * h_z * sec_z])
        )
    first, last = lo - pad, hi + pad
    top = np.array([r_c * math.cos(first), r_c * math.sin(first), z_c])
    bottom = np.array([r_c * math.cos(last), r_c * math.sin(last), z_c])
    return closed_grid_mesh(np.asarray(grid), top, bottom)


def _finger(
    name: str,
    lengths: tuple[float, float, float],
    radius: float,
    tangent_radius: float,
    root: tuple[float, float],
    curl: int,
    sides: int,
    *,
    proximal_only_offset_m: float = 0.0,
) -> list[tuple[str, Mesh]]:
    """Three phalanx capsules whose axes are tangent to ``tangent_radius``.

    Postcondition: each phalanx touches the circle at one tangent point, so
    its nearest approach to the grip axis is ``tangent_radius - radius``.
    ``root`` is the MCP azimuth (rad) and the finger's axial height (m).
    """
    mcp_azimuth, z = root
    d = tangent_radius
    before = lengths[0] / 2.0  # proximal tangent point at its midpoint
    theta = mcp_azimuth + curl * math.atan2(before, d)
    lift = np.array([0.0, 0.0, z])
    parts = []
    for bone, length in zip(PHALANX_NAMES, lengths, strict=True):
        d_eff = d + proximal_only_offset_m if bone == "proximal" else d
        after = length - before
        e, t = _radial(theta), curl * _tangential(theta)
        start, end = d_eff * e - before * t + lift, d_eff * e + after * t + lift
        mesh = capsule_mesh(
            start,
            end,
            radius,
            inward=-e,
            stations=(before / length, *_PHALANX_BARREL_STATIONS),
            sides=sides,
        )
        parts.append((f"{name}_{bone}", mesh))
        theta += curl * 2.0 * math.atan2(after, d_eff)
        before = after
    return parts


def _stack_z(params: HandMeshParams) -> dict[str, float]:
    """Axial centre of each finger: index toward the head, little toward the butt."""
    radii = {f: params.scale * params.finger_radius_m[f] for f in FINGER_NAMES}
    width = 2.0 * sum(radii.values()) + params.finger_gap_m * (len(FINGER_NAMES) - 1)
    centres, edge = {}, -0.5 * width
    for finger in reversed(FINGER_NAMES):
        centres[finger] = edge + radii[finger]
        edge += 2.0 * radii[finger] + params.finger_gap_m
    return centres


def _check_inputs(
    hand: object, grip_radius_m: object, pose: object, style: object
) -> None:
    """Check grip-mesh inputs before building."""
    if not isinstance(hand, Hand):
        raise TypeError(f"hand must be a Hand, got {hand!r}")
    if isinstance(grip_radius_m, bool) or not isinstance(grip_radius_m, (int, float)):
        raise TypeError(f"grip_radius_m must be a number, got {grip_radius_m!r}")
    lo, hi = GRIP_RADIUS_RANGE_M
    if not (math.isfinite(grip_radius_m) and lo <= grip_radius_m <= hi):
        raise ValueError(
            f"grip_radius_m must be finite and in [{lo}, {hi}] m, got {grip_radius_m}"
        )
    if not isinstance(pose, GripPose):
        raise TypeError(f"pose must be a GripPose, got {type(pose).__name__}")
    if style is not None and not isinstance(style, GripStyle):
        raise TypeError(f"style must be a GripStyle or None, got {style!r}")


def build_grip_hand_mesh(
    hand: Hand,
    *,
    grip_radius_m: float,
    pose: GripPose = DEFAULT_GRIP_POSE,
    style: GripStyle | None = None,
    params: HandMeshParams = DEFAULT_HAND_MESH_PARAMS,
    frozen_template: Any | None = None,
) -> GripHandMesh:
    """Bake one hand, fingers curled on a grip of radius ``grip_radius_m``.

    ``style`` overrides ``pose.style`` when given. Preconditions: ``hand`` a
    :class:`Hand`, ``grip_radius_m`` a finite number in
    ``GRIP_RADIUS_RANGE_M`` (``TypeError``/``ValueError`` otherwise), ``pose``
    a :class:`GripPose` and ``style`` a :class:`GripStyle` or ``None``.
    Postconditions: every shell is closed with outward winding; every on-grip
    shell clears the grip cylinder by ``[0, MAX_PAD_CLEARANCE_M]`` at its
    nearest vertex; the trail little finger is off the grip for linked styles.

    ``frozen_template`` (HRG-GB5) is opt-in and ``None`` by default: when omitted the
    analytic mesh below is the only code path, so existing output is byte-for-byte
    unchanged. When a :class:`FrozenGripTemplate` is supplied the shells come from its
    frozen capsule data instead; the analytic pad-clearance postcondition is a property
    of the analytic construction, so the template path reports the measured gap instead
    of asserting it.
    """
    _check_inputs(hand, grip_radius_m, pose, style)
    if not isinstance(params, HandMeshParams):
        raise TypeError(f"params must be HandMeshParams, got {params!r}")
    if style is not None:
        pose = replace(pose, style=style)
    grip_style = pose.style
    placement = pose.placement(hand)
    radius = float(grip_radius_m)
    curl = -1 if hand is Hand.LEAD else 1
    v = math.radians(placement.v_azimuth_deg)
    roll_deg = placement.v_azimuth_deg - NEUTRAL_V_AZIMUTH_DEG
    thumb_azimuth_deg = placement.thumb_offset_deg + roll_deg

    if frozen_template is not None:
        role = "lead" if hand is Hand.LEAD else "trail"
        template_parts = components_from_frozen_template(
            frozen_template, role, params=params
        )
        template_vertices = np.vstack([p.mesh.vertices for p in template_parts])
        template_gap = (
            float(np.min(np.hypot(template_vertices[:, 0], template_vertices[:, 1])))
            - radius
        )
        return GripHandMesh(
            hand=hand,
            style=grip_style,
            grip_radius_m=radius,
            distance_below_butt_m=placement.distance_below_butt_m,
            v_azimuth_deg=placement.v_azimuth_deg,
            thumb_azimuth_deg=thumb_azimuth_deg,
            curl_sign=curl,
            components=tuple(template_parts),
            mesh=concat_meshes(*(p.mesh for p in template_parts)),
            min_pad_clearance_m=template_gap,
        )

    mcp = v + curl * math.radians(params.mcp_from_v_deg)
    stack = _stack_z(params)
    k = params.scale

    parts, knuckles = _finger_components(hand, pose, radius, curl, mcp, stack, params)
    inset = params.palm_axial_inset_fraction
    z_lo = min(stack.values()) - k * params.finger_radius_m["little"] * inset
    z_hi = max(stack.values()) + k * params.finger_radius_m["index"] * inset
    shell_end = mcp - curl * _KNUCKLE_SHELL_INSET_RAD
    parts += _palm_strip("", radius, (v, shell_end), (z_lo, z_hi), params, dorsum=True)
    for finger, (mcp_finger, z, r) in knuckles.items():
        end = v + curl * ((curl * (mcp_finger - v)) % (2.0 * math.pi))
        if abs(end - mcp) > _OWN_PALM_MIN_OFFSET_RAD or not z_lo <= z <= z_hi:
            band = (
                z - r - 0.5 * params.finger_gap_m,
                z + r + 0.5 * params.finger_gap_m,
            )
            parts += _palm_strip(f"_{finger}", radius, (v, end), band, params)
    thumb_azimuth = math.radians(thumb_azimuth_deg)
    parts += _thumb(radius, thumb_azimuth, params, curl)
    parts += _thumb_web(radius, thumb_azimuth, (v, mcp), (z_lo, z_hi), params)

    on_grip_vertices = np.vstack([p.mesh.vertices for p in parts if p.on_grip])
    gap = float(np.min(np.hypot(on_grip_vertices[:, 0], on_grip_vertices[:, 1])))
    gap -= radius
    if not 0.0 <= gap <= MAX_PAD_CLEARANCE_M:
        raise AssertionError(f"pad clearance {gap} m outside [0, 0.003] m")
    return GripHandMesh(
        hand=hand,
        style=grip_style,
        grip_radius_m=radius,
        distance_below_butt_m=placement.distance_below_butt_m,
        v_azimuth_deg=placement.v_azimuth_deg,
        thumb_azimuth_deg=thumb_azimuth_deg,
        curl_sign=curl,
        components=tuple(parts),
        mesh=concat_meshes(*(p.mesh for p in parts)),
        min_pad_clearance_m=gap,
    )


def _inward_perpendicular(point: Array, axis: Array) -> Array:
    """Radial-inward direction for a capsule ring, forced perpendicular to ``axis``."""
    radial = np.array([float(point[0]), float(point[1]), 0.0], dtype=np.float64)
    if float(np.linalg.norm(radial)) < 1e-9:
        radial = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    for seed in (radial, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])):
        perp = seed - float(np.dot(seed, axis)) * axis
        norm = float(np.linalg.norm(perp))
        if norm > 1e-9:
            return perp / norm
    raise ValueError("could not derive a perpendicular inward direction")


def components_from_frozen_template(
    template: Any,
    role: str,
    *,
    params: HandMeshParams = DEFAULT_HAND_MESH_PARAMS,
) -> list[HandComponent]:
    """Draw one hand's shells from a :class:`FrozenGripTemplate` (HRG-GB5).

    Visual only: the shells come straight from the frozen capsule data, never from a
    physics engine. Fails closed on a template from a different frozen-template builder,
    so a stale capture is never drawn as current. Precondition: ``template`` exposes
    ``hand(role)`` with a non-empty ``capsules`` sequence carrying
    ``owner``/``segment``/``p0``/``p1``/``radius_m``.
    """
    from src.shared.python.grip_build.frozen_template import (
        TEMPLATE_BUILDER_VERSION,
        verify_template_stamp,
    )

    verify_template_stamp(template, expected_builder_version=TEMPLATE_BUILDER_VERSION)
    hand = template.hand(role)
    components: list[HandComponent] = []
    for capsule in hand.capsules:
        p0 = np.asarray(capsule.p0, dtype=np.float64)
        p1 = np.asarray(capsule.p1, dtype=np.float64)
        axis = p1 - p0
        length = float(np.linalg.norm(axis))
        if length <= 1e-9:
            raise ValueError(
                f"{role} capsule {capsule.owner}[{capsule.segment}] is degenerate"
            )
        axis = axis / length
        mid = 0.5 * (p0 + p1)
        components.append(
            HandComponent(
                name=f"{role}_{capsule.owner}_{capsule.segment}",
                finger=capsule.owner,
                mesh=capsule_mesh(
                    p0,
                    p1,
                    float(capsule.radius_m) * params.scale,
                    inward=_inward_perpendicular(mid, axis),
                ),
                on_grip=True,
            )
        )
    if not components:
        raise ValueError(f"{role} frozen template carries no capsules")
    return components


def _finger_components(
    hand: Hand,
    pose: GripPose,
    radius: float,
    curl: int,
    mcp: float,
    stack: dict[str, float],
    params: HandMeshParams,
) -> tuple[list[HandComponent], dict[str, tuple[float, float, float]]]:
    """The five curled fingers of ``hand``, each placed on its topology site.

    Also returns ``{finger: (mcp_azimuth, z, radius)}`` for every on-grip finger.
    """
    clearance, k = params.pad_clearance_m, params.scale
    placement = pose.placement(hand)
    topo = topology_of_pose(pose, grip_radius_m=radius)

    parts: list[HandComponent] = []
    knuckles: dict[str, tuple[float, float, float]] = {}
    for finger in FINGER_NAMES:
        r = k * params.finger_radius_m[finger]
        p = params.phalanx_lengths_m[finger]
        lengths = (k * p[0], k * p[1], k * p[2])

        site_name: str | None = None
        if hand is Hand.TRAIL and finger == "index" and pose.trigger_finger:
            site_name = "trail_index_trigger"
        else:
            site_name = _TOPOLOGY_SITE_MAP.get((hand, finger))

        target_site: ContactSite | None = (
            topo.site(site_name) if site_name is not None else None
        )

        if target_site is not None:
            d, mcp_finger, z, on_grip = _solve_topology_finger(
                lengths,
                r,
                target_site,
                placement.distance_below_butt_m,
                radius,
                curl,
                params.sides,
                params.proximal_radial_offset_m,
            )
        else:
            d = radius + clearance + r
            z = stack[finger]
            mcp_finger = mcp
            on_grip = True

        prox_offset = params.proximal_radial_offset_m if on_grip else 0.0
        for name, mesh in _finger(
            finger,
            lengths,
            r,
            d,
            (mcp_finger, z),
            curl,
            params.sides,
            proximal_only_offset_m=prox_offset,
        ):
            parts.append(HandComponent(name, finger, mesh, on_grip))
        if on_grip:
            knuckles[finger] = (mcp_finger, z, r)
    return parts, knuckles


def _palm_strip(
    suffix: str,
    grip_radius: float,
    theta: tuple[float, float],
    z: tuple[float, float],
    params: HandMeshParams,
    *,
    dorsum: bool = False,
) -> list[HandComponent]:
    """A palm strip on the grip and, with ``dorsum``, the dorsum riding on it.

    Both sweep ``theta`` (from the V to the knuckles) over the axial band
    ``z``. Postcondition: the palm clears the grip by ``palm_clearance_m``;
    the dorsum starts three quarters of the way through the palm, so it never
    rests on the grip, and reaches ``dorsum_thickness_m`` beyond that.
    """
    k = params.scale
    palm_inner = grip_radius + params.palm_clearance_m
    palm = _rounded_block(
        palm_inner, k * params.palm_thickness_m, theta, z, params.sides
    )
    parts = [HandComponent(f"palm{suffix}", "palm", palm, True)]
    if not dorsum:
        return parts
    back = _rounded_block(
        palm_inner + 0.82 * k * params.palm_thickness_m,
        k * params.dorsum_thickness_m,
        theta,
        z,
        params.sides,
    )
    return [*parts, HandComponent(f"dorsum{suffix}", "dorsum", back, False)]


def _solve_topology_finger(
    lengths: tuple[float, float, float],
    r: float,
    target_site: ContactSite,
    distance_below_butt_m: float,
    grip_radius: float,
    curl: int,
    sides: int,
    proximal_offset_m: float = 0.0,
) -> tuple[float, float, float, bool]:
    """Solve (d, mcp_azimuth, z, on_grip) matching target_site.centre_m to <= 1 mm.

    ``proximal_offset_m`` is applied to on-grip fingers exactly as the mesh
    builder applies it, so the solved distal tip lands on the site.
    """
    centre = target_site.centre_m
    target_z = centre[0] - distance_below_butt_m
    target_rho = float(np.hypot(centre[1], centre[2]))
    target_azimuth = float(math.atan2(centre[2], centre[1]))

    gap = site_grip_surface_gap_m(target_site, grip_radius)
    on_grip = abs(gap) <= 0.001
    offset = proximal_offset_m if on_grip else 0.0

    d_min = (
        grip_radius + r + _SOLVER_ON_GRIP_RADIAL_MARGIN_M
        if on_grip
        else _SOLVER_MIN_OFF_GRIP_TANGENT_RADIUS_M
    )
    d = max(target_rho, d_min)
    converged = False
    c_final: NDArray[np.float64] | None = None
    for _ in range(_SOLVER_MAX_ITERATIONS):
        parts_tmp = _finger(
            "tmp", lengths, r, d, (0.0, 0.0), curl, sides, proximal_only_offset_m=offset
        )
        c = parts_tmp[_DISTAL_INDEX][1].vertices.mean(axis=0)
        err = float(np.hypot(c[0], c[1])) - target_rho
        if abs(err) < _SOLVER_TOLERANCE_M or (on_grip and d == d_min and err > 0):
            converged = True
            c_final = c
            break
        d = max(d_min, d - err * _SOLVER_STEP_RELAXATION)

    if not converged:
        # Check if the final updated d achieved convergence
        parts_tmp = _finger(
            "tmp", lengths, r, d, (0.0, 0.0), curl, sides, proximal_only_offset_m=offset
        )
        c = parts_tmp[_DISTAL_INDEX][1].vertices.mean(axis=0)
        err = float(np.hypot(c[0], c[1])) - target_rho
        if abs(err) < _SOLVER_TOLERANCE_M or (on_grip and d == d_min and err > 0):
            converged = True
            c_final = c
        else:
            raise ValueError(
                f"_solve_topology_finger failed to converge to {_SOLVER_TOLERANCE_M} m "
                f"for site {target_site.name!r} (residual {abs(err):.3e} m)"
            )

    assert c_final is not None
    angle0 = math.atan2(c_final[1], c_final[0])
    mcp = target_azimuth - angle0
    return d, mcp, target_z, on_grip


def _thumb_web(
    grip_radius: float,
    thumb_azimuth: float,
    palm_theta: tuple[float, float],
    z: tuple[float, float],
    params: HandMeshParams,
) -> list[HandComponent]:
    """Curved palm-clearance patch along the shortest arc index MCP → thumb."""
    k = params.scale
    _, mcp = palm_theta
    delta = (thumb_azimuth - mcp + math.pi) % (2.0 * math.pi) - math.pi
    min_span = math.radians(14.0)
    if abs(delta) < min_span:
        delta = math.copysign(min_span, delta if delta != 0.0 else 1.0)
    theta_end = mcp + delta
    tw_lo, tw_hi = sorted((mcp, theta_end))
    palm_inner = grip_radius + params.palm_clearance_m
    web = _rounded_block(
        palm_inner,
        0.52 * k * params.palm_thickness_m,
        (tw_lo, tw_hi),
        z,
        params.sides,
    )
    return [HandComponent("thumb_web", "thumb_web", web, True)]


def _thumb(
    grip_radius: float, azimuth: float, params: HandMeshParams, curl_sign: int
) -> list[HandComponent]:
    """Two thumb capsules tangential on the grip, wrapping opposite the fingers."""
    r = params.scale * params.thumb_radius_m
    d = grip_radius + params.pad_clearance_m + r
    thumb_curl = -curl_sign
    z0, z1, z2 = (params.scale * s for s in params.thumb_stations_m)
    prox_len = z1 - z0
    dist_len = z2 - z1
    if prox_len <= 0.0 or dist_len <= 0.0:
        raise ValueError("thumb stations must increase along the grip axis")
    parts: list[HandComponent] = []
    theta = azimuth
    lift = np.array([0.0, 0.0, 0.5 * (z0 + z1)])
    e, t = _radial(theta), thumb_curl * _tangential(theta)
    half = prox_len / 2.0
    start = d * e - half * t + lift
    end = d * e + half * t + lift
    mesh = capsule_mesh(
        start,
        end,
        r,
        inward=-e,
        stations=(0.5, *_PHALANX_BARREL_STATIONS),
        sides=params.sides,
    )
    parts.append(HandComponent("thumb_proximal", "thumb", mesh, True))
    # Distal thumb presses along the shaft toward the head at the thumb azimuth.
    theta_distal = azimuth
    e = _radial(theta_distal)
    lift = np.array([0.0, 0.0, z1])
    start = d * e + lift
    end = d * e + lift + np.array([0.0, 0.0, dist_len])
    mesh = capsule_mesh(
        start,
        end,
        r,
        inward=-e,
        sides=params.sides,
    )
    parts.append(HandComponent("thumb_distal", "thumb", mesh, True))
    return parts
