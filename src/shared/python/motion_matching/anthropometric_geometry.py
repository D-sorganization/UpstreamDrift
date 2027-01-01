"""Anthropometric native upper-body geometry built from a subject (AN-1, #10099).

The qualified native geometry places its only trunk joint at the base of the
neck and its shoulder hub above the shoulders. This builder writes a new
upper-body document with the same 27 coordinate names, the same body and
joint names, the same club, hands and grip closure, but an anatomical chain:

    world -(6 dof)-> pelvis (hip centres to L5/S1)
          -(torso Rz)-> UpperTorsoBase at L5/S1
          -(spine Rx, Ry)-> trunk to the shoulder centre
          -(neck Rx tilt, Ry nod, Rz turn at the cervicale)-> head
          -(scapula Rx elevation, Rz protraction at the hub)-> clavicle links
                                          to the shoulder joints
          -(shoulder Rx, Ry, Rz)-> upper arm -(elbow Ry)-> elbow ball
          -(forearm Rz)-> forearm -(wrist Rx, Ry)-> club / right-hand standoff

Zero pose: standing, x forward, y left, z up, arms straight forward. Lengths, masses,
centres of mass and inertias come from de Leva through ``anthropometry``.
The head is its own body on a three-axis neck at the cervicale (coordinates
``NeckInputX/Y/Z``, appended after the 27 native names; the Simscape model
has no neck, so this is a deliberate, documented departure). The scapula
coordinates keep their native names but the second primitive is
``Rz`` (protraction about the vertical), because a rotation about the link's
own axis would only spin the shoulder, duplicating the shoulder gimbal.
``COORDINATE_RANGES_DEG`` gives anatomical ranges in this document's sign
conventions (written to the document as ``coordinate_ranges_deg``) and
``ADDRESS_SEED_DEG`` a hands-forward start for pose solvers.
The document is unqualified until the Simscape model carries the same
numbers and R2025b frame parity is re-run; every consumer must say so.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.core.handedness import (
    DEFAULT_HANDEDNESS,
    validate_handedness,
)
from src.shared.python.hand_size import (
    resolve_hand_breadth_m,
    resolve_hand_length_m,
)
from src.shared.python.motion_matching.anthropometry import (
    DE_LEVA_MALE,
    arm_segment_scales,
    de_leva_table_sha256,
    inertia_about_axis,
    segment_parameters,
)
from src.shared.python.motion_matching.club_models import (
    CLUBS,
    DRIVER,
    ClubSpec,
    apply_club,
)
from src.shared.python.motion_matching.grip_fit import grip_rotation
from src.shared.python.motion_matching.arm_mirror import native_limits
from src.shared.python.motion_matching.range_of_motion import UPPER_RANGES_DEG

Array = NDArray[np.float64]

PELVIS_HEIGHT_FRACTION = 0.23  # hip centres to L5/S1 as a fraction of trunk length
SHOULDER_BELOW_CERVICALE_M = 0.04
BIACROMIAL_FRACTION_OF_STATURE = 0.228
HIP_HALF_WIDTH_FRACTION_OF_STATURE = 0.052  # about 0.089 m at 1.71 m
COORDINATES = (
    "TranslationInputX", "TranslationInputY", "TranslationInputZ",
    "HipInputX", "HipInputY", "HipInputZ",
    "SpineInputX", "SpineInputY", "TorsoInput",
    "LEInput", "LFInput", "LScapInputX", "LScapInputY",
    "LSInputX", "LSInputY", "LSInputZ", "LWInputX", "LWInputY",
    "REInput", "RFInput", "RScapInputX", "RScapInputY",
    "RSInputX", "RSInputY", "RSInputZ", "RWInputX", "RWInputY",
)  # fmt: skip
NECK_COORDINATES = ("NeckInputX", "NeckInputY", "NeckInputZ")
HEAD_BODY = "GolfSwing3D_Kinetic/Head"
NECK_JOINT = "GolfSwing3D_Kinetic/Neck Joint"


# Anatomical ranges in this document's conventions come from the shared
# range-of-motion table; ball-joint Euler components stay unbounded.
# The build tables are native; ``mirror_document_arm`` flips the right-arm limits.
COORDINATE_RANGES_DEG: dict[str, tuple[float, float]] = native_limits(UPPER_RANGES_DEG)
# Shoulder gimbal base: the upper arm points forward at zero pose so that the
# middle (Ry) rotation stays far from its +-90 deg singularity during a swing,
# where the arms hang forward-down at address and rise to about 45 deg above
# horizontal at the top; arms straight up or down never occur.
ARM_FORWARD = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
# Quarter turn about the forearm axis (z of the forearm frame, distal = -z)
# applied to the copied native wrist base: turns its cock axis from the pit
# direction onto the elbow axis so a positive cock lifts the hand toward the pit.
WRIST_ROLL = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
# Wrist primitives in the rolled base: Rx is radial/ulnar deviation (cock,
# positive toward the elbow pit) and Rz flexion/extension (about the palm
# normal). The native second primitive was a spin about the club, redundant
# with forearm pronation; a real wrist has no such freedom.
WRIST_PRIMITIVES = ("Rx", "Rz")
# A neutral wrist holds the shaft this far toward the little-finger (ulnar)
# side of the forearm line, so the wrist coordinates read zero in the grip
# position golfers call neutral. Applied as a fixed turn about the cock axis
# between the wrist base and the hand.
GRIP_ULNAR_OFFSET_DEG = 25.0
# Roll of the hands about the shaft relative to the native hand frames, the
# one free parameter of the hand-club attachment that the markers do not fix;
# calibrated so the wrist coordinates read human ranges over the swing
# (MM-2, #10104). Zero keeps the native roll.
GRIP_ROLL_DEG = 0.0
#: Constant rotation of each hand body on its wrist follower frame (extrinsic
#: x-y-z, degrees), fitted from the tour-average driver and 7-iron matches so
#: that the wrist cock, flexion and forearm pronation stay within the human
#: ranges over both swings (grip_fit.fit_grip_rotation; receipt
#: evidence/anthropometry/fit_grip_rotation_receipt.json). The capture has no
#: hand markers, so this is the one constant of the hand-club chain the
#: markers cannot fix directly. Lead ``L`` (club body), trail ``R`` (standoff).
GRIP_ROTATION_DEG: dict[str, tuple[float, float, float]] = {
    "L": (-90.0, 47.0, 0.0),
    "R": (-34.0, 46.0, 62.0),
}
ADDRESS_SEED_DEG: dict[str, float] = {  # arms 45 deg below horizontal, elbows soft
    "LSInputY": 45.0,
    "RSInputY": 45.0,
    "LEInput": -20.0,
    "REInput": -20.0,
}


def _grip_offset(
    child_to_follower: Any,
    grip_roll_deg: float = GRIP_ROLL_DEG,
    rotation_deg: Sequence[float] = (0.0, 0.0, 0.0),
    club_from_child: Any = None,
) -> list[list[float]]:
    """Native hand-to-club transform with the grip roll about the shaft, the
    neutral-grip ulnar turn about the wrist cock axis (base x) and the fitted
    constant hand rotation (``grip_fit``) applied on the base side.

    The roll turns the hand rigidly about the shaft, the club ``y`` axis.
    ``club_from_child`` is the 4x4 pose of the child frame in the club frame
    (``None`` for the lead child, whose frame is the club frame); the trail
    standoff frame has its shaft along ``x``, so a bare ``R_y`` would turn it
    about an axis 90 deg off the shaft (HRG-GR1, #13202). A zero roll leaves
    the matrix bit-identical to the pre-fix build.
    """
    extra = np.eye(4)
    extra[:3, :3] = grip_rotation(rotation_deg)
    angle = np.radians(GRIP_ULNAR_OFFSET_DEG)  # sign checked by the axis test
    c, s_ = np.cos(angle), np.sin(angle)
    roll = np.radians(grip_roll_deg)
    cr, sr = np.cos(roll), np.sin(roll)
    turn = np.eye(4)
    turn[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, c, -s_], [0.0, s_, c]])
    about_shaft = np.eye(4)  # in the club frame the shaft axis is y
    about_shaft[:3, :3] = np.array([[cr, 0.0, sr], [0.0, 1.0, 0.0], [-sr, 0.0, cr]])
    if club_from_child is not None and grip_roll_deg != 0.0:
        x = np.asarray(club_from_child, dtype=float)
        about_shaft = np.linalg.inv(x) @ about_shaft @ x
    # child_to_follower is expressed in the child (hand/club) frame, so a turn
    # in the follower (wrist base) frame composes on the right.
    c2f = np.asarray(child_to_follower, dtype=float)
    return (about_shaft @ c2f @ turn @ extra).tolist()


def _club_from_child(closure: Mapping[str, Any]) -> dict[str, Any]:
    """Pose of each wrist child frame in the club frame, from the grip closure.

    The lead child is the club (identity, ``None``); the trail standoff is
    welded to the club by ``placement_a``/``placement_b``, so the standoff
    frame sits in the club frame at ``placement_b @ inv(placement_a)``.
    """
    placement_a = np.asarray(closure["placement_a"], dtype=float)
    placement_b = np.asarray(closure["placement_b"], dtype=float)
    return {"L": None, "R": placement_b @ np.linalg.inv(placement_a)}


def _t(
    translation: Array | tuple[float, float, float], rotation: Array | None = None
) -> list[list[float]]:
    m = np.eye(4)
    if rotation is not None:
        m[:3, :3] = rotation
    m[:3, 3] = np.asarray(translation, dtype=float)
    return m.tolist()


def _solid(name: str, mass: float, com: Array, inertia: Array) -> dict[str, Any]:
    return {
        "name": name,
        "mass_kg": float(mass),
        "com_m": [float(v) for v in com],
        "inertia_com_kg_m2": np.asarray(inertia).tolist(),
        "placement": np.eye(4).tolist(),
    }


#: Where the mass of the clavicle links comes from (#15279). de Leva's upper
#: trunk already contains the shoulder girdle, so links with mass of their own
#: on top of the whole upper trunk count the girdle twice.
GIRDLE_MASS_ADDED = "added"  # the committed specs: links on top of the trunk
GIRDLE_MASS_FROM_UPPER_TRUNK = "from_upper_trunk"  # the trunk gives it up
GIRDLE_MASS_RULES = (GIRDLE_MASS_ADDED, GIRDLE_MASS_FROM_UPPER_TRUNK)
#: Each clavicle link's mass as a share of the de Leva upper arm.
CLAVICLE_UPPER_ARM_SHARE = 0.2


def _upper_trunk_share(rule: str, stature: float, mass: float) -> float:
    """Share of the de Leva upper trunk its solid keeps under ``rule``."""
    if rule not in GIRDLE_MASS_RULES:
        raise ValueError(f"shoulder_girdle_mass must be one of {GIRDLE_MASS_RULES}")
    if rule == GIRDLE_MASS_ADDED:
        return 1.0
    links = 2.0 * CLAVICLE_UPPER_ARM_SHARE
    links *= segment_parameters(stature, mass, "upper_arm").mass_kg
    return 1.0 - links / segment_parameters(stature, mass, "upper_trunk").mass_kg


def _segment_solid(
    name: str,
    segment: str,
    stature: float,
    mass: float,
    origin: Sequence[float] | Array,
    other: Sequence[float] | Array,
    share: float = 1.0,
    length_share: float = 1.0,
) -> dict[str, Any]:
    """One de Leva solid for a segment running from ``origin`` to ``other``.

    ``length_share`` is the fraction of the full segment length this solid
    spans when a segment is split along its axis (#16258). de Leva radii are
    fractions of the full segment length. Sagittal and transverse radii
    already belong on this solid's own length. The longitudinal radius is a
    cross-section radius, so it is divided by ``length_share``: each part
    then carries its mass share of ``m (k_long L_full)^2`` and the parts sum
    to the whole. Elbow flexion locks the halves, so the transverse inertia
    the joint sees is each half's own inertia plus the parallel-axis shift.

    Both points are in the body frame. de Leva (1996) gives the centre of
    mass as a fraction of length from the row's ``origin`` landmark, which is
    the cranial end for the head and trunk parts (VERT, CERV, XYPH, OMPH) and
    the proximal joint for the limbs, so ``origin`` must be that endpoint
    (#13037). The inertia does not depend on the direction.
    """
    params = segment_parameters(stature, mass, segment)
    start, end = np.asarray(origin, float), np.asarray(other, float)
    axis = end - start
    length = float(np.linalg.norm(axis))
    axis /= length
    if not 0.0 < length_share <= 1.0:
        raise ValueError(f"length_share must be in (0, 1], got {length_share}")
    m = params.mass_kg * share
    com = start + axis * DE_LEVA_MALE[segment].com_fraction * length
    k_sag, k_trans, k_long = DE_LEVA_MALE[segment].radii
    radii = (k_sag, k_trans, k_long / length_share)
    return _solid(name, m, com, inertia_about_axis(m, length, radii, axis))


def _copy(value: Any) -> Any:
    return json.loads(json.dumps(value))


def _default_native_spec_path() -> Path:
    env_path = os.environ.get("UD_NATIVE_GEOMETRY_SPEC")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
    return (
        Path(__file__).resolve().parents[4]
        / "docs"
        / "development"
        / "simscape_tour_matching"
        / "native_evidence"
        / "native_geometry_spec_9967.json"
    )


def _load_default_native_spec() -> dict[str, Any]:
    path = _default_native_spec_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Native geometry spec ({path.name}) not found at {path}. "
            "Set UD_NATIVE_GEOMETRY_SPEC environment variable or pass native explicitly."
        )
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class UpperBodyOptions:
    """Keyword settings of :func:`build_upper_body`, documented there.

    ``handedness`` is validated (and normalised) on construction; the other
    settings are checked by the build in the documented order.
    """

    stature_m: float | None = None
    mass_kg: float | None = None
    trunk_scale: float = 1.0
    arm_scale: float = 1.0
    shoulder_scale: float = 1.0
    club: ClubSpec | str = DRIVER
    grip_roll_deg: float = GRIP_ROLL_DEG
    grip_rotation_deg: Mapping[str, Sequence[float]] | None = None
    scale_hand_mass: bool = False
    handedness: str = DEFAULT_HANDEDNESS
    upper_ranges_deg: Mapping[str, tuple[float, float]] | None = None
    shoulder_girdle_mass: str = GIRDLE_MASS_ADDED
    shoulder_below_cervicale_m: float | None = None
    #: Each replaces ``arm_scale`` for its own segment (``None``: shared).
    upper_arm_scale: float | None = None
    forearm_scale: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "handedness", validate_handedness(self.handedness))


@dataclass(frozen=True)
class _Dims:
    """Subject size and the segment lengths the build places bodies with."""

    stature_m: float
    mass_kg: float
    pelvis_h: float
    hub_h: float
    cervicale_h: float
    head_len: float
    clav: float
    upper_arm: float
    forearm: float


def build_upper_body(
    native: Mapping[str, Any] | float | None = None,
    mass_kg_pos: float | None = None,
    club_pos: ClubSpec | str | None = None,
    *,
    options: UpperBodyOptions | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Return the anthropometric upper-body document for a subject.

    The keywords are the :class:`UpperBodyOptions` fields; pass them directly
    or as ``options`` (keywords given as well override its fields).

    ``shoulder_below_cervicale_m`` (finite, >= 0; #15296) is the drop of the
    shoulder joints below the neck joint; ``None`` is the default
    ``SHOULDER_BELOW_CERVICALE_M``, any other value is recorded in ``subject``.

    ``handedness`` (``"right"`` or ``"left"``, validated) is written to
    ``subject.handedness`` only when it is not the default, so a right-handed
    build stays byte-identical to every spec committed before HRG-GR0 (#13201);
    read it back with ``core.handedness.subject_handedness``.

    ``shoulder_girdle_mass`` says where the clavicle links' mass comes from:
    ``"added"`` (default, every committed spec) puts it on top of the whole de
    Leva upper trunk, which counts the girdle twice; ``"from_upper_trunk"``
    takes it out of the upper-trunk solid (same centre, inertia scaled with
    its mass), so trunk plus girdle is the de Leva upper trunk and the scapula
    joints are untouched. Recorded in ``subject`` only when not the default.

    ``grip_rotation_deg`` maps ``"L"`` and ``"R"`` to the constant rotation
    of each hand on its wrist (default ``GRIP_ROTATION_DEG``).

    ``trunk_scale`` multiplies the de Leva trunk length (hips to shoulder
    centre), ``arm_scale`` the upper arm and forearm lengths and
    ``shoulder_scale`` the biacromial breadth: subjects depart from mean
    proportions and the capture decides these three. ``upper_arm_scale`` and
    ``forearm_scale`` (#15296) each replace ``arm_scale`` for their own segment
    and are recorded in ``subject`` only when set.

    ``scale_hand_mass`` (default ``False``): ``native_geometry_spec_9967.json``
    (Simscape Multibody export) supplies ``GolfSwing3D_Kinetic/Grip/LHand`` and
    ``RHand`` at fixed reference mass ``0.5491357853472616 kg`` each (plus
    ``0.01 kg`` ``LHandStandoff`` / ``RHandStandoff``). When ``scale_hand_mass=True``,
    ``LHand`` and ``RHand`` are scaled to ``segment_parameters(stature_m, mass_kg, "hand").mass_kg``
    (``0.0061 * mass_kg``, De Leva 1996 male hand mass fraction) with ``inertia_com_kg_m2``
    scaled proportionally by ``target_hand_mass / old_hand_mass``. Setting
    ``scale_hand_mass=False`` preserves exact pinned Simscape native hand masses
    and ``full_body_spec_anthro_{driver,iron7}.json`` hashes for reference capture builds.

    ``native`` supplies the body, joint and frame names, the club and
    right-hand standoff bodies, the wrist joint frames and the grip closure,
    all copied verbatim. Preconditions: positive stature and mass, native
    document with the 27 coordinates. Postconditions: same coordinate order,
    same body and joint names, total mass within 1 % of the de Leva sum for
    the bodies built here plus the copied club and hands.
    """
    opts = replace(options or UpperBodyOptions(), **overrides)
    native_dict, opts = _resolve_native(native, mass_kg_pos, club_pos, opts)
    return _assemble(native_dict, opts)


def _resolve_native(
    native: Mapping[str, Any] | float | None,
    mass_kg_pos: float | None,
    club_pos: ClubSpec | str | None,
    opts: UpperBodyOptions,
) -> tuple[dict[str, Any], UpperBodyOptions]:
    """The native document, and ``opts`` with a positional subject applied."""
    if isinstance(native, (int, float)):
        opts = replace(opts, stature_m=float(native))
        if mass_kg_pos is not None:
            opts = replace(opts, mass_kg=float(mass_kg_pos))
        if club_pos is not None:
            opts = replace(opts, club=club_pos)
        native_dict = _load_default_native_spec()
    elif native is None:
        native_dict = _load_default_native_spec()
    elif isinstance(native, Mapping):
        native_dict = dict(native)
    else:
        raise TypeError(
            f"native must be a Mapping, float, or None, got {type(native).__name__}"
        )
    return native_dict, opts


def _assemble(native_dict: dict[str, Any], opts: UpperBodyOptions) -> dict[str, Any]:
    """Check ``opts`` against ``native_dict`` and build the document."""
    stature_m, mass_kg = opts.stature_m, opts.mass_kg
    if stature_m is None or mass_kg is None or stature_m <= 0 or mass_kg <= 0:
        raise ValueError("Stature and mass must be positive")
    trunk_share = _upper_trunk_share(opts.shoulder_girdle_mass, stature_m, mass_kg)
    hand_length_m = resolve_hand_length_m(stature_m)
    hand_breadth_m = resolve_hand_breadth_m(hand_length_m)
    if opts.trunk_scale <= 0 or opts.arm_scale <= 0 or opts.shoulder_scale <= 0:
        raise ValueError("Scale factors must be positive")
    drop = SHOULDER_BELOW_CERVICALE_M
    if opts.shoulder_below_cervicale_m is not None:
        drop = float(opts.shoulder_below_cervicale_m)
    if not 0.0 <= drop < float("inf"):  # also refuses NaN
        raise ValueError("shoulder_below_cervicale_m must be finite and >= 0")
    if tuple(native_dict["coordinate_order"]) != COORDINATES:
        raise ValueError("Native document must carry the 27 native coordinates")
    club = opts.club
    if isinstance(club, str):
        club = CLUBS[club]
    grip_rotation = {
        side: tuple(float(v) for v in angles)
        for side, angles in (opts.grip_rotation_deg or GRIP_ROTATION_DEG).items()
    }
    if set(grip_rotation) != {"L", "R"} or any(
        len(v) != 3 for v in grip_rotation.values()
    ):
        raise ValueError("grip_rotation_deg needs three angles for L and R")
    asm = _Assembly(native_dict)
    dims = _dims(stature_m, mass_kg, opts, drop)
    _build_trunk(asm, dims, trunk_share)
    club_from_child = _club_from_child(native_dict["closure"])
    for side, sign in (("L", 1.0), ("R", -1.0)):
        fore = asm.add_arm(dims, side, sign)
        asm.add_hand(dims, opts, side, fore, grip_rotation[side], club_from_child[side])
    names = asm.names
    for f in native_dict["frames"]:
        if f["body"] in (names["Clubface Vector"], names["RHandStandoff"]):
            asm.frames.append(_copy(f))
    hand_size = (hand_length_m, hand_breadth_m)
    document = _document(asm, opts, dims, grip_rotation, hand_size, drop)
    missing = set(names.values()) - {b["name"] for b in asm.bodies}
    if missing:
        raise ValueError(f"Bodies not built: {sorted(missing)}")
    return apply_club(document, club)


def _dims(
    stature_m: float, mass_kg: float, opts: UpperBodyOptions, drop: float
) -> _Dims:
    """Segment lengths for the subject, scaled by ``opts``."""
    trunk = segment_parameters(stature_m, mass_kg, "trunk").length_m * opts.trunk_scale
    pelvis_h = PELVIS_HEIGHT_FRACTION * trunk
    arm = arm_segment_scales(opts.arm_scale, opts.upper_arm_scale, opts.forearm_scale)
    upper_arm = segment_parameters(stature_m, mass_kg, "upper_arm").length_m
    forearm = segment_parameters(stature_m, mass_kg, "forearm").length_m
    return _Dims(
        stature_m=stature_m,
        mass_kg=mass_kg,
        pelvis_h=pelvis_h,
        hub_h=trunk - drop - pelvis_h,  # L5/S1 to shoulder centre
        cervicale_h=trunk - pelvis_h,
        head_len=segment_parameters(stature_m, mass_kg, "head").length_m,
        clav=BIACROMIAL_FRACTION_OF_STATURE * stature_m * opts.shoulder_scale / 2,
        upper_arm=upper_arm * arm["upper_arm"],
        forearm=forearm * arm["forearm"],
    )


def _build_trunk(asm: _Assembly, dims: _Dims, trunk_share: float) -> None:
    """Pelvis, L5/S1 base, trunk and head with their joints and frames."""
    body, joint, frame, names = asm.body, asm.joint, asm.frame, asm.names
    stature_m, mass_kg = dims.stature_m, dims.mass_kg
    pelvis_h, hub_h = dims.pelvis_h, dims.hub_h
    # Pelvis: origin at the hip-centre midpoint.
    pelvis = body(
        "LowerTorso",
        [
            _segment_solid(
                names["LowerTorso"] + "/pelvis",
                "lower_trunk",
                stature_m,
                mass_kg,
                (0, 0, pelvis_h),  # omphalion (L5/S1 stands in), the row origin
                (0, 0, 0),  # mid-hip
            )
        ],
    )
    joint(
        "LowerTorso",
        "world",
        (0, 0, 0),
        [
            ("Px", "TranslationInputX"),
            ("Py", "TranslationInputY"),
            ("Pz", "TranslationInputZ"),
            ("Rx", "HipInputX"),
            ("Ry", "HipInputY"),
            ("Rz", "HipInputZ"),
        ],
    )
    frame("Hip", pelvis, (0, 0, 0))
    # L5/S1: torso rotation then the spine universal joint, both at the same point.
    base = body(
        "UpperTorsoBase",
        [
            _solid(
                names["UpperTorsoBase"] + "/joint", 0.3, np.zeros(3), 1e-4 * np.eye(3)
            )
        ],
    )
    joint("UpperTorsoBase", pelvis, (0, 0, pelvis_h), [("Rz", "TorsoInput")])
    frame("Torso", base, (0, 0, 0))
    trunk_body = body(
        "COMRod",
        [
            _segment_solid(
                names["COMRod"] + "/middle_trunk",
                "middle_trunk",
                stature_m,
                mass_kg,
                (0, 0, hub_h * 0.5),  # xiphion (trunk midpoint), the row origin
                (0, 0, 0),  # omphalion (L5/S1)
            ),
            _segment_solid(
                names["COMRod"] + "/upper_trunk",
                "upper_trunk",
                stature_m,
                mass_kg,
                (0, 0, hub_h),  # cervicale (shoulder centre), the row origin
                (0, 0, hub_h * 0.5),  # xiphion
                share=trunk_share,
            ),
        ],
    )
    joint("COMRod", base, (0, 0, 0), [("Rx", "SpineInputX"), ("Ry", "SpineInputY")])
    frame("Spine", trunk_body, (0, 0, 0))
    frame("Hub", trunk_body, (0, 0, hub_h))
    # Head on a three-axis neck at the cervicale (not in the Simscape model).
    names["Head"] = HEAD_BODY
    asm.jname["Head"] = NECK_JOINT
    head = body(
        "Head",
        [
            _segment_solid(
                HEAD_BODY + "/head",
                "head",
                stature_m,
                mass_kg,
                (0, 0, dims.head_len),  # vertex, the row origin
                (0, 0, 0),  # cervicale
            )
        ],
    )
    joint(
        "Head",
        trunk_body,
        (0, 0, dims.cervicale_h),
        [("Rx", "NeckInputX"), ("Ry", "NeckInputY"), ("Rz", "NeckInputZ")],
    )
    frame("Head", head, (0, 0, 0))


class _Assembly:
    """The native names and the bodies, joints and frames written so far."""

    def __init__(self, native_dict: Mapping[str, Any]) -> None:
        self.native = native_dict
        self.names = {
            b["name"].rsplit("/", 1)[-1]: b["name"] for b in native_dict["bodies"]
        }
        self.joints = {j["child"]: j for j in native_dict["joints"]}
        self.jname = {
            j["child"].rsplit("/", 1)[-1]: j["name"] for j in native_dict["joints"]
        }
        self.bodies: list[dict[str, Any]] = [{"name": "world", "solids": []}]
        self.joints_out: list[dict[str, Any]] = []
        self.frames: list[dict[str, Any]] = []

    def body(self, suffix: str, solids: list[dict[str, Any]]) -> str:
        """Add the native body ``suffix`` with ``solids``; return its full name."""
        full = self.names[suffix]
        self.bodies.append({"name": full, "solids": solids})
        return full

    def joint(
        self,
        child_suffix: str,
        parent: str,
        translation: Array | tuple[float, float, float],
        primitives: Sequence[tuple[str, str]],
        rotation: Array | None = None,
        c2f: list[list[float]] | None = None,
    ) -> str:
        """Add the native joint above ``child_suffix``; return the child's name."""
        full = self.names[child_suffix]
        self.joints_out.append(
            {
                "name": self.jname[child_suffix],
                "parent": parent,
                "child": full,
                "parent_to_base": _t(translation, rotation),
                "child_to_follower": np.eye(4).tolist() if c2f is None else c2f,
                "primitives": [
                    {"primitive": p, "coordinate": c} for p, c in primitives
                ],
            }
        )
        return full

    def frame(
        self, name: str, body_full: str, translation: Array | tuple[float, float, float]
    ) -> None:
        """Add frame ``name`` on ``body_full`` at ``translation``."""
        self.frames.append(
            {"name": name, "body": body_full, "placement": _t(translation)}
        )

    def add_arm(self, dims: _Dims, side: str, sign: float) -> str:
        """Clavicle link, upper arm and both forearm halves of one side."""
        body, joint, frame, names = self.body, self.joint, self.frame, self.names
        stature_m, mass_kg, clav = dims.stature_m, dims.mass_kg, dims.clav
        trunk_body, hub_h = names["COMRod"], dims.hub_h
        upper_arm, forearm = dims.upper_arm, dims.forearm
        link = body(
            f"Hubto{side}S",
            [
                _segment_solid(
                    names[f"Hubto{side}S"] + "/clavicle",
                    "upper_arm",
                    stature_m,
                    mass_kg,
                    (0, 0, 0),
                    (0, sign * clav, 0),
                    share=CLAVICLE_UPPER_ARM_SHARE,
                )
            ],
        )
        joint(
            f"Hubto{side}S",
            trunk_body,
            (0, 0, hub_h),
            [("Rx", f"{side}ScapInputX"), ("Rz", f"{side}ScapInputY")],
        )
        frame(f"{side}Scap", link, (0, 0, 0))
        arm = body(
            f"{side}UpperArm",
            [
                _segment_solid(
                    names[f"{side}UpperArm"] + "/upper_arm",
                    "upper_arm",
                    stature_m,
                    mass_kg,
                    (0, 0, 0),
                    (0, 0, -upper_arm),
                )
            ],
        )
        joint(
            f"{side}UpperArm",
            link,
            (0, sign * clav, 0),
            [
                ("Rx", f"{side}SInputX"),
                ("Ry", f"{side}SInputY"),
                ("Rz", f"{side}SInputZ"),
            ],
            rotation=ARM_FORWARD,
        )
        frame(f"{side}S", arm, (0, 0, 0))
        ball_suffix = "Spherical Solid" if side == "L" else "Spherical Solid1"
        ball = body(
            ball_suffix,
            [
                _segment_solid(
                    names[ball_suffix] + "/forearm_proximal",
                    "forearm",
                    stature_m,
                    mass_kg,
                    (0, 0, 0),
                    (0, 0, -forearm / 2),
                    share=0.5,
                    length_share=0.5,
                )
            ],
        )
        joint(ball_suffix, arm, (0, 0, -upper_arm), [("Ry", f"{side}EInput")])
        frame(f"{side}E", ball, (0, 0, 0))
        fore = body(
            f"{side}LowerForearm",
            [
                _segment_solid(
                    names[f"{side}LowerForearm"] + "/forearm_distal",
                    "forearm",
                    stature_m,
                    mass_kg,
                    (0, 0, 0),
                    (0, 0, -forearm / 2),
                    share=0.5,
                    length_share=0.5,
                )
            ],
        )
        joint(
            f"{side}LowerForearm", ball, (0, 0, -forearm / 2), [("Rz", f"{side}FInput")]
        )
        frame(f"{side}F", fore, (0, 0, 0))
        return fore

    def add_hand(
        self,
        dims: _Dims,
        opts: UpperBodyOptions,
        side: str,
        fore: str,
        rotation_deg: Sequence[float],
        club_from_child: Any,
    ) -> None:
        """Wrist and copied hand body (lead club or trail standoff) of one side."""
        body, joint, names, joints = self.body, self.joint, self.names, self.joints
        native_dict, forearm = self.native, dims.forearm
        stature_m, mass_kg = dims.stature_m, dims.mass_kg
        subsystems: dict[str, dict[str, Any]] = {}
        hand_suffix = "Clubface Vector" if side == "L" else "RHandStandoff"
        native_wrist = joints[names[hand_suffix]]
        # The native wrist base is copied for its hand-to-club relation, then
        # rolled a quarter turn about the forearm so that the cock axis (Rx,
        # radial/ulnar deviation) is parallel to the elbow axis: with the
        # forearm unrotated, radial deviation moves the hand toward the elbow
        # pit, as it does anatomically. See WRIST_ROLL.
        rotation = (
            WRIST_ROLL @ np.asarray(native_wrist["parent_to_base"], float)[:3, :3]
        )
        hand_solids = _copy(
            next(b for b in native_dict["bodies"] if b["name"] == names[hand_suffix])[
                "solids"
            ]
        )
        subsystems[hand_suffix] = {"name": names[hand_suffix], "solids": hand_solids}
        if opts.scale_hand_mass and hand_suffix == "Clubface Vector":
            target_hand_mass = segment_parameters(stature_m, mass_kg, "hand").mass_kg
            for s in subsystems["Clubface Vector"].get("solids", []):
                if s.get("name", "").rsplit("/", 1)[-1] in ("LHand", "RHand"):
                    old_hand_mass = float(s.get("mass_kg", 0.0))
                    s["mass_kg"] = target_hand_mass
                    if old_hand_mass > 0.0 and "inertia_com_kg_m2" in s:
                        scale_factor = target_hand_mass / old_hand_mass
                        s["inertia_com_kg_m2"] = (
                            np.asarray(s["inertia_com_kg_m2"], dtype=float)
                            * scale_factor
                        ).tolist()
        hand = body(hand_suffix, subsystems[hand_suffix]["solids"])
        joint(
            hand_suffix,
            fore,
            (0, 0, -forearm / 2),
            [
                (primitive, p["coordinate"])
                for primitive, p in zip(
                    WRIST_PRIMITIVES, native_wrist["primitives"], strict=True
                )
            ],
            rotation=rotation,
            c2f=_grip_offset(
                native_wrist["child_to_follower"],
                opts.grip_roll_deg,
                rotation_deg,
                club_from_child,
            ),
        )


def _document(
    asm: _Assembly,
    opts: UpperBodyOptions,
    dims: _Dims,
    grip_rotation: Mapping[str, Sequence[float]],
    hand_size: tuple[float, float],
    drop: float,
) -> dict[str, Any]:
    """The upper-body document around the assembled bodies, joints and frames."""
    native_dict, stature_m, mass_kg = asm.native, dims.stature_m, dims.mass_kg
    bodies, joints_out, frames = asm.bodies, asm.joints_out, asm.frames
    names, pelvis_h, hub_h, clav = asm.names, dims.pelvis_h, dims.hub_h, dims.clav
    handedness, shoulder_girdle_mass = opts.handedness, opts.shoulder_girdle_mass
    hand_length_m, hand_breadth_m = hand_size
    order = list(native_dict["coordinate_order"]) + list(NECK_COORDINATES)
    document = {
        "schema_version": native_dict["schema_version"],
        "qualification": "anthropometric geometry (AN-1); unqualified until Simscape parity",
        "gravity_m_s2": _copy(native_dict["gravity_m_s2"]),
        "coordinate_order": order,
        "bodies": bodies,
        "joints": joints_out,
        "frames": frames,
        "closure": _copy(native_dict["closure"]),
        "subject": {
            "stature_m": stature_m,
            "mass_kg": mass_kg,
            "trunk_scale": opts.trunk_scale,
            "arm_scale": opts.arm_scale,
            "shoulder_scale": opts.shoulder_scale,
            "grip_roll_deg": opts.grip_roll_deg,
            "grip_rotation_deg": {k: list(v) for k, v in grip_rotation.items()},
            "source": "de Leva 1996 male table",
            "de_leva_table_sha256": de_leva_table_sha256(),
            "hand_length_m": hand_length_m,
            "hand_breadth_m": hand_breadth_m,
            **({} if handedness == DEFAULT_HANDEDNESS else {"handedness": handedness}),
            **(
                {}
                if shoulder_girdle_mass == GIRDLE_MASS_ADDED
                else {"shoulder_girdle_mass": shoulder_girdle_mass}
            ),
            **(
                {}
                if drop == SHOULDER_BELOW_CERVICALE_M
                else {"shoulder_below_cervicale_m": drop}
            ),
            **{
                key: value
                for key, value in (
                    ("upper_arm_scale", opts.upper_arm_scale),
                    ("forearm_scale", opts.forearm_scale),
                )
                if value is not None
            },
        },
        "coordinate_ranges_deg": {
            k: list(v)
            for k, v in (
                native_limits(dict(opts.upper_ranges_deg))
                if opts.upper_ranges_deg is not None
                else COORDINATE_RANGES_DEG
            ).items()
        },
        "address_seed_deg": dict(ADDRESS_SEED_DEG),
        "visual_hints": torso_visual_hints(names, stature_m, pelvis_h, hub_h, clav),
    }
    return document


# Torso and shoulder visuals as fractions of stature (male means): the trunk
# is drawn as three ellipsoids (pelvis, abdomen, thorax) and the clavicle links
# as thick capsules, so the picture carries the trunk mass the solids carry.
TORSO_WIDTH_FRACTION = {"pelvis": 0.17, "abdomen": 0.155, "thorax": 0.185}
TORSO_DEPTH_FRACTION = {"pelvis": 0.115, "abdomen": 0.11, "thorax": 0.12}
CLAVICLE_VISUAL_RADIUS_M = 0.04
# Legs drawn at male mid-segment girths (thigh, calf) rather than the
# density-derived capsule radius.
LEG_VISUAL_RADIUS_M = {"femur": 0.072, "tibia": 0.055}


def torso_visual_hints(
    names: Mapping[str, str],
    stature_m: float,
    pelvis_h: float,
    hub_h: float,
    clav: float,
) -> dict[str, Any]:
    """Visual hints for the pelvis, abdomen, thorax and clavicle links."""

    def half(kind: str, height: float) -> list[float]:
        return [
            TORSO_DEPTH_FRACTION[kind] * stature_m / 2,
            TORSO_WIDTH_FRACTION[kind] * stature_m / 2,
            height / 2,
        ]

    return {
        "shapes": {
            names["LowerTorso"] + "/pelvis": {
                "shape": "ellipsoid",
                "half_size_m": half("pelvis", pelvis_h + 0.12),
                "center_m": [0.0, 0.0, pelvis_h / 2 - 0.01],
            },
            names["COMRod"] + "/middle_trunk": {
                "shape": "ellipsoid",
                "half_size_m": half("abdomen", hub_h * 0.62),
                "center_m": [0.0, 0.0, hub_h * 0.27],
            },
            names["COMRod"] + "/upper_trunk": {
                "shape": "ellipsoid",
                "half_size_m": half("thorax", hub_h * 0.62),
                "center_m": [0.0, 0.0, hub_h * 0.70],
            },
        },
        "capsule_radius_m": {
            names["HubtoLS"]: CLAVICLE_VISUAL_RADIUS_M,
            names["HubtoRS"]: CLAVICLE_VISUAL_RADIUS_M,
        },
    }


def pelvis_alignment_for(stature_m: float) -> tuple[Array, float]:
    """OpenSim pelvis frame -> this pelvis frame, and the hip half width.

    OpenSim: x anterior, y superior, z right. Here: x forward, y left, z up,
    origin at the hip-centre midpoint. The translation is fixed by the caller
    once the OpenSim hip centres are known; this returns the rotation.
    """
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    return rotation, HIP_HALF_WIDTH_FRACTION_OF_STATURE * stature_m
