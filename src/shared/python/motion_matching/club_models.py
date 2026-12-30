"""Typical golf clubs as mass, length and shape parameters (AN-1, #10099).

The native document carries one club (a 0.25 kg head on a 1.08 m shaft with
the hands modelled on the club body). Matching a driver swing and a 7-iron
swing needs each club's length, masses and inertia, and a recognisable head
shape for the visual layer. ``ClubSpec`` holds typical retail values
(driver: 45.5 in, 198 g head, 65 g graphite shaft, 50 g grip; 7-iron:
37 in, 268 g head, 110 g steel shaft, 50 g grip); ``apply_club`` rewrites a
document's club body to a spec and moves the hands along the shaft so the
wrist-to-head distance follows the club length, leaving the hand-to-club
relation (wrist base, closure weld) untouched.

Club body frame convention (from the native document): origin at the head,
shaft along -y toward the grip, the ``Clubhead`` frame 0.064 m above the
origin along z, hands near y = -(length - butt offset).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

CLUB_BODY_SUFFIX = "Clubface Vector"
HAND_STANDOFF_SUFFIX = "RHandStandoff"
HEAD_HEIGHT_M = 0.064  # Clubhead frame above the club body origin (native)
WRIST_TO_BUTT_M = 0.032  # native: wrist joint 32 mm below the butt end
#: Farthest a stated sole point may lie from the head centre: no catalogue head
#: (``HEAD_SHAPES``) has a half size above 0.060 m, so twice that is generous.
SOLE_POINT_MAX_FROM_HEAD_CENTRE_M = 0.12
#: Where a preset-built ``club.sole_point_m`` comes from (#15296).
SOLE_POINT_SOURCE = (
    "club_models.sole_point_m: lowest point of the catalogue head ellipsoid in the "
    "address lie of the subject preset (club_shaft_elevation_deg, club_head_roll_deg)"
)


@dataclass(frozen=True)
class ClubSpec:
    """Typical values for one club type; lengths in metres, masses in kg."""

    name: str
    length_m: float  # butt end to the head centre along the shaft (sole_offset_m)
    head_mass_kg: float
    shaft_mass_kg: float
    grip_mass_kg: float
    grip_length_m: float
    shaft_radius_m: float
    head_shape: str  # "ellipsoid" (driver) or "box" (iron)
    head_half_size_m: tuple[float, float, float]  # x (face normal), y (shaft), z
    head_gyration_m: tuple[float, float, float]  # radii of gyration about x, y, z

    def __post_init__(self) -> None:
        for value in (
            self.length_m,
            self.head_mass_kg,
            self.shaft_mass_kg,
            self.grip_mass_kg,
            self.grip_length_m,
            self.shaft_radius_m,
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Club dimensions and masses must be positive")
        if self.grip_length_m >= self.length_m:
            raise ValueError("Grip must be shorter than the club")
        if self.head_shape not in ("ellipsoid", "box"):
            raise ValueError("Head shape must be ellipsoid or box")

    @property
    def total_mass_kg(self) -> float:
        """``head + shaft + grip`` (kg); the sum the component masses make."""
        return self.head_mass_kg + self.shaft_mass_kg + self.grip_mass_kg

    @property
    def wrist_to_head_m(self) -> float:
        """Distance from the wrist joint to the club body origin along the shaft."""
        return self.length_m - WRIST_TO_BUTT_M


DRIVER = ClubSpec(
    name="driver",
    length_m=1.156,  # 45.5 in
    head_mass_kg=0.198,
    shaft_mass_kg=0.065,
    grip_mass_kg=0.050,
    grip_length_m=0.265,
    shaft_radius_m=0.0065,
    head_shape="ellipsoid",
    head_half_size_m=(0.060, 0.032, 0.050),  # heel-toe, along the shaft, face-back
    head_gyration_m=(0.040, 0.045, 0.045),
)
IRON_7 = ClubSpec(
    name="iron7",
    length_m=0.940,  # 37 in
    head_mass_kg=0.268,
    shaft_mass_kg=0.110,
    grip_mass_kg=0.050,
    grip_length_m=0.265,
    shaft_radius_m=0.0065,
    head_shape="box",
    head_half_size_m=(0.008, 0.040, 0.025),
    head_gyration_m=(0.030, 0.020, 0.030),
)
CLUBS: dict[str, ClubSpec] = {DRIVER.name: DRIVER, IRON_7.name: IRON_7}

#: Exact unit conversion for the published club lengths the sourced specs use.
INCH_TO_M = 0.0254
#: True Temper publishes the Dynamic Gold X100 at about 130 g over its 40.0 in
#: raw length; a built shaft weighs the span it actually occupies at that
#: linear density, so tip and butt trimming need no separate constant.
X100_RAW_MASS_KG = 0.130
X100_RAW_LENGTH_M = 40.0 * INCH_TO_M
X100_LINEAR_DENSITY_KG_M = X100_RAW_MASS_KG / X100_RAW_LENGTH_M
#: Tiger Woods played a Titleist Titanium 975D (7.5 deg) at 43.5 in with a
#: Dynamic Gold X100 steel shaft through the 2000 season (Epic #16082, #16097).
TIGER_2000_LENGTH_M = 43.5 * INCH_TO_M


def x100_shaft_mass_kg(length_m: float, grip_length_m: float) -> float:
    """Mass of Dynamic Gold X100 steel across a club's installed shaft span.

    The modelled shaft runs from the head seat to the butt, ``length_m`` less
    the grip, so a steel club weighs that span at
    :data:`X100_LINEAR_DENSITY_KG_M` rather than at a fixed catalogue mass.
    Raises ``ValueError`` unless the span is positive and finite.
    """
    span = length_m - grip_length_m
    if not math.isfinite(span) or span <= 0:
        raise ValueError(
            f"installed shaft span must be positive, got {span!r} m for a "
            f"{length_m!r} m club with a {grip_length_m!r} m grip"
        )
    return X100_LINEAR_DENSITY_KG_M * span


#: Tiger Woods's 2000 driver, as a restatement of the ``"driver"`` catalogue
#: entry: it keeps ``name="driver"`` so it enters a document through the
#: ``club_spec`` kwarg of :func:`motion_matching.execution.spec_builder
#: .compose_anthropometric_document` (#15296) and stays on the driver marker
#: cluster.  Deliberately absent from :data:`CLUBS`, which lists club *types*.
TIGER_2000_975D_X100 = ClubSpec(
    name="driver",
    length_m=TIGER_2000_LENGTH_M,
    head_mass_kg=DRIVER.head_mass_kg,
    shaft_mass_kg=x100_shaft_mass_kg(TIGER_2000_LENGTH_M, DRIVER.grip_length_m),
    grip_mass_kg=DRIVER.grip_mass_kg,
    grip_length_m=DRIVER.grip_length_m,
    shaft_radius_m=DRIVER.shaft_radius_m,
    head_shape="ellipsoid",
    head_half_size_m=DRIVER.head_half_size_m,
    head_gyration_m=DRIVER.head_gyration_m,
)

#: What the 975D numbers above are and are not.  Only the playing length, the
#: shaft model and the loft are published for the 2000 build; the head mass and
#: the swing weight of that specific club were never published, so the spec
#: makes no assertion on them and carries the catalogue driver values instead.
TIGER_2000_975D_PROVENANCE: dict[str, Any] = {
    "head_model": "Titleist Titanium 975D, 7.5 deg loft, 260 cc",
    "shaft_model": "True Temper Dynamic Gold X100, steel",
    "length_m": TIGER_2000_LENGTH_M,
    "length_basis": "published 43.5 in playing length, converted exactly",
    "shaft_mass_basis": (
        f"installed shaft span x {X100_LINEAR_DENSITY_KG_M:.6f} kg/m, the "
        f"published {X100_RAW_MASS_KG} g raw weight over {X100_RAW_LENGTH_M} m"
    ),
    "head_mass_status": (
        "unpublished: no primary source gives a 975D head mass, so the "
        "catalogue driver head mass is carried and no claim is made for it"
    ),
    "swing_weight_status": (
        "unpublished: D2-D4 swing weights are documented for the retail 975D, "
        "not for Tiger Woods's 2000 build; no swing weight is asserted"
    ),
    "shaft_radius_status": (
        "visual only: the modelled shaft radius is the catalogue driver's; the "
        "flexible-shaft tube profile keeps its default_not_measured graphite "
        "density, which is a separate open item for a steel shaft"
    ),
    "sources": [
        {
            "url": "https://golf.com/gear/drivers/tiger-woods-driver-2000-season",
            "values": "Titleist 975D, 7.5 deg, 43.5 in Dynamic Gold X100 steel",
        },
        {
            "url": "https://www.titleist.com/golf-clubs/drivers/1998-titanium-975d",
            "values": "Titanium 975D catalogue page (loft, lie, volume)",
        },
        {
            "url": "https://www.truetemper.com/dynamic-gold-shaft.html",
            "values": "Dynamic Gold X100 raw weight about 130 g at 40.0 in",
        },
    ],
}
#: Period-style drivers (#16432); outside ``CLUBS`` so canonical specs stay untouched.
#: Their lengths, masses, sizes and gyration radii are design values chosen for the
#: look of each era. No club was measured and no source is recorded, so they are not
#: evidence for a historical club; ``TIGER_2000_975D_PROVENANCE`` is.
HICKORY_PERSIMMON_1920S = replace(
    DRIVER,
    length_m=43.0 * INCH_TO_M,
    head_mass_kg=0.205,
    shaft_mass_kg=0.130,
    grip_mass_kg=0.055,
    shaft_radius_m=0.0085,
    head_half_size_m=(0.044, 0.025, 0.036),
    head_gyration_m=(0.030, 0.034, 0.034),
)
CLASSIC_PERSIMMON_STEEL = replace(
    DRIVER,
    length_m=43.5 * INCH_TO_M,
    head_mass_kg=0.210,
    shaft_mass_kg=x100_shaft_mass_kg(43.5 * INCH_TO_M, DRIVER.grip_length_m),
    shaft_radius_m=0.0068,
    head_half_size_m=(0.046, 0.026, 0.038),
    head_gyration_m=(0.032, 0.036, 0.036),
)
MODERN_TOUR_DRIVER = replace(
    DRIVER,
    shaft_mass_kg=0.060,
    head_half_size_m=(0.062, 0.033, 0.052),
    head_gyration_m=(0.042, 0.047, 0.047),
)
ERA_CLUBS: dict[str, ClubSpec] = {
    "hickory_persimmon_1920s": HICKORY_PERSIMMON_1920S,
    "classic_persimmon_steel": CLASSIC_PERSIMMON_STEEL,
    "modern_tour_driver": MODERN_TOUR_DRIVER,
}
# Shape hints per catalogue club type; masses and lengths come from the club
# database so there is one source of club numbers in the repository.
HEAD_SHAPES: dict[str, tuple[str, tuple[float, float, float]]] = {
    "Driver": ("ellipsoid", (0.060, 0.032, 0.050)),
    "Wood": ("ellipsoid", (0.050, 0.028, 0.042)),
    "Hybrid": ("ellipsoid", (0.040, 0.026, 0.034)),
    "Iron": ("box", (0.008, 0.040, 0.025)),
    "Wedge": ("box", (0.008, 0.040, 0.028)),
}


def from_database(club_id: str) -> ClubSpec:
    """A ``ClubSpec`` from the repository's club database entry ``club_id``
    (``ClubDatabase`` in the MuJoCo humanoid package: lengths in inches,
    masses in grams, head MOI in g cm^2 about the vertical axis). The head
    shape comes from ``HEAD_SHAPES`` by club type; the vertical radius of
    gyration from the MOI, the others scaled as in the typical constants.
    Raises ``ValueError`` for an unknown club or club type.
    """
    from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.club_configurations import (  # noqa: E501
        ClubDatabase,
    )

    entry = ClubDatabase.get_club(club_id)
    if entry is None:
        raise ValueError(f"Unknown club {club_id!r} in the club database")
    if entry.club_type not in HEAD_SHAPES:
        raise ValueError(f"No head shape for club type {entry.club_type!r}")
    shape, half = HEAD_SHAPES[entry.club_type]
    head_mass = entry.head_mass_grams / 1000.0
    k_vertical = math.sqrt(entry.moment_of_inertia * 1e-7 / head_mass)
    return ClubSpec(
        name=club_id,
        length_m=entry.length_inches * 0.0254,
        head_mass_kg=head_mass,
        shaft_mass_kg=entry.shaft_mass_grams / 1000.0,
        grip_mass_kg=entry.grip_mass_grams / 1000.0,
        grip_length_m=DRIVER.grip_length_m,
        shaft_radius_m=DRIVER.shaft_radius_m,
        head_shape=shape,
        head_half_size_m=half,
        head_gyration_m=(0.85 * k_vertical, k_vertical, k_vertical),
    )


Point = tuple[float, float, float]


def _address_ground_normal(shaft_elevation_deg: float, head_roll_deg: float) -> Point:
    """Ground normal in the club-body frame for an address lie (#15296)."""
    if not 0.0 < shaft_elevation_deg <= 90.0:  # also refuses NaN
        raise ValueError(f"shaft elevation must be in (0, 90], {shaft_elevation_deg}")
    if not math.isfinite(head_roll_deg):
        raise ValueError(f"head roll must be finite, got {head_roll_deg}")
    elevation, roll = math.radians(shaft_elevation_deg), math.radians(head_roll_deg)
    level = math.cos(elevation)
    return (level * math.sin(roll), -math.sin(elevation), level * math.cos(roll))


def sole_offset_m(
    club: ClubSpec, shaft_elevation_deg: float, head_roll_deg: float
) -> float:
    """Distance along the shaft from the head centre to the ground (#15296).

    ``length_m`` ends at the head centre; a club is sold by its length to the
    sole. With the head ellipsoid resting on level ground, the shaft
    ``shaft_elevation_deg`` above it and the ground normal turned
    ``head_roll_deg`` about the shaft from the club body +z toward +x, the
    shaft axis meets the ground this far beyond the head centre. Raises
    ``ValueError`` unless 0 < elevation <= 90 and the roll is finite.
    """
    up = _address_ground_normal(shaft_elevation_deg, head_roll_deg)
    support = math.hypot(
        *(h * u for h, u in zip(club.head_half_size_m, up, strict=True))
    )
    return support / math.sin(math.radians(shaft_elevation_deg))


def sole_point_m(
    club: ClubSpec, shaft_elevation_deg: float, head_roll_deg: float
) -> Point:
    """The sole in the club-body frame: the head's lowest point at address.

    The point of the head ellipsoid (centre ``(0, 0, HEAD_HEIGHT_M)``) on level
    ground in the lie of :func:`sole_offset_m` (same ``ValueError``); a fixed
    body point, exact in that lie only.
    """
    up = _address_ground_normal(shaft_elevation_deg, head_roll_deg)
    half = club.head_half_size_m
    support = math.hypot(*(h * u for h, u in zip(half, up, strict=True)))
    x, y, z = (-h * h * u / support for h, u in zip(half, up, strict=True))
    return (x, y, z + HEAD_HEIGHT_M)


def checked_sole_point_m(value: Any) -> Point:
    """``value`` as a club-body sole point (#15296); ``ValueError`` unless it is
    three finite numbers within ``SOLE_POINT_MAX_FROM_HEAD_CENTRE_M`` of the head
    centre ``(0, 0, HEAD_HEIGHT_M)``."""
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"club sole_point_m must be a 3-vector, got {value!r}")
    if not all(type(v) in (int, float) and math.isfinite(v) for v in value):
        raise ValueError(f"club sole_point_m must be finite numbers, got {value!r}")
    x, y, z = (float(v) for v in value)
    reach = math.sqrt(x * x + y * y + (z - HEAD_HEIGHT_M) ** 2)
    if reach > SOLE_POINT_MAX_FROM_HEAD_CENTRE_M:
        raise ValueError(
            f"club sole_point_m {value!r} is {reach:.3f} m from the head centre; it "
            f"must be within {SOLE_POINT_MAX_FROM_HEAD_CENTRE_M} m of the head centre"
        )
    return (x, y, z)


def document_sole_point_m(spec: Mapping[str, Any]) -> Point | None:
    """``club.sole_point_m`` of a document (:func:`checked_sole_point_m`), or
    ``None`` when it states none: the address pin stays the origin (#12969)."""
    club = spec.get("club")
    if not isinstance(club, Mapping) or club.get("sole_point_m") is None:
        return None
    return checked_sole_point_m(club["sole_point_m"])


def with_butt_to_sole_length(
    club: ClubSpec, butt_to_sole_m: float, sole_offset: float
) -> ClubSpec:
    """``club`` with its length stated butt to sole along the shaft (#15296).

    ``sole_offset`` is :func:`sole_offset_m` for the address lie. Raises
    ``ValueError`` when the head centre would not lie beyond the grip.
    """
    length = butt_to_sole_m - sole_offset
    if not math.isfinite(length) or sole_offset < 0 or length <= club.grip_length_m:
        raise ValueError(
            f"butt to sole length {butt_to_sole_m} m with a {sole_offset} m sole "
            f"offset leaves no shaft below the {club.grip_length_m} m grip"
        )
    return replace(club, length_m=length)


#: ``document["club"]`` keys that restate a ``ClubSpec`` field (``apply_club``).
RECORDED_CLUB_FIELDS = ("length_m", "head_mass_kg", "shaft_mass_kg", "grip_mass_kg")


def recorded_club(document: Mapping[str, Any], name: str) -> ClubSpec:
    """Catalogue club ``name`` restated by the ``club`` record of ``document``.

    A document built with a subject preset carries the preset's club length (and
    any restated masses) in ``document["club"]``, so the catalogue club alone no
    longer describes its solids. Postcondition: the fields in
    :data:`RECORDED_CLUB_FIELDS` that the record holds replace the catalogue's.
    Raises ``ValueError`` for an unknown club or a record of another club.
    """
    if name not in CLUBS:
        raise ValueError(f"unknown club {name!r}; known: {sorted(CLUBS)}")
    record = document.get("club") or {}
    if record.get("name", name) != name:
        raise ValueError(f"document club is {record['name']!r}, not {name!r}")
    values: dict[str, Any] = {
        k: float(record[k]) for k in RECORDED_CLUB_FIELDS if k in record
    }
    return replace(CLUBS[name], **values)


def _placement(translation: tuple[float, float, float]) -> list[list[float]]:
    m = np.eye(4)
    m[:3, 3] = translation
    return m.tolist()


def _rod_inertia(mass: float, length: float, radius: float) -> list[list[float]]:
    """Solid cylinder along y: transverse m(3r^2+L^2)/12, axial m r^2/2."""
    transverse = mass * (3 * radius**2 + length**2) / 12.0
    return np.diag([transverse, mass * radius**2 / 2.0, transverse]).tolist()


def club_solids(prefix: str, club: ClubSpec) -> list[dict[str, Any]]:
    """Head, shaft and grip solids in the club body frame for ``club``."""
    head_inertia = np.diag(
        [club.head_mass_kg * g**2 for g in club.head_gyration_m]
    ).tolist()
    shaft_length = club.length_m - club.grip_length_m
    return [
        {
            "name": f"{prefix}/Clubhead",
            "mass_kg": club.head_mass_kg,
            "placement": _placement((0.0, 0.0, HEAD_HEIGHT_M)),
            "com_m": [0.0, 0.0, 0.0],
            "inertia_com_kg_m2": head_inertia,
        },
        {
            "name": f"{prefix}/Rigid Shaft",
            "mass_kg": club.shaft_mass_kg,
            "placement": _placement((0.0, -shaft_length / 2.0, HEAD_HEIGHT_M)),
            "com_m": [0.0, 0.0, 0.0],
            "inertia_com_kg_m2": _rod_inertia(
                club.shaft_mass_kg, shaft_length, club.shaft_radius_m
            ),
        },
        {
            "name": f"{prefix}/Grip",
            "mass_kg": club.grip_mass_kg,
            "placement": _placement(
                (0.0, -(club.length_m - club.grip_length_m / 2.0), HEAD_HEIGHT_M)
            ),
            "com_m": [0.0, 0.0, 0.0],
            "inertia_com_kg_m2": _rod_inertia(
                club.grip_mass_kg, club.grip_length_m, club.shaft_radius_m + 0.006
            ),
        },
    ]


def visual_hints(prefix: str, club: ClubSpec) -> dict[str, Any]:
    """Visual-layer hints: the head shape at the head solid, a thin shaft."""
    return {
        "shapes": {
            f"{prefix}/Clubhead": {
                "shape": club.head_shape,
                "half_size_m": list(club.head_half_size_m),
                "center_m": [0.0, 0.0, HEAD_HEIGHT_M],
            }
        },
        "capsule_radius_m": {prefix: club.shaft_radius_m},
    }


def _shift_y(matrix: Any, delta: float) -> list[list[float]]:
    m = np.asarray(matrix, dtype=float).copy()
    m[1, 3] += delta
    return m.tolist()


def apply_club(document: Mapping[str, Any], club: ClubSpec) -> dict[str, Any]:
    """Return a copy of ``document`` carrying ``club``.

    Replaces the head, shaft and grip solids of the club body (hand solids
    stay), records the club under ``club`` and its visual hints, and shifts
    every hand-side placement on the club body (wrist follower, closure weld,
    hand solids, ``LW`` and ``Grip`` frames) along the shaft so the wrist sits
    ``club.wrist_to_head_m`` from the head. Precondition: the document has a
    club body whose wrist follower lies on the shaft (x, z small, y < 0).
    Postcondition: the wrist-to-head distance equals the club's.
    """
    doc = json_copy(document)
    body = next(
        (b for b in doc["bodies"] if b["name"].endswith(CLUB_BODY_SUFFIX)), None
    )
    if body is None:
        raise ValueError("Document has no club body")
    joint = next(j for j in doc["joints"] if j["child"] == body["name"])
    follower = np.asarray(joint["child_to_follower"], dtype=float)
    wrist_y = float(follower[1, 3])
    if wrist_y >= 0:
        raise ValueError("Wrist follower must lie down the shaft (y < 0)")
    delta = -club.wrist_to_head_m - wrist_y  # move hands to the new wrist point
    prefix = body["name"]
    hand_solids = [s for s in body["solids"] if "Hand" in s["name"].rsplit("/", 1)[-1]]
    for solid in hand_solids:
        solid["placement"] = _shift_y(solid["placement"], delta)
    body["solids"] = club_solids(prefix, club) + hand_solids
    joint["child_to_follower"] = _shift_y(follower, delta)
    closure = doc["closure"]
    closure["placement_b"] = _shift_y(closure["placement_b"], delta)
    for frame in doc["frames"]:
        if frame["body"] == prefix and frame["name"] in ("LW", "Grip"):
            frame["placement"] = _shift_y(frame["placement"], delta)
    doc["club"] = {
        "name": club.name,
        "length_m": club.length_m,
        "head_mass_kg": club.head_mass_kg,
        "shaft_mass_kg": club.shaft_mass_kg,
        "grip_mass_kg": club.grip_mass_kg,
        "total_mass_kg": club.total_mass_kg,
        "wrist_to_head_m": club.wrist_to_head_m,
    }
    hints = doc.setdefault("visual_hints", {"shapes": {}, "capsule_radius_m": {}})
    club_hints = visual_hints(prefix, club)
    hints.setdefault("shapes", {}).update(club_hints["shapes"])
    hints.setdefault("capsule_radius_m", {}).update(club_hints["capsule_radius_m"])
    return doc


def json_copy(document: Mapping[str, Any]) -> dict[str, Any]:
    """Deep-copy a document through JSON so tuples and enums become plain data."""
    import json

    return json.loads(json.dumps(document))
