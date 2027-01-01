"""Export a full-body model specification to an MJCF document with shared contact.

Embeds the qualified upper-body rigid body tree byte-identically and appends the
lower limbs, contact sphere geoms and sites, and the closed-loop dual-grip weld.
Stock MuJoCo contact is disabled so that NativeMujocoFullBodyModel applies the
FB-2 shared compliant Hunt-Crossley and regularized Coulomb contact law.

``club_hand_partition=True`` compiles the club as the club: the full-body-v1
specification welds the hand solids into the same rigid body as the club
(NSX-01), which makes ``body_subtreemass`` of the club read hands plus club.
The partition keeps that single rigid body but splits its *inertial* across two
MuJoCo bodies, the hands on a lead-hand body and the bare club jointless below
it, so the club subtree reports the sourced club mass, centre of mass and
inertia. Nothing else moves: same coordinates, same world poses, same total
mass, and identical equations of motion.
"""

from __future__ import annotations

import hashlib
import json
import math
import xml.etree.ElementTree as ET  # nosec B405 # nosemgrep: python.lang.security.use-defused-xml.use-defused-xml - construction only; parsing is defused
from collections.abc import Mapping
from typing import Any

import numpy as np

from src.engines.physics_engines.mujoco.python.native_mjcf import (
    _add_weld_equality,
    _attach_frame_site,
    _attach_joint_element,
    _inertia,
    _numbers,
    _pose,
)
from src.shared.python.biomechanics.club_inertia_partition import (
    HAND_PARTITION_BODY,
    club_solids_partition,
    is_hand_solid,
)
from src.shared.python.model_appearance.club_assembly import club_body_name
from src.shared.python.model_appearance.schema import AppearanceDocument
from src.shared.python.motion_matching.full_body_schema import (
    require_full_body_schema,
)
from src.shared.python.motion_matching.full_body_spec import order_full_body_joints
from src.shared.python.motion_matching.full_body_v2_coupling import (
    trunk_coupling_equalities,
)
from src.shared.python.motion_matching.neck_rom import NECK_ROM, neck_range_rad


def _club_hand_split(spec: Mapping[str, Any]) -> dict[str, Any] | None:
    """The club body's club/hand solid split, or ``None`` when already separate.

    Preconditions, all raising ``ValueError``: ``spec`` carries a ``club`` record
    with a positive finite ``length_m``, and ``club.total_mass_kg`` agrees with
    the bare club plus its flexible-shaft links to
    :data:`~...club_inertia_partition.MASS_CHECK_TOLERANCE_KG` (checked by
    :func:`club_solids_partition`, so an export can never certify a club whose
    body inventory contradicts its own metadata).

    Returns ``{"club_body", "club_solids", "hand_solids", "hand_mass_kg"}``.
    """
    club = spec.get("club")
    if not isinstance(club, Mapping):
        raise ValueError("club hand partition needs a club record")
    length = club.get("length_m")
    if isinstance(length, bool) or not isinstance(length, (int, float)):
        raise ValueError(f"club length must be a number of metres, got {length!r}")
    if not math.isfinite(length) or length <= 0:
        raise ValueError(
            f"club length must be a positive finite number of metres, got {length!r}"
        )
    name = club_body_name(spec)
    if name is None:
        return None
    closure = spec.get("closure")
    if not isinstance(closure, Mapping) or closure.get("body_b") != name:
        raise ValueError(
            f"club hand partition needs closure.body_b to be the club body {name!r}"
        )
    club_solids_partition(spec)
    body = next(b for b in spec["bodies"] if b["name"] == name)
    hands = [s for s in body["solids"] if is_hand_solid(str(s["name"]))]
    if not hands:
        return None
    return {
        "club_body": name,
        "club_solids": [s for s in body["solids"] if not is_hand_solid(str(s["name"]))],
        "hand_solids": hands,
        "hand_mass_kg": sum(float(s["mass_kg"]) for s in hands),
    }


def _partition_receipt(split: Mapping[str, Any] | None) -> dict[str, Any]:
    """How the requested partition resolved, recorded for the export receipt."""
    if split is None:
        return {"partitioned": False}
    return {
        "partitioned": True,
        "hand_body": HAND_PARTITION_BODY,
        "club_body": split["club_body"],
        "hand_mass_kg": split["hand_mass_kg"],
    }


def _attach_split_club(
    parent_element: ET.Element,
    club_body: Mapping[str, Any],
    joint: Mapping[str, Any],
    parent_offset: np.ndarray,
    coordinates: list[str],
    split: Mapping[str, Any],
) -> tuple[ET.Element, ET.Element, np.ndarray]:
    """Emit the welded hands above the bare club, rigidly joined to them.

    The wrist joint goes to :data:`HAND_PARTITION_BODY` carrying only the hand
    solids, and the club body becomes its jointless child at the identity
    transform, so it keeps the frame the single merged body used to have while
    the club subtree carries only ``club_solids``.
    """
    hand, offset = _attach_joint_element(
        parent_element,
        {**club_body, "solids": list(split["hand_solids"])},
        {**joint, "child": HAND_PARTITION_BODY},
        parent_offset,
        coordinates,
    )
    club_element = ET.SubElement(
        hand, "body", {"name": str(club_body["name"]), **_pose(np.eye(4))}
    )
    bare = {**club_body, "solids": list(split["club_solids"])}
    ET.SubElement(club_element, "inertial", _inertia(bare, offset))
    return hand, club_element, offset


def _build_full_body_kinematics(
    root: ET.Element,
    spec: Mapping[str, Any],
    split: Mapping[str, Any] | None = None,
) -> tuple[dict[str, ET.Element], dict[str, np.ndarray]]:
    """Construct worldbody, rigid body elements, joints, and inertias."""
    world = ET.SubElement(root, "worldbody")
    bodies = {body["name"]: body for body in spec["bodies"]}
    if len(bodies) != len(spec["bodies"]) or "world" not in bodies:
        raise ValueError("Invalid full-body body inventory")

    elements: dict[str, ET.Element] = {"world": world}
    offsets: dict[str, np.ndarray] = {"world": np.eye(4)}
    coordinates: list[str] = []
    partitioned = False

    for joint in order_full_body_joints(spec):
        parent, child = joint["parent"], joint["child"]
        if parent not in elements:
            raise ValueError(f"Parent body {parent} not yet constructed in tree")
        if split is not None and child == split["club_body"]:
            hand, element, offset = _attach_split_club(
                elements[parent],
                bodies[child],
                joint,
                offsets[parent],
                coordinates,
                split,
            )
            elements[HAND_PARTITION_BODY] = hand
            partitioned = True
        else:
            element, offset = _attach_joint_element(
                elements[parent], bodies[child], joint, offsets[parent], coordinates
            )
        elements[child], offsets[child] = element, offset

    expected = set(bodies) | ({HAND_PARTITION_BODY} if partitioned else set())
    if (
        set(elements) != expected
        or len(coordinates) != len(spec["coordinate_order"])
        or set(coordinates) != set(spec["coordinate_order"])
    ):
        raise ValueError("Body or coordinate inventory was not preserved")
    return elements, offsets


def _limit_neck_joints(root: ET.Element) -> None:
    """Enforce the cited neck ROM (#14553) on the ``NeckInput*`` joints by name.

    Name-based so it holds wherever the neck attaches (pelvis-torso chain today,
    the thoracic body once A3 re-parents it).
    """
    for joint in root.iter("joint"):
        if joint.get("name") in NECK_ROM:
            joint.set("limited", "true")
            joint.set("range", _numbers(neck_range_rad(joint.get("name", ""))))


def _attach_full_body_sites(
    root: ET.Element,
    elements: Mapping[str, ET.Element],
    offsets: Mapping[str, np.ndarray],
    spec: Mapping[str, Any],
) -> tuple[dict[str, str], dict[str, str]]:
    """Attach frame sites, contact sphere geoms/sites, and closure weld sites."""
    frame_sites: dict[str, str] = {}
    for i, frame in enumerate(spec["frames"]):
        if frame["name"] in frame_sites:
            raise ValueError("Duplicate full-body frame")
        site = f"native_frame_{i}"
        frame_sites[frame["name"]] = site
        _attach_frame_site(
            elements[frame["body"]], site, offsets[frame["body"]], frame["placement"]
        )

    contact_sites: dict[str, str] = {}
    for sphere in spec["contact"]["spheres"]:
        s_name = sphere["name"]
        b_name = sphere["body"]
        radius = float(sphere["radius_m"])
        p_body = np.asarray(sphere["position_m"], dtype=float)
        p_mjcf = offsets[b_name][:3, :3] @ p_body + offsets[b_name][:3, 3]

        geom_name = f"contact_{s_name}"
        ET.SubElement(
            elements[b_name],
            "geom",
            name=geom_name,
            type="sphere",
            size=format(radius, ".17g"),
            pos=_numbers(p_mjcf),
            attrib={"class": "contact"},
        )

        site_name = f"contact_site_{s_name}"
        contact_sites[s_name] = site_name
        ET.SubElement(
            elements[b_name],
            "site",
            name=site_name,
            pos=_numbers(p_mjcf),
            size=".005",
        )

    for suffix in ("a", "b"):
        closure_body = spec["closure"][f"body_{suffix}"]
        _attach_frame_site(
            elements[closure_body],
            f"native_closure_{suffix}",
            offsets[closure_body],
            spec["closure"][f"placement_{suffix}"],
        )
    _add_weld_equality(root)
    return frame_sites, contact_sites


def _add_trunk_coupling(root: ET.Element, spec: dict[str, Any]) -> None:
    """Emit the enabled lumbar:thoracic joint equalities (none when off)."""
    items = trunk_coupling_equalities(spec)
    if not items:
        return
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    for item in items:
        ET.SubElement(
            equality,
            "joint",
            name=f"coupling_{item['joint1']}",
            joint1=item["joint1"],
            joint2=item["joint2"],
            polycoef=_numbers(item["polycoef"]),
        )


def _mjcf_root(spec: dict[str, Any]) -> ET.Element:
    """The ``mujoco`` element with compiler, gravity and contact defaults.

    Raises ``ValueError`` when the spec's gravity is not three finite numbers.
    """
    root = ET.Element("mujoco", model="full_body_golf")
    ET.SubElement(
        root, "compiler", angle="radian", autolimits="false", inertiafromgeom="false"
    )
    gravity = np.asarray(spec["gravity_m_s2"], dtype=float)
    if gravity.shape != (3,) or not np.isfinite(gravity).all():
        raise ValueError("Invalid full-body gravity")
    option = ET.SubElement(root, "option", gravity=_numbers(gravity), jacobian="dense")
    ET.SubElement(option, "flag", contact="disable")

    default_root = ET.SubElement(root, "default")
    default_contact = ET.SubElement(
        default_root, "default", attrib={"class": "contact"}
    )
    ET.SubElement(default_contact, "geom", contype="0", conaffinity="0")
    return root


def _grip_manifest(spec: Mapping[str, Any], model_sha: str) -> dict[str, Any]:
    """The composed-club grip binding manifest this model hash certifies.

    Called for its side effect when a consumer requires the binding, and again
    when the spec actually carries a composed club.
    """
    from src.shared.python.grip_contact.binding_manifest import (
        build_spec_grip_binding_manifest,
    )

    return build_spec_grip_binding_manifest(
        spec,
        model_id="full_body_v1_spec_export",
        model_hash=f"sha256:{model_sha}",
        source="src/engines/physics_engines/mujoco/python/full_body_mjcf.py",
        consumer="mujoco.full_body_mjcf",
    )


def _sourced_975d(spec: Mapping[str, Any]) -> Any | None:
    """The Titleist 975D spec when ``spec`` carries that club, else ``None``.

    Preconditions: ``spec["club"]`` length and shaft mass equal
    :data:`~src.shared.python.motion_matching.club_models.TIGER_2000_975D_X100`.
    A catalogue driver returns ``None``, so its export stays byte-identical.
    """
    from src.shared.python.motion_matching.club_models import TIGER_2000_975D_X100

    club = spec.get("club")
    if not isinstance(club, Mapping):
        return None
    try:
        length = float(club["length_m"])
        shaft = float(club["shaft_mass_kg"])
    except (KeyError, TypeError, ValueError):
        return None
    sourced = TIGER_2000_975D_X100
    if (
        abs(length - sourced.length_m) > 1e-9
        or abs(shaft - sourced.shaft_mass_kg) > 1e-9
    ):
        return None
    return sourced


def _append_975d_stations(
    element: ET.Element,
    name: str,
    body: Mapping[str, Any],
    shaft: Mapping[str, Any],
    offset: np.ndarray,
    stations: tuple[tuple[float, float], ...],
) -> None:
    """Add the jointless X100 stations on the shaft line, in the element frame.

    ``stations`` holds ``(spec-body y, mass)`` pairs. Each station keeps the
    shaft solid's x/z offset, is mapped through ``offset`` and takes its mass
    share of the rod inertia, centred on the rod centre, so the welded sum is
    the sourced rod. Raises ``ValueError`` for a non-finite or non-4x4 placement.
    """
    rest = np.asarray(shaft["placement"], dtype=float)
    if rest.shape != (4, 4) or not np.isfinite(rest).all():
        raise ValueError("Titleist 975D shaft placement must be a finite 4x4 matrix")
    rod = _inertia({**body, "solids": [shaft]}, offset)
    centre = np.array(rod["pos"].split(), dtype=float)
    moments = np.array(rod["diaginertia"].split(), dtype=float)
    total = sum(mass for _, mass in stations)
    for index, (y, mass) in enumerate(stations):
        point = np.array([rest[0, 3], y, rest[2, 3]])
        pos = offset[:3, :3] @ point + offset[:3, 3]
        station = ET.SubElement(
            element,
            "body",
            {"name": f"{name}/Shaft Link {index}", "pos": _numbers(pos)},
        )
        ET.SubElement(
            station,
            "inertial",
            {
                "pos": _numbers(centre - pos),
                "quat": rod["quat"],
                "mass": _numbers([mass]),
                "diaginertia": _numbers(moments * (mass / total)),
            },
        )


def _attach_975d_shaft_stations(
    elements: Mapping[str, ET.Element],
    offsets: Mapping[str, np.ndarray],
    spec: Mapping[str, Any],
    split: Mapping[str, Any] | None,
) -> None:
    """Compile the sourced X100 shaft onto a Titleist 975D club body.

    The rigid shaft solid is the mass source. That mass moves onto two
    jointless stations one installed-shaft span apart, so the club subtree
    mass is unchanged, the span plus the grip is the 43.5 in playing length,
    and the non-tip station over that span is the Dynamic Gold X100 linear
    density (about 0.128 kg/m). No shaft joint is added: steel bending
    stiffness is still unmeasured.

    Preconditions, raising ``ValueError``: a 975D club record whose club body
    still carries that spec's rigid shaft solid and an inertial element.
    Postcondition: station mass / span matches the X100 linear density and the
    span is ``length_m - grip_length_m``.
    """
    from src.shared.python.motion_matching.club_models import X100_LINEAR_DENSITY_KG_M

    sourced = _sourced_975d(spec)
    if sourced is None:
        return
    name = club_body_name(spec)
    if name is None or name not in elements:
        raise ValueError("Titleist 975D compile needs the club body")
    body = next(item for item in spec["bodies"] if item["name"] == name)
    solids = list(split["club_solids"]) if split is not None else list(body["solids"])
    shaft = next((s for s in solids if str(s["name"]).endswith("Rigid Shaft")), None)
    if shaft is None:
        raise ValueError("Titleist 975D compile needs the rigid shaft solid")
    shaft_mass = float(shaft["mass_kg"])
    if abs(shaft_mass - sourced.shaft_mass_kg) > 1e-9:
        raise ValueError(
            f"Titleist 975D shaft solid is {shaft_mass} kg, not the sourced X100 shaft"
        )
    span = sourced.length_m - sourced.grip_length_m
    if not math.isfinite(span) or span <= 0:
        raise ValueError(f"Titleist 975D shaft span must be positive, got {span!r}")
    element = elements[name]
    inertial = element.find("inertial")
    if inertial is None:
        raise ValueError("Titleist 975D club body has no inertial")
    kept = {**body, "solids": [s for s in solids if s is not shaft]}
    inertial.attrib.clear()
    inertial.attrib.update(_inertia(kept, offsets[name]))
    tip_mass = 1e-6
    butt_mass = shaft_mass - tip_mass
    stations = ((-span, butt_mass), (0.0, tip_mass))
    _append_975d_stations(element, name, body, shaft, offsets[name], stations)
    density = butt_mass / span
    if abs(density - X100_LINEAR_DENSITY_KG_M) > X100_LINEAR_DENSITY_KG_M * 1e-4:
        raise ValueError(
            f"compiled X100 density {density} kg/m is not the sourced linear density"
        )


def _export_receipt(
    spec: Mapping[str, Any],
    xml: str,
    model_sha: str,
    extra: dict[str, Any],
    frame_sites: Mapping[str, Any],
    contact_sites: Mapping[str, Any],
) -> dict[str, Any]:
    """The export receipt: identity hashes, coordinate order and site inventory."""
    return {
        **extra,
        "representation": "native-full-body-mjcf-v1",
        "model_sha256": model_sha,
        "mjcf_sha256": hashlib.sha256(xml.encode("utf-8")).hexdigest(),
        "coordinate_order": spec["coordinate_order"],
        "frame_sites": frame_sites,
        "contact_sites": contact_sites,
        "execution": "explicit-rigid-closure-and-contact; stock mj_step unqualified",
    }


def export_full_body_mjcf(
    model_bytes: bytes,
    *,
    visual: bool = False,
    appearance: AppearanceDocument | None = None,
    with_head: bool = False,
    require_grip_binding: bool = False,
    neck_limits: bool = False,
    show_contact_spheres: bool = False,
    club_hand_partition: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Export the full-body specification to MJCF with 41 scalar joints and contact sites.

    ``visual=True`` additionally attaches the shared visual skeleton (capsules,
    COM/frame spheres, floor, lights, camera) as massless non-colliding geoms;
    the physics content is identical to the plain export. An ``appearance``
    document (implies ``visual``) restyles that layer with materials,
    textures and smooth meshes; it is never read by the physics path.
    ``with_head`` adds only the visible head and neck to the legacy capsule
    layer (an appearance document already includes them). A full-body-v2
    spec gets one rigid trunk visual per segment (pelvis, ``trunk_lumbar``,
    thorax), each on its own body, so the visuals follow the lumbar and
    thoracic joints (HRG-D3, #13174).

    ``neck_limits=True`` compiles the cited neck ROM (#14553) into ``NeckInput*``;
    off by default (necromatcher needs ``limited="false"`` and hashes that XML).

    ``show_contact_spheres`` keeps the contact spheres in the drawn groups of
    the visual layer; by default they are moved to the hidden group (the
    geoms and sites stay in the model, only their drawing changes, #15280).

    ``club_hand_partition`` compiles the club body without the welded hands
    (#16097): the hand solids move onto :data:`HAND_PARTITION_BODY`, which
    carries the wrist joint, and the club becomes its jointless child. The
    compiled club subtree then reports ``club.total_mass_kg`` instead of club
    plus hands, which is what the 975D authenticity gate measures. Off by
    default so every existing export, and the pinned player archives, stay
    byte-identical; ``_club_hand_split`` refuses a spec whose club record
    contradicts its own solids.
    """
    from src.shared.python.grip_contact.binding_manifest import has_composed_club_spec

    spec = json.loads(model_bytes)
    model_sha = hashlib.sha256(model_bytes).hexdigest()
    if require_grip_binding:
        _grip_manifest(spec, model_sha)
    # Both schemas carry the visual layer: in full-body-v2 the pelvis,
    # trunk_lumbar and thorax each draw their own solid's visuals (HRG-D3).
    require_full_body_schema(spec, consumer="MJCF export")
    if not isinstance(spec.get("closure"), dict):
        raise ValueError("Missing closure specification")
    if not isinstance(spec.get("contact"), dict):
        raise ValueError("Missing contact specification")

    split = _club_hand_split(spec) if club_hand_partition else None
    root = _mjcf_root(spec)
    elements, offsets = _build_full_body_kinematics(root, spec, split)
    _attach_975d_shaft_stations(elements, offsets, spec, split)
    if neck_limits:
        _limit_neck_joints(root)
    frame_sites, contact_sites = _attach_full_body_sites(root, elements, offsets, spec)
    _add_trunk_coupling(root, spec)  # SHOW-A3: optional, off by default
    visual_meta = None
    if visual or with_head or appearance is not None:
        from src.engines.physics_engines.mujoco.python.visual_layer import (
            attach_visual_layer,
        )

        visual_meta = attach_visual_layer(
            root,
            elements,
            offsets,
            spec,
            appearance,
            with_head=with_head,
            show_contact_spheres=show_contact_spheres,
        )

    xml = ET.tostring(root, encoding="unicode")
    extra: dict[str, Any] = {} if visual_meta is None else {"visual_layer": visual_meta}
    if club_hand_partition:
        extra["club_hand_partition"] = _partition_receipt(split)
    if has_composed_club_spec(spec):
        extra["grip_binding"] = _grip_manifest(spec, model_sha)
    return xml, _export_receipt(spec, xml, model_sha, extra, frame_sites, contact_sites)
