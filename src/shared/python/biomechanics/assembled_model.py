"""Assembled MuJoCo golfer model builder and Featherstone spatial inertia oracle (Wave 1C, #16539).

Compiles live IEEE-754 float64 MuJoCo models for bare-hand and club-attached
golfer configurations from the single-source de Leva (1996) Table 4 dataset
(``body_segment_parameters.de_leva_1996``), real club specs, and normalized
clubhead manifests (preserving the ``HELD_DRIVER_HEAD`` read-only guard on
``assets/club_heads/driver-head-460cc.xml``).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET  # nosec B405 # nosemgrep: python.lang.security.use-defused-xml.use-defused-xml - XML construction only
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from src.shared.python.biomechanics.club_manifest import (
    REPO_ROOT,
    SUPPORTED_CLUB_IDS,
    load_and_normalize_clubhead_manifest,
)
from src.shared.python.body_segment_parameters.de_leva_1996 import table4_row
from src.shared.python.core.constants import GRAVITY_M_S2
from src.shared.python.motion_matching.club_models import DRIVER, IRON_7

Array = NDArray[np.float64]

TARGET_GOLFER_MASS_KG: Final[float] = 77.6
CANONICAL_GRAVITY_M_S2: Final[tuple[float, float, float]] = (
    0.0,
    0.0,
    -float(GRAVITY_M_S2),
)
SCAPULA_MASS_FRACTION_EACH: Final[float] = 0.015
SCAPULA_PIVOT_OFFSET_M: Final[float] = 0.14
_CLUB_GRIP_OFFSET_IN_HAND_M: Final[tuple[float, float, float]] = (0.0, 0.0, -0.05)


@dataclass(frozen=True)
class _ClubPhysicsParams:
    """Inertial parameters for a single golf club (shaft+grip and head)."""

    club_id: str
    shaft_mass_kg: float
    shaft_length_m: float
    shaft_com_z_m: float
    shaft_diaginertia: tuple[float, float, float]
    head_pos_in_shaft_m: tuple[float, float, float]
    head_mass_kg: float
    head_com_m: tuple[float, float, float]
    head_fullinertia: tuple[float, float, float, float, float, float]


def _fmt(values: tuple[float, ...] | list[float]) -> str:
    return " ".join(format(float(v), ".17g") for v in values)


def _skew(vec: Array) -> Array:
    """Return the 3x3 skew-symmetric cross-product matrix ``[vec]_x``."""
    x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
    return np.array(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]],
        dtype=np.float64,
    )


def _require_float64_vector(arr: Any, expected_len: int, label: str) -> Array:
    """Reject bool dtype and non-finite entries; return contiguous float64 1-D vector."""
    raw = np.asarray(arr)
    if raw.dtype == np.bool_:
        raise TypeError(f"{label}: boolean dtype forbidden")
    vec = np.asarray(raw, dtype=np.float64)
    if vec.shape != (expected_len,):
        raise ValueError(f"{label}: expected shape ({expected_len},), got {vec.shape}")
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"{label}: non-finite values detected")
    return vec


def _de_leva_principal_moments(
    row_id: str,
    total_mass_kg: float,
    *,
    mass_override_kg: float | None = None,
) -> tuple[float, tuple[float, float, float]]:
    """Return ``(mass_kg, (I_sagittal, I_transverse, I_longitudinal))`` from Table 4."""
    row = table4_row(row_id, "male")
    mass = float(
        mass_override_kg
        if mass_override_kg is not None
        else total_mass_kg * row.mass_fraction
    )
    moments = tuple(float(mass * (rg * row.length_m) ** 2) for rg in row.radii)
    return mass, (moments[0], moments[1], moments[2])


def _resolve_club_physics(club_id: str, manifest: dict[str, Any]) -> _ClubPhysicsParams:
    """Build physical shaft + head inertia parameters from club specs and manifest."""
    if club_id == "7iron_staging":
        shaft_grip_mass = float(IRON_7.shaft_mass_kg + IRON_7.grip_mass_kg)
        length = float(IRON_7.length_m)
        ixx = shaft_grip_mass * (length**2) / 12.0
        izz = 0.5 * shaft_grip_mass * (float(IRON_7.shaft_radius_m) ** 2)
        h_mass = float(IRON_7.head_mass_kg)
        gx, gy, gz = IRON_7.head_gyration_m
        h_inertia = (
            h_mass * gx * gx,
            h_mass * gy * gy,
            h_mass * gz * gz,
            0.0,
            0.0,
            0.0,
        )
        return _ClubPhysicsParams(
            club_id=club_id,
            shaft_mass_kg=shaft_grip_mass,
            shaft_length_m=length,
            shaft_com_z_m=-0.45 * length,
            shaft_diaginertia=(ixx, ixx, izz),
            head_pos_in_shaft_m=(0.0, 0.0, -length),
            head_mass_kg=h_mass,
            head_com_m=(0.0, 0.02, -0.01),
            head_fullinertia=h_inertia,
        )

    if club_id == "3wood_staging":
        shaft_grip_mass = 0.070 + 0.050  # 70 g graphite fairway shaft + 50 g grip
        length = 1.092  # 43.0 in standard 3-wood playing length
        radius = 0.0065
        ixx = shaft_grip_mass * (length**2) / 12.0
        izz = 0.5 * shaft_grip_mass * (radius**2)
        h_mass = 0.210  # standard 3-wood head mass (kg)
        h_inertia = (
            h_mass * 0.036**2,
            h_mass * 0.040**2,
            h_mass * 0.042**2,
            0.0,
            0.0,
            0.0,
        )
        return _ClubPhysicsParams(
            club_id=club_id,
            shaft_mass_kg=shaft_grip_mass,
            shaft_length_m=length,
            shaft_com_z_m=-0.45 * length,
            shaft_diaginertia=(ixx, ixx, izz),
            head_pos_in_shaft_m=(0.0, 0.0, -length),
            head_mass_kg=h_mass,
            head_com_m=(-0.020, 0.030, -0.005),
            head_fullinertia=h_inertia,
        )

    if club_id == "driver_460cc_readonly":
        inertial = manifest["inertial"]
        shaft_grip_mass = float(DRIVER.shaft_mass_kg + DRIVER.grip_mass_kg)
        length = float(DRIVER.length_m)
        ixx = shaft_grip_mass * (length**2) / 12.0
        izz = 0.5 * shaft_grip_mass * (float(DRIVER.shaft_radius_m) ** 2)
        fi = tuple(float(v) for v in inertial["fullinertia_kg_m2"])
        com = tuple(float(v) for v in inertial["com_m"])
        return _ClubPhysicsParams(
            club_id=club_id,
            shaft_mass_kg=shaft_grip_mass,
            shaft_length_m=length,
            shaft_com_z_m=-0.45 * length,
            shaft_diaginertia=(ixx, ixx, izz),
            head_pos_in_shaft_m=(0.0, 0.0, -length),
            head_mass_kg=float(inertial["mass_kg"]),
            head_com_m=(com[0], com[1], com[2]),
            head_fullinertia=(fi[0], fi[1], fi[2], fi[3], fi[4], fi[5]),
        )

    raise ValueError(
        f"Unsupported club_id {club_id!r}; expected one of {SUPPORTED_CLUB_IDS}"
    )


def _add_body(
    parent: ET.Element,
    *,
    name: str,
    pos: tuple[float, float, float],
    mass_kg: float,
    diaginertia: tuple[float, float, float] | None = None,
    fullinertia: tuple[float, float, float, float, float, float] | None = None,
    com_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> ET.Element:
    body = ET.SubElement(
        parent,
        "body",
        {"name": name, "pos": _fmt(pos), "quat": _fmt(quat)},
    )
    inertial_attrs: dict[str, str] = {
        "pos": _fmt(com_pos),
        "mass": format(float(mass_kg), ".17g"),
    }
    if fullinertia is not None:
        inertial_attrs["fullinertia"] = _fmt(fullinertia)
    elif diaginertia is not None:
        inertial_attrs["diaginertia"] = _fmt(diaginertia)
    else:
        raise ValueError(f"Body {name!r} requires diaginertia or fullinertia")
    ET.SubElement(body, "inertial", inertial_attrs)
    return body


def _add_hinge(
    body: ET.Element,
    *,
    name: str,
    axis: tuple[float, float, float],
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    jrange: tuple[float, float] = (-1.57, 1.57),
) -> None:
    ET.SubElement(
        body,
        "joint",
        {
            "name": name,
            "type": "hinge",
            "pos": _fmt(pos),
            "axis": _fmt(axis),
            "range": _fmt(jrange),
            "damping": "0.5",
        },
    )


def _attach_club_subtree(
    parent: ET.Element,
    club: _ClubPhysicsParams,
    *,
    root_pos: tuple[float, float, float] = _CLUB_GRIP_OFFSET_IN_HAND_M,
    root_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> None:
    shaft_body = _add_body(
        parent,
        name="club_shaft",
        pos=root_pos,
        quat=root_quat,
        mass_kg=club.shaft_mass_kg,
        diaginertia=club.shaft_diaginertia,
        com_pos=(0.0, 0.0, club.shaft_com_z_m),
    )
    _add_body(
        shaft_body,
        name="club_head",
        pos=club.head_pos_in_shaft_m,
        mass_kg=club.head_mass_kg,
        fullinertia=club.head_fullinertia,
        com_pos=club.head_com_m,
    )


@dataclass(frozen=True)
class _SegmentInertia:
    """Mass and principal moments of inertia for one rigid body segment."""

    mass_kg: float
    moments: tuple[float, float, float]


@dataclass(frozen=True)
class _GolferSegments:
    """de Leva (1996) Table 4 male segment inertias for the assembled golfer."""

    pelvis: _SegmentInertia
    lumbar: _SegmentInertia
    thorax: _SegmentInertia
    scapula: _SegmentInertia
    head: _SegmentInertia
    upper_arm: _SegmentInertia
    forearm: _SegmentInertia
    hand: _SegmentInertia
    thigh: _SegmentInertia
    shank: _SegmentInertia
    foot: _SegmentInertia


def _de_leva_segment(
    row_id: str,
    total_mass_kg: float,
    *,
    mass_override_kg: float | None = None,
) -> _SegmentInertia:
    """Return one segment's mass and principal moments from de Leva Table 4."""
    mass, moments = _de_leva_principal_moments(
        row_id, total_mass_kg, mass_override_kg=mass_override_kg
    )
    return _SegmentInertia(mass_kg=mass, moments=moments)


def _scapula_solid_box_moments(mass_kg: float) -> tuple[float, float, float]:
    """Return solid-box principal moments for half-extents (0.06, 0.04, 0.025) m.

    The physical 3D box moments strictly satisfy the rigid-body triangle
    inequality ``I_a + I_b > I_c``.
    """
    return (
        mass_kg * (0.04**2 + 0.025**2) / 3.0,
        mass_kg * (0.06**2 + 0.025**2) / 3.0,
        mass_kg * (0.06**2 + 0.04**2) / 3.0,
    )


def _golfer_segments(total_mass_kg: float) -> _GolferSegments:
    """Resolve every assembled-golfer segment from de Leva (1996) Table 4."""
    upper_trunk_row = table4_row("upt_supr_xyph", "male")
    scapula_m = total_mass_kg * SCAPULA_MASS_FRACTION_EACH
    thorax_m_override = total_mass_kg * (
        upper_trunk_row.mass_fraction - 2.0 * SCAPULA_MASS_FRACTION_EACH
    )
    return _GolferSegments(
        pelvis=_de_leva_segment("lpt_omph_midh", total_mass_kg),
        lumbar=_de_leva_segment("mpt_xyph_omph", total_mass_kg),
        thorax=_de_leva_segment(
            "upt_supr_xyph", total_mass_kg, mass_override_kg=thorax_m_override
        ),
        scapula=_SegmentInertia(
            mass_kg=scapula_m, moments=_scapula_solid_box_moments(scapula_m)
        ),
        head=_de_leva_segment("head_vert_cerv", total_mass_kg),
        upper_arm=_de_leva_segment("upper_arm_sjc_ejc", total_mass_kg),
        forearm=_de_leva_segment("forearm_ejc_wjc", total_mass_kg),
        hand=_de_leva_segment("hand_wjc_met3", total_mass_kg),
        thigh=_de_leva_segment("thigh_hjc_kjc", total_mass_kg),
        shank=_de_leva_segment("shank_kjc_ajc", total_mass_kg),
        foot=_de_leva_segment("foot_heel_ttip", total_mass_kg),
    )


def _build_trunk_chain(
    world: ET.Element, segments: _GolferSegments
) -> tuple[ET.Element, ET.Element]:
    """Build the pelvis -> lumbar -> thorax -> head chain; return (pelvis, thorax)."""
    # Pelvis at z = 0.94 m (upright neutral pose: head > thorax > pelvis > feet >= 0)
    pelvis = _add_body(
        world,
        name="pelvis",
        pos=(0.0, 0.0, 0.94),
        mass_kg=segments.pelvis.mass_kg,
        diaginertia=segments.pelvis.moments,
    )
    lumbar = _add_body(
        pelvis,
        name="lumbar",
        pos=(0.0, 0.0, 0.16),
        mass_kg=segments.lumbar.mass_kg,
        diaginertia=segments.lumbar.moments,
    )
    _add_hinge(lumbar, name="lumbar_flexion", axis=(0.0, 1.0, 0.0))
    _add_hinge(lumbar, name="lumbar_lateral", axis=(1.0, 0.0, 0.0))

    thorax = _add_body(
        lumbar,
        name="thorax",
        pos=(0.0, 0.0, 0.22),
        mass_kg=segments.thorax.mass_kg,
        diaginertia=segments.thorax.moments,
    )
    _add_hinge(thorax, name="thorax_twist", axis=(0.0, 0.0, 1.0))

    head = _add_body(
        thorax,
        name="head",
        pos=(0.0, 0.0, 0.32),
        mass_kg=segments.head.mass_kg,
        diaginertia=segments.head.moments,
    )
    _add_hinge(head, name="neck_flexion", axis=(0.0, 1.0, 0.0))
    return pelvis, thorax


def _build_arm_chain(
    thorax: ET.Element,
    *,
    side: str,
    y_sign: float,
    segments: _GolferSegments,
    club: _ClubPhysicsParams | None,
) -> None:
    """Build one scapula -> upper arm -> forearm -> hand chain on ``thorax``."""
    # Scapula body origin sits laterally at the acromion (y = +/-0.18 m);
    # sternoclavicular elevation hinge sits medially at (0, -/+0.14, 0).
    # Left axis = +X (+1, 0, 0): (+X) x (+Y) = +Z (superior elevation).
    # Right axis = -X (-1, 0, 0): (-X) x (-Y) = +Z (mirrored superior elevation).
    scap = _add_body(
        thorax,
        name=f"{side}_scapula",
        pos=(0.0, y_sign * 0.18, 0.20),
        mass_kg=segments.scapula.mass_kg,
        diaginertia=segments.scapula.moments,
    )
    _add_hinge(
        scap,
        name=f"{side}_scapula_elevation",
        pos=(0.0, -y_sign * SCAPULA_PIVOT_OFFSET_M, 0.0),
        axis=(y_sign, 0.0, 0.0),
        jrange=(-0.35, 0.60),
    )
    _add_hinge(
        scap,
        name=f"{side}_scapula_protraction",
        pos=(0.0, -y_sign * SCAPULA_PIVOT_OFFSET_M, 0.0),
        axis=(0.0, 0.0, y_sign),
        jrange=(-0.50, 0.50),
    )
    uarm = _add_body(
        scap,
        name=f"{side}_upper_arm",
        pos=(0.0, y_sign * 0.02, -0.02),
        mass_kg=segments.upper_arm.mass_kg,
        diaginertia=segments.upper_arm.moments,
        com_pos=(0.0, 0.0, -0.14),
    )
    _add_hinge(uarm, name=f"{side}_shoulder_flexion", axis=(0.0, 1.0, 0.0))
    farm = _add_body(
        uarm,
        name=f"{side}_forearm",
        pos=(0.0, 0.0, -0.28),
        mass_kg=segments.forearm.mass_kg,
        diaginertia=segments.forearm.moments,
        com_pos=(0.0, 0.0, -0.13),
    )
    _add_hinge(farm, name=f"{side}_elbow_flexion", axis=(0.0, 1.0, 0.0))
    hand = _add_body(
        farm,
        name=f"{side}_hand",
        pos=(0.0, 0.0, -0.27),
        mass_kg=segments.hand.mass_kg,
        diaginertia=segments.hand.moments,
        com_pos=(0.0, 0.0, -0.043),
    )
    _add_hinge(hand, name=f"{side}_wrist_flexion", axis=(0.0, 1.0, 0.0))
    if side == "left" and club is not None:
        _attach_club_subtree(hand, club)


def _build_leg_chain(
    pelvis: ET.Element,
    *,
    side: str,
    y_sign: float,
    segments: _GolferSegments,
) -> None:
    """Build one thigh -> shank -> foot chain on ``pelvis``."""
    thigh = _add_body(
        pelvis,
        name=f"{side}_thigh",
        pos=(0.0, y_sign * 0.09, -0.04),
        mass_kg=segments.thigh.mass_kg,
        diaginertia=segments.thigh.moments,
        com_pos=(0.0, 0.0, -0.18),
    )
    _add_hinge(thigh, name=f"{side}_hip_flexion", axis=(0.0, 1.0, 0.0))
    shank = _add_body(
        thigh,
        name=f"{side}_shank",
        pos=(0.0, 0.0, -0.42),
        mass_kg=segments.shank.mass_kg,
        diaginertia=segments.shank.moments,
        com_pos=(0.0, 0.0, -0.19),
    )
    _add_hinge(shank, name=f"{side}_knee_flexion", axis=(0.0, 1.0, 0.0))
    foot = _add_body(
        shank,
        name=f"{side}_foot",
        pos=(0.0, 0.0, -0.40),
        mass_kg=segments.foot.mass_kg,
        diaginertia=segments.foot.moments,
        com_pos=(0.06, 0.0, -0.03),
    )
    _add_hinge(foot, name=f"{side}_ankle_flexion", axis=(0.0, 1.0, 0.0))


def _build_golfer_mjcf_xml(
    *,
    total_mass_kg: float,
    club: _ClubPhysicsParams | None,
) -> str:
    """Construct a complete right-handed z_up_rh golfer MJCF with de Leva (1996) masses."""
    root = ET.Element("mujoco", {"model": "wave1c_assembled_golfer"})
    ET.SubElement(
        root,
        "compiler",
        {"angle": "radian", "coordinate": "local", "inertiafromgeom": "false"},
    )
    ET.SubElement(
        root,
        "option",
        {
            "timestep": "0.002",
            "gravity": _fmt(CANONICAL_GRAVITY_M_S2),
            "integrator": "RK4",
        },
    )
    world = ET.SubElement(root, "worldbody")

    segments = _golfer_segments(total_mass_kg)

    pelvis, thorax = _build_trunk_chain(world, segments)

    for side, y_sign in (("left", 1.0), ("right", -1.0)):
        _build_arm_chain(thorax, side=side, y_sign=y_sign, segments=segments, club=club)
        _build_leg_chain(pelvis, side=side, y_sign=y_sign, segments=segments)

    return ET.tostring(root, encoding="unicode")


def _build_standalone_club_mjcf_xml(
    club: _ClubPhysicsParams,
    *,
    root_pos: tuple[float, float, float],
    root_quat: tuple[float, float, float, float],
) -> str:
    """Construct an independent club-only MJCF positioned at a given world pose."""
    root = ET.Element("mujoco", {"model": f"standalone_club_{club.club_id}"})
    ET.SubElement(
        root,
        "compiler",
        {"angle": "radian", "coordinate": "local", "inertiafromgeom": "false"},
    )
    ET.SubElement(root, "option", {"gravity": _fmt(CANONICAL_GRAVITY_M_S2)})
    world = ET.SubElement(root, "worldbody")
    _attach_club_subtree(world, club, root_pos=root_pos, root_quat=root_quat)
    return ET.tostring(root, encoding="unicode")


def _spatial_inertia_of_mj_model(
    mj_module: Any,
    mj_model: Any,
    mj_data: Any,
    origin_world: Array,
) -> Array:
    """Accumulate the 6x6 Featherstone spatial inertia matrix at ``origin_world``."""
    mj_module.mj_kinematics(mj_model, mj_data)
    i_rot_o = np.zeros((3, 3), dtype=np.float64)
    c_skew = np.zeros((3, 3), dtype=np.float64)
    total_mass = 0.0
    eye3 = np.eye(3, dtype=np.float64)

    for bid in range(1, int(mj_model.nbody)):
        mass = float(mj_model.body_mass[bid])
        if not math.isfinite(mass) or mass < 0.0:
            raise ValueError(f"Body {bid} has invalid mass {mass!r}")
        if mass == 0.0:
            continue
        c_vec = np.asarray(mj_data.xipos[bid], dtype=np.float64) - origin_world
        rot_i = np.asarray(mj_data.ximat[bid], dtype=np.float64).reshape(3, 3)
        diag_i = np.asarray(mj_model.body_inertia[bid], dtype=np.float64)
        i_com_world = rot_i @ np.diag(diag_i) @ rot_i.T
        c_dot_c = float(np.dot(c_vec, c_vec))
        i_rot_o += i_com_world + mass * (c_dot_c * eye3 - np.outer(c_vec, c_vec))
        c_skew += mass * _skew(c_vec)
        total_mass += mass

    spatial = np.zeros((6, 6), dtype=np.float64)
    spatial[:3, :3] = i_rot_o
    spatial[:3, 3:] = c_skew
    spatial[3:, :3] = -c_skew
    spatial[3:, 3:] = total_mass * eye3
    return spatial


class AssembledGolferModel:
    """Live compiled MuJoCo assembled golfer (bare-hand or club-attached)."""

    def __init__(
        self,
        *,
        xml: str,
        club_id: str | None,
        club_params: _ClubPhysicsParams | None,
        club_manifest: dict[str, Any] | None,
    ) -> None:
        mj: Any = import_module("mujoco")
        self._mj: Any = mj
        self.xml = xml
        self.club_id = club_id
        self._club_params = club_params
        self.club_manifest = club_manifest
        model_cls = mj.MjModel
        self._model: Any = model_cls.from_xml_string(xml)
        self._data: Any = mj.MjData(self._model)
        obj_types = mj.mjtObj
        body_type = obj_types.mjOBJ_BODY
        joint_type = obj_types.mjOBJ_JOINT
        self._body_ids: dict[str, int] = {
            str(mj.mj_id2name(self._model, body_type, bid)): bid
            for bid in range(1, int(self._model.nbody))
        }
        self._joint_qpos_adr: dict[str, int] = {
            str(mj.mj_id2name(self._model, joint_type, jid)): int(
                self._model.jnt_qposadr[jid]
            )
            for jid in range(int(self._model.njnt))
        }

    def neutral_qpos(self) -> Array:
        """Return a fresh float64 copy of the neutral pose vector ``q0``."""
        return np.array(self._model.qpos0, dtype=np.float64, copy=True)

    def total_mass_kg(self) -> float:
        """Return total assembled mass across all rigid bodies in kg."""
        return float(np.sum(np.asarray(self._model.body_mass, dtype=np.float64)))

    def gravity_m_s2(self) -> Array:
        """Return the compiled world gravity vector in m/s^2."""
        opt = self._model.opt
        return np.array(opt.gravity, dtype=np.float64, copy=True)

    def all_body_names(self) -> tuple[str, ...]:
        """Return every non-world rigid body name in the compiled model."""
        return tuple(self._body_ids.keys())

    def body_mass_kg(self, body_name: str) -> float:
        """Return mass of ``body_name`` in kg."""
        bid = self._resolve_body_id(body_name)
        return float(self._model.body_mass[bid])

    def body_local_inertia_tensor(self, body_name: str) -> Array:
        """Return the 3x3 local CoM inertia tensor of ``body_name`` in its body frame."""
        bid = self._resolve_body_id(body_name)
        diag_i = np.asarray(self._model.body_inertia[bid], dtype=np.float64)
        iquat = np.asarray(self._model.body_iquat[bid], dtype=np.float64)
        rot_flat = np.zeros(9, dtype=np.float64)
        self._mj.mju_quat2Mat(rot_flat, iquat)
        rot = rot_flat.reshape(3, 3)
        return np.asarray(rot @ np.diag(diag_i) @ rot.T, dtype=np.float64)

    def with_dof_delta(self, q: Array, dof_name: str, delta: float) -> Array:
        """Return a new float64 ``qpos`` with ``delta`` added to ``dof_name``."""
        if isinstance(delta, bool) or not isinstance(delta, (int, float, np.floating)):
            raise TypeError(f"delta must be numeric float, got {type(delta).__name__}")
        delta_f = float(delta)
        if not math.isfinite(delta_f):
            raise ValueError(f"delta must be finite, got {delta_f!r}")
        if dof_name not in self._joint_qpos_adr:
            raise KeyError(f"Unknown DOF {dof_name!r}")
        q_vec = _require_float64_vector(q, int(self._model.nq), "q")
        out = q_vec.copy()
        out[self._joint_qpos_adr[dof_name]] += delta_f
        return out

    def _resolve_body_id(self, body_name: str) -> int:
        if body_name not in self._body_ids:
            raise KeyError(f"Unknown body {body_name!r}")
        return self._body_ids[body_name]

    def _run_kinematics(self, q: Array) -> None:
        q_vec = _require_float64_vector(q, int(self._model.nq), "q")
        self._data.qpos[:] = q_vec
        self._mj.mj_kinematics(self._model, self._data)

    def body_world_pos(self, q: Array, body_name: str) -> Array:
        """Evaluate world position of ``body_name`` at pose ``q``."""
        bid = self._resolve_body_id(body_name)
        self._run_kinematics(q)
        return np.array(self._data.xpos[bid], dtype=np.float64, copy=True)

    def body_world_rot(self, q: Array, body_name: str) -> Array:
        """Evaluate world 3x3 rotation matrix of ``body_name`` at pose ``q``."""
        bid = self._resolve_body_id(body_name)
        self._run_kinematics(q)
        return np.array(self._data.xmat[bid], dtype=np.float64, copy=True).reshape(3, 3)

    def body_world_quat(self, q: Array, body_name: str) -> Array:
        """Evaluate world unit quaternion ``(w, x, y, z)`` of ``body_name`` at ``q``."""
        bid = self._resolve_body_id(body_name)
        self._run_kinematics(q)
        return np.array(self._data.xquat[bid], dtype=np.float64, copy=True)

    def composite_spatial_inertia(self, q: Array, origin_world: Array) -> Array:
        """Compute 6x6 Featherstone spatial inertia of the full model at ``origin_world``."""
        origin = _require_float64_vector(origin_world, 3, "origin_world")
        self._run_kinematics(q)
        return _spatial_inertia_of_mj_model(self._mj, self._model, self._data, origin)

    def standalone_club_spatial_inertia(
        self, club_id: str, q: Array, origin_world: Array
    ) -> Array:
        """Compile an independent club-only MuJoCo model at the attached club pose."""
        if self._club_params is None or self.club_id != club_id:
            raise ValueError(
                f"Model is not assembled with club_id={club_id!r} (got {self.club_id!r})"
            )
        origin = _require_float64_vector(origin_world, 3, "origin_world")
        shaft_pos = self.body_world_pos(q, "club_shaft")
        shaft_quat = self.body_world_quat(q, "club_shaft")
        standalone_xml = _build_standalone_club_mjcf_xml(
            self._club_params,
            root_pos=(float(shaft_pos[0]), float(shaft_pos[1]), float(shaft_pos[2])),
            root_quat=(
                float(shaft_quat[0]),
                float(shaft_quat[1]),
                float(shaft_quat[2]),
                float(shaft_quat[3]),
            ),
        )
        mj = self._mj
        model_cls = mj.MjModel
        club_model = model_cls.from_xml_string(standalone_xml)
        club_data = mj.MjData(club_model)
        return _spatial_inertia_of_mj_model(mj, club_model, club_data, origin)


def assemble_golfer_model(
    club_id: str | None = None,
    *,
    repo_root: Path | None = None,
) -> AssembledGolferModel:
    """Compile a live MuJoCo assembled golfer (bare-hand or single club attached).

    Preconditions:
      - ``club_id`` is ``None`` (bare-hand) or a supported club ID in
        :data:`SUPPORTED_CLUB_IDS`.
    Postconditions:
      - Bare-hand model mass equals ``77.6 kg`` (de Leva 1996 Table 4 male fractions).
      - Club-attached model adds exactly one club subtree after normalizing and
        validating its clubhead manifest (preserving ``HELD_DRIVER_HEAD``).
    """
    root = REPO_ROOT if repo_root is None else Path(repo_root)
    manifest: dict[str, Any] | None = None
    club_params: _ClubPhysicsParams | None = None
    if club_id is not None:
        manifest = load_and_normalize_clubhead_manifest(club_id, repo_root=root)
        club_params = _resolve_club_physics(club_id, manifest)

    xml = _build_golfer_mjcf_xml(
        total_mass_kg=TARGET_GOLFER_MASS_KG,
        club=club_params,
    )
    return AssembledGolferModel(
        xml=xml,
        club_id=club_id,
        club_params=club_params,
        club_manifest=manifest,
    )


def compute_composite_spatial_inertia_at_origin(
    model: AssembledGolferModel,
    q: Array,
    origin_world: Array,
) -> Array:
    """Compute the 6x6 Featherstone spatial inertia matrix at ``origin_world``."""
    return model.composite_spatial_inertia(q, origin_world)


def compute_standalone_club_spatial_inertia_at_origin(
    attached_model: AssembledGolferModel,
    club_id: str,
    q: Array,
    origin_world: Array,
) -> Array:
    """Compute the independent standalone club 6x6 spatial inertia at ``origin_world``."""
    return attached_model.standalone_club_spatial_inertia(club_id, q, origin_world)


def forward_kinematics_body_pos(
    model: AssembledGolferModel,
    q: Array,
    body_name: str,
) -> Array:
    """Return the float64 world position ``(3,)`` of ``body_name`` at pose ``q``."""
    return model.body_world_pos(q, body_name)


def forward_kinematics_body_rot(
    model: AssembledGolferModel,
    q: Array,
    body_name: str,
) -> Array:
    """Return the float64 world rotation matrix ``(3, 3)`` of ``body_name`` at ``q``."""
    return model.body_world_rot(q, body_name)
