"""Canonical-v2 exact-mass ``.osim`` builder and ID parity gate (#15793 A3)."""

from __future__ import annotations

import hashlib
import math
import xml.etree.ElementTree as ET  # noqa: N817, S405  # nosemgrep: python.lang.security.use-defused-xml.use-defused-xml
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Final

import numpy as np
import numpy.typing as npt
from defusedxml import ElementTree as SafeET

from src.config.parity_tolerances_loader import require_within_registered_budget
from src.engines.physics_engines.opensim.python.motion_matching.skeleton_dimension_audit import (
    OsimSkeletonAuditReport,
    audit_osim_skeleton_dimensions,
)
from src.shared.python.core.physics_constants import GRAVITY_M_S2

Vec3 = tuple[float, float, float]
Inertia6 = tuple[float, float, float, float, float, float]
InertiaInput = Sequence[float] | Sequence[Sequence[float]] | npt.NDArray[np.float64]

DEFAULT_RELATIVE_L2_TOL: Final[float] = 1e-3
DEFAULT_TORQUE_FLOOR_NM: Final[float] = 0.01
DEFAULT_GRAVITY_VECTOR_M_S2: Final[Vec3] = (0.0, -float(GRAVITY_M_S2), 0.0)
_JOINT_TYPES: Final[frozenset[str]] = frozenset(
    {"PinJoint", "WeldJoint", "FreeJoint", "UniversalJoint", "CustomJoint"}
)


def _req_str(value: object, name: str) -> str:
    """Validate that ``value`` is a non-empty stripped string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _req_vec3(value: object, name: str) -> Vec3:
    """Validate that ``value`` is a finite 3-vector."""
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite 3-vector") from exc
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 3-vector")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _validate_inertia(raw: object) -> Inertia6:
    """Validate symmetry, positive-definiteness, and triangle inequality."""
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("inertia_kg_m2 must be a 6-tuple or 3x3 matrix") from exc
    if not np.all(np.isfinite(arr)):
        raise ValueError("inertia_kg_m2 must be finite")
    if arr.shape == (3, 3):
        if not np.allclose(arr, arr.T, atol=1e-9, rtol=0.0):
            raise ValueError("inertia tensor must be symmetric")
        m = 0.5 * (arr + arr.T)
        d, off = np.diag(m), (m[0, 1], m[0, 2], m[1, 2])
        ixx, iyy, izz, ixy, ixz, iyz = map(float, (*d, *off))
    elif arr.shape == (6,):
        ixx, iyy, izz, ixy, ixz, iyz = (float(v) for v in arr)
        m = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], float)
    else:
        raise ValueError("inertia_kg_m2 must have shape (6,) or (3, 3)")
    eigs = np.linalg.eigvalsh(m)
    if np.any(eigs <= 0.0):
        raise ValueError("inertia tensor must be positive-definite (eig > 0)")
    if eigs[0] + eigs[1] <= eigs[2] or min(ixx + iyy - izz, ixx + izz - iyy) <= 0.0:
        raise ValueError("inertia tensor violates triangle inequality")
    if iyy + izz <= ixx:
        raise ValueError("inertia tensor violates triangle inequality")
    return (ixx, iyy, izz, ixy, ixz, iyz)


def _fmt(values: Sequence[float]) -> str:
    """Format float values with exact IEEE-754 round-trip precision."""
    return " ".join(repr(float(v)) for v in values)


@dataclass(frozen=True)
class BodyInertialSpec:
    """Exact inertial specification for one OpenSim rigid body."""

    name: str
    mass_kg: float
    mass_center_m: Vec3 = (0.0, 0.0, 0.0)
    inertia_kg_m2: InertiaInput = (1e-4, 1e-4, 1e-4, 0.0, 0.0, 0.0)
    parent_body: str = "ground"
    joint_name: str | None = None
    joint_type: str = "PinJoint"
    parent_offset_m: Vec3 = (0.0, 0.0, 0.0)
    child_offset_m: Vec3 = (0.0, 0.0, 0.0)
    coordinate_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate mass positivity, inertia physics, and joint metadata."""
        m = self.mass_kg
        if isinstance(m, bool) or not isinstance(m, (int, float)) or m <= 0.0:
            raise ValueError(f"mass_kg must be positive, got {m!r}")
        if not math.isfinite(float(m)):
            raise ValueError(f"mass_kg must be finite, got {m!r}")
        jt = _req_str(self.joint_type, "joint_type")
        if jt not in _JOINT_TYPES:
            raise ValueError(f"unsupported joint_type {jt!r}")
        cs = tuple(_req_str(c, "coordinate_names[]") for c in self.coordinate_names)
        if len(set(cs)) != len(cs):
            raise ValueError("coordinate_names must be unique")
        sa = object.__setattr__
        for k in ("mass_center_m", "parent_offset_m", "child_offset_m"):
            sa(self, k, _req_vec3(getattr(self, k), k))
        sa(self, "name", _req_str(self.name, "name"))
        sa(self, "mass_kg", float(m))
        sa(self, "inertia_kg_m2", _validate_inertia(self.inertia_kg_m2))
        sa(self, "parent_body", _req_str(self.parent_body, "parent_body"))
        jn = _req_str(self.joint_name, "joint_name") if self.joint_name else None
        sa(self, "joint_name", jn)
        sa(self, "joint_type", jt)
        sa(self, "coordinate_names", cs)


@dataclass(frozen=True)
class ExactMassOsimBuildResult:
    """Result returned by ``generate_exact_mass_osim_xml``."""

    model_name: str
    xml_text: str
    body_count: int
    total_mass_kg: float
    body_masses_kg: Mapping[str, float] = field(default_factory=dict)
    xml_sha256: str = ""
    output_path: str | None = None
    audit_report: OsimSkeletonAuditReport | None = None

    def __post_init__(self) -> None:
        """Freeze ``body_masses_kg`` as an immutable mapping proxy."""
        frozen = MappingProxyType(dict(self.body_masses_kg))
        object.__setattr__(self, "body_masses_kg", frozen)


@dataclass(frozen=True)
class InverseDynamicsParityReport:
    """Fail-closed parity gate report for gravity and inverse-dynamics torques."""

    passed: bool
    gravity_relative_l2: float
    id_torque_relative_l2: float
    relative_l2_tol: float
    floor_nm: float
    gravity_max_abs_nm: float
    id_torque_max_abs_nm: float
    violations: tuple[str, ...] = ()


def _write_inertials(body_el: ET.Element, spec: BodyInertialSpec) -> None:
    """Populate ``mass``, ``mass_center``, and ``inertia`` on ``body_el``."""
    inert_seq: Sequence[float] = spec.inertia_kg_m2  # type: ignore[assignment]
    vals = (repr(spec.mass_kg), _fmt(spec.mass_center_m), _fmt(inert_seq))
    for tag, txt in zip(("mass", "mass_center", "inertia"), vals, strict=True):
        child = body_el.find(tag)
        if child is None:
            child = ET.SubElement(body_el, tag)
        child.text = txt


def _sub(
    parent: ET.Element, tag: str, text: str | None = None, **kw: str
) -> ET.Element:
    """Create a child XML element with optional attributes and text."""
    el = ET.SubElement(parent, tag, kw)
    if text is not None:
        el.text = text
    return el


def _build_osim_tree(
    specs: Sequence[BodyInertialSpec], model_name: str, grav: Vec3
) -> ET.Element:
    """Build a fresh OpenSim 4.0 ``OpenSimDocument`` XML tree from ``specs``."""
    doc = ET.Element("OpenSimDocument", {"Version": "40000"})
    model = _sub(doc, "Model", name=model_name)
    _sub(model, "Ground", name="ground")
    _sub(model, "gravity", _fmt(grav))
    _sub(model, "length_units", "meters")
    _sub(model, "force_units", "N")
    bodies = _sub(_sub(model, "BodySet", name="bodyset"), "objects")
    joints = _sub(_sub(model, "JointSet", name="jointset"), "objects")
    _sub(_sub(model, "ForceSet", name="forceset"), "objects")
    for s in specs:
        _write_inertials(_sub(bodies, "Body", name=s.name), s)
        jn = s.joint_name or f"{s.parent_body}_to_{s.name}"
        pf, cf = f"{s.parent_body}_offset", f"{s.name}_offset"
        j = _sub(joints, s.joint_type, name=jn)
        _sub(j, "socket_parent_frame", pf)
        _sub(j, "socket_child_frame", cf)
        cel = _sub(j, "coordinates")
        auto = (f"{jn}_coord_0",) if s.joint_type == "PinJoint" else ()
        for cn in s.coordinate_names or auto:
            _sub(cel, "Coordinate", name=cn)
        fel = _sub(j, "frames")
        pref = "/ground" if s.parent_body == "ground" else f"/bodyset/{s.parent_body}"
        for fn, pr, off in (
            (pf, pref, s.parent_offset_m),
            (cf, f"/bodyset/{s.name}", s.child_offset_m),
        ):
            f_el = _sub(fel, "PhysicalOffsetFrame", name=fn)
            _sub(f_el, "socket_parent", pr)
            _sub(f_el, "translation", _fmt(off))
            _sub(f_el, "orientation", "0 0 0")
    ET.indent(doc, space="\t")
    return doc


def _patch_osim(
    template_path: Path, specs: Sequence[BodyInertialSpec]
) -> tuple[ET.Element, str, dict[str, float]]:
    """Parse ``template_path`` via defusedxml and overwrite body inertials."""
    root = SafeET.parse(template_path).getroot()
    model = root if root.tag == "Model" else root.find("Model")
    if model is None:
        raise ValueError(f"Template .osim missing <Model>: {template_path}")
    bmap = {
        b.attrib.get("name", ""): b for b in model.findall("./BodySet/objects/Body")
    }
    for s in specs:
        if s.name not in bmap:
            raise ValueError(f"Template .osim missing body {s.name!r}")
        _write_inertials(bmap[s.name], s)
    masses = {n: float(el.findtext("mass") or 0.0) for n, el in bmap.items()}
    return root, model.attrib.get("name", ""), masses


def generate_exact_mass_osim_xml(
    bodies: Sequence[BodyInertialSpec],
    *,
    model_name: str = "canonical_v2_exact_mass",
    output_path: Path | str | None = None,
    template_osim_path: Path | str | None = None,
    gravity_m_s2: Vec3 = DEFAULT_GRAVITY_VECTOR_M_S2,
) -> ExactMassOsimBuildResult:
    """Generate a canonical-v2 exact-mass OpenSim ``.osim`` XML model."""
    specs = tuple(bodies)
    if not specs or not all(isinstance(s, BodyInertialSpec) for s in specs):
        raise ValueError("bodies must be a non-empty sequence of BodyInertialSpec")
    if len({s.name for s in specs}) != len(specs):
        raise ValueError("bodies must have unique body names")
    cname = _req_str(model_name, "model_name")
    grav = _req_vec3(gravity_m_s2, "gravity_m_s2")
    if template_osim_path is not None:
        root, rname, masses = _patch_osim(Path(template_osim_path), specs)
        fn = rname or cname
    else:
        root, fn = _build_osim_tree(specs, cname, grav), cname
        masses = {s.name: s.mass_kg for s in specs}

    hdr = '<?xml version="1.0" encoding="UTF-8" ?>\n'
    xml = hdr + ET.tostring(root, encoding="unicode")
    SafeET.fromstring(xml)
    sha = hashlib.sha256(xml.encode("utf-8")).hexdigest()
    out_s: str | None = None
    aud: OsimSkeletonAuditReport | None = None
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(xml, encoding="utf-8")
        out_s = str(out)
        ref = {s.name: s.mass_kg for s in specs}
        aud = audit_osim_skeleton_dimensions(
            out, reference_masses=ref, mass_tolerance_kg=0.0
        )
        if not aud.passed:
            raise ValueError(f"Exact-mass audit failed: {aud.violations}")
    tot = sum(masses.values())
    return ExactMassOsimBuildResult(fn, xml, len(masses), tot, masses, sha, out_s, aud)


def _align_pair(
    mj_data: object, os_data: object, label: str
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], str | None]:
    """Align paired MuJoCo and OpenSim torque arrays or coordinate mappings."""
    empty = np.empty(0, dtype=np.float64)
    if isinstance(mj_data, Mapping) != isinstance(os_data, Mapping):
        return empty, empty, f"type_mismatch:{label}"
    try:
        if isinstance(mj_data, Mapping) and isinstance(os_data, Mapping):
            keys = tuple(sorted(mj_data))
            if not keys or keys != tuple(sorted(os_data)):
                return empty, empty, f"key_mismatch:{label}"
            mj = np.stack([np.asarray(mj_data[k], float) for k in keys], -1)
            os_a = np.stack([np.asarray(os_data[k], float) for k in keys], -1)
        else:
            mj, os_a = np.asarray(mj_data, float), np.asarray(os_data, float)
    except (TypeError, ValueError):
        return empty, empty, f"shape_mismatch:{label}"
    if mj.shape != os_a.shape or mj.size == 0 or mj.ndim == 0:
        return empty, empty, f"shape_mismatch:{label}"
    if not (np.all(np.isfinite(mj)) and np.all(np.isfinite(os_a))):
        return empty, empty, f"non_finite_values:{label}"
    return mj, os_a, None


def _rel_l2(
    ref: npt.NDArray[np.float64], cand: npt.NDArray[np.float64], floor: float
) -> tuple[float, float]:
    """Compute worst-case per-state relative L2 error with floor and max abs."""
    diff = cand - ref
    denom = np.maximum(np.linalg.norm(ref, axis=-1), floor)
    rel = float(np.max(np.linalg.norm(diff, axis=-1) / denom))
    return rel, float(np.max(np.abs(diff)))


def evaluate_inverse_dynamics_parity(
    mujoco_gravity_nm: Mapping[str, npt.ArrayLike] | npt.ArrayLike,
    opensim_gravity_nm: Mapping[str, npt.ArrayLike] | npt.ArrayLike,
    mujoco_id_torques_nm: Mapping[str, npt.ArrayLike] | npt.ArrayLike,
    opensim_id_torques_nm: Mapping[str, npt.ArrayLike] | npt.ArrayLike,
    *,
    relative_l2_tol: float = DEFAULT_RELATIVE_L2_TOL,
    floor_nm: float = DEFAULT_TORQUE_FLOOR_NM,
) -> InverseDynamicsParityReport:
    """Gate OpenSim gravity loads and instantaneous ID torques against MuJoCo."""
    tol = require_within_registered_budget(
        relative_l2_tol,
        "instantaneous_dynamics",
        "relative_l2",
        parameter="relative_l2_tol",
    )
    floor = require_within_registered_budget(
        floor_nm,
        "instantaneous_dynamics",
        "torque_floor_nm",
        parameter="floor_nm",
    )
    mj_g, os_g, err_g = _align_pair(mujoco_gravity_nm, opensim_gravity_nm, "gravity")
    mj_i, os_i, err_i = _align_pair(
        mujoco_id_torques_nm, opensim_id_torques_nm, "inverse_dynamics"
    )
    viols = [e for e in (err_g, err_i) if e is not None]
    g_rel = id_rel = g_abs = id_abs = math.nan
    if not viols:
        g_rel, g_abs = _rel_l2(mj_g, os_g, floor)
        id_rel, id_abs = _rel_l2(mj_i, os_i, floor)
        if g_rel > tol:
            viols.append("gravity_load_parity_exceeded")
        if id_rel > tol:
            viols.append("inverse_dynamics_torque_parity_exceeded")
    vt = tuple(viols)
    return InverseDynamicsParityReport(
        not vt, g_rel, id_rel, tol, floor, g_abs, id_abs, vt
    )
