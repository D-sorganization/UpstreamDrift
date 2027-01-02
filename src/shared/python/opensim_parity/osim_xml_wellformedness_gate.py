"""Fail-closed .osim XML well-formedness, quarantine & clone gate (Refs #15793)."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Literal

import defusedxml.ElementTree as ET
import numpy as np
from defusedxml.common import DefusedXmlException

from src.shared.python.contracts import ContractViolationError
from src.shared.python.core.physics_constants import GRAVITY_M_S2
from src.shared.python.opensim_parity.osim_xml_reader import (
    OsimXmlSyntaxError,
    parse_osim_xml,
)

ModelRole = Literal["track_a_canonical_v2", "track_b_rajagopal_80m"]
# The generated full_body_anthro_* models carry OpenSim's C++ scoped tags and
# parse cleanly through osim_xml_reader; the quarantine list stays empty until
# a genuinely broken asset is proven.
QUARANTINED_BROKEN_OSIM_RELPATHS: frozenset[str] = frozenset()
R_UD_FROM_OSIM: np.ndarray = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64
)
R_UD_FROM_OSIM.setflags(write=False)
_IDENTITY: np.ndarray = np.eye(3, dtype=np.float64)
_IDENTITY.setflags(write=False)

_GRAVITY_Z_UP = np.array([0.0, 0.0, -GRAVITY_M_S2], dtype=np.float64)
_GRAVITY_Y_UP = np.array([0.0, -GRAVITY_M_S2, 0.0], dtype=np.float64)
_DTD_RE = re.compile(rb"<!(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_SHA256_HEX_RE = re.compile(r"[0-9a-f]{64}")
_ROLES: frozenset[str] = frozenset({"track_a_canonical_v2", "track_b_rajagopal_80m"})


class OsimParityGateError(ContractViolationError, ValueError):
    """Base contract violation for OpenSim XML admission gates."""

    def __init__(self, message: str, value: object = None) -> None:
        super().__init__("OsimParityGate", message, value)


class OsimNumericContractError(OsimParityGateError): ...


class OsimXmlSecurityError(OsimParityGateError): ...


class OsimQuarantinedAssetError(OsimParityGateError): ...


class OsimPhysicalInvariantError(OsimParityGateError): ...


class OsimRoleAdmissionError(OsimParityGateError): ...


class UnscaledModelCloneError(OsimParityGateError): ...


class OsimXmlParseError(OsimParityGateError):
    """Raised on empty, unreadable, or malformed .osim XML with line/col info."""

    def __init__(self, relpath: str, line: int, column: int, detail: str) -> None:
        self.relpath, self.line = relpath, line
        self.column, self.detail = column, detail
        super().__init__(f"{relpath}:{line}:{column}: {detail}")


@dataclass(frozen=True, slots=True)
class OsimBodySummaryV1:
    """Immutable z-up rigid-body mass and inertia summary."""

    name: str
    mass_kg: float
    com_z_up_m: np.ndarray
    inertia_z_up_kgm2: np.ndarray


@dataclass(frozen=True, slots=True)
class OsimModelSummaryV1:
    """Immutable z-up summary of a parsed .osim XML model."""

    model_name: str
    opensim_doc_version: str
    file_sha256: str
    frame_id: Literal["z_up_rh"]
    gravity_z_up_m_s2: np.ndarray
    body_count: int
    coordinate_count: int
    muscle_count: int
    total_mass_kg: float
    bodies: tuple[OsimBodySummaryV1, ...]


@dataclass(frozen=True, slots=True)
class OsimModelAdmissionReceiptV1:
    """Deterministic, SHA-256-sealed admission receipt for an .osim model."""

    schema_version: Literal["osim-xml-admission-receipt/v1"]
    role: ModelRole
    model_name: str
    file_sha256: str
    frame_id: Literal["z_up_rh"]
    body_count: int
    coordinate_count: int
    muscle_count: int
    total_mass_kg: float
    admitted: bool
    receipt_sha256: str


def _require_finite(val: object, name: str, *, pos: bool = False) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise OsimNumericContractError(f"{name} must not be boolean: {val!r}")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise OsimNumericContractError(f"{name} must be numeric: {type(val).__name__}")
    try:
        scalar = float(np.float64(val))
    except OverflowError as exc:
        raise OsimNumericContractError(f"{name} out of float64 range") from exc
    if not math.isfinite(scalar):
        raise OsimNumericContractError(f"{name} must be finite, got {val!r}")
    if pos and scalar <= 0.0:
        raise OsimNumericContractError(f"{name} must be > 0, got {scalar}")
    return scalar


def _parse_tokens(text: str | None, n: int, label: str) -> np.ndarray:
    parts = (text or "").strip().split()
    if len(parts) != n:
        raise OsimNumericContractError(f"{label} expected {n} tokens, got {len(parts)}")
    vals: list[float] = []
    for tok in parts:
        if tok.lower() in {"true", "false"}:
            raise OsimNumericContractError(f"{label} contains boolean token {tok!r}")
        try:
            vals.append(_require_finite(float(tok), label))
        except ValueError as exc:
            raise OsimNumericContractError(f"{label} non-numeric {tok!r}") from exc
    return np.array(vals, dtype=np.float64)


def _source_rotation(g_osim: np.ndarray) -> np.ndarray:
    """Return the rotation into z_up_rh for a y-up or an already z-up source file.

    The source frame is read from the declared gravity: (0, -g, 0) is OpenSim's
    y-up convention and is rotated by ``R_UD_FROM_OSIM``; (0, 0, -g) is already
    z-up and is kept as is. Any other gravity is refused.
    """
    if np.allclose(g_osim, _GRAVITY_Y_UP, rtol=0.0, atol=1e-4):
        return R_UD_FROM_OSIM
    if np.allclose(g_osim, _GRAVITY_Z_UP, rtol=0.0, atol=1e-4):
        return _IDENTITY
    raise OsimPhysicalInvariantError(
        f"Gravity must be (0, {-GRAVITY_M_S2}, 0) y-up or (0, 0, {-GRAVITY_M_S2}) "
        f"z-up: {g_osim}"
    )


def _rotate_inertia(
    i6: np.ndarray, mass_kg: float, body: str, rot: np.ndarray
) -> np.ndarray:
    ixx, iyy, izz, ixy, ixz, iyz = (float(x) for x in i6)
    i_osim = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
    i_ud = np.asarray(rot @ i_osim @ rot.T, dtype=np.float64)
    if np.max(np.abs(i_ud - i_ud.T)) > 1e-15:
        raise OsimPhysicalInvariantError(f"Inertia for {body!r} is not symmetric")
    if mass_kg > 0.0:
        eigs = np.linalg.eigvalsh(i_ud)
        if float(eigs[0]) <= 0.0:
            raise OsimPhysicalInvariantError(f"Body {body!r} inertia not SPD: {eigs}")
        if float(eigs[0] + eigs[1]) < float(eigs[2]) - 1e-12:
            raise OsimPhysicalInvariantError(f"Body {body!r} triangle fail: {eigs}")
    i_ud.setflags(write=False)
    return i_ud


def _set_children(model_el: ET.Element, tag: str) -> list[ET.Element]:
    set_el = model_el.find(tag)
    if set_el is None:
        return []
    objs = set_el.find("objects")
    return list(objs if objs is not None else set_el)


def _count_coordinates(model_el: ET.Element) -> int:
    """Count coordinates in a legacy CoordinateSet and in OpenSim 4.x joints."""
    legacy = sum(
        1 for e in _set_children(model_el, "CoordinateSet") if e.tag == "Coordinate"
    )
    in_joints = 0
    for joint in _set_children(model_el, "JointSet"):
        coords = joint.find("coordinates")
        if coords is not None:
            in_joints += sum(1 for e in coords if e.tag == "Coordinate")
    return legacy + in_joints


def _parse_body(el: ET.Element, rot: np.ndarray) -> OsimBodySummaryV1:
    name = el.attrib.get("name", "<unnamed>")
    mass_kg = float(_parse_tokens(el.findtext("mass"), 1, f"{name}.mass")[0])
    if mass_kg < 0.0:
        raise OsimPhysicalInvariantError(f"Body {name!r} negative mass: {mass_kg}")
    com_osim = _parse_tokens(el.findtext("mass_center"), 3, f"{name}.mass_center")
    com_ud = np.asarray(rot @ com_osim, dtype=np.float64)
    com_ud.setflags(write=False)
    i6 = _parse_tokens(el.findtext("inertia"), 6, f"{name}.inertia")
    inertia = _rotate_inertia(i6, mass_kg, name, rot)
    return OsimBodySummaryV1(name, mass_kg, com_ud, inertia)


def _receipt_digest(r: OsimModelAdmissionReceiptV1) -> str:
    d = {f.name: getattr(r, f.name) for f in fields(r) if f.name != "receipt_sha256"}
    d["total_mass_kg"] = 0.0 if d["total_mass_kg"] == 0.0 else float(d["total_mass_kg"])
    raw = json.dumps(d, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def inspect_osim_xml_model(osim_path: Path) -> OsimModelSummaryV1:
    """Parse and validate an .osim XML model into a z_up_rh OsimModelSummaryV1."""
    rel = str(osim_path)
    if not isinstance(osim_path, Path) or not osim_path.is_file():
        raise OsimXmlParseError(rel, 1, 1, "osim_path is not an existing regular file")
    raw = osim_path.read_bytes()
    if not raw.strip():
        raise OsimXmlParseError(rel, 1, 1, "Empty .osim file")
    if _DTD_RE.search(raw):
        raise OsimXmlSecurityError(f"Forbidden DTD/ENTITY declaration in {rel}")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise OsimXmlParseError(rel, 1, 1, f"Invalid UTF-8: {exc}") from exc
    try:
        root = parse_osim_xml(text)
    except DefusedXmlException as exc:
        raise OsimXmlSecurityError(f"Forbidden XML construct in {rel}: {exc}") from exc
    except OsimXmlSyntaxError as exc:
        raise OsimXmlParseError(rel, exc.line, exc.column, str(exc)) from exc
    model_el = root if root.tag == "Model" else root.find("Model")
    if model_el is None:
        raise OsimXmlParseError(rel, 1, 1, "Missing <Model> element")
    g_osim = _parse_tokens(model_el.findtext("gravity"), 3, "Model.gravity")
    rot = _source_rotation(g_osim)
    g_ud = np.asarray(rot @ g_osim, dtype=np.float64)
    if not np.allclose(g_ud, _GRAVITY_Z_UP, rtol=0.0, atol=1e-4):
        raise OsimPhysicalInvariantError(
            f"Gravity z_up_rh != {-GRAVITY_M_S2} Z: {g_ud}"
        )
    g_ud.setflags(write=False)
    bodies = tuple(
        _parse_body(e, rot)
        for e in _set_children(model_el, "BodySet")
        if e.tag == "Body"
    )
    if not bodies:
        raise OsimPhysicalInvariantError(f"No <Body> elements found in {rel}")
    total_mass = 0.0
    for b in bodies:
        total_mass += b.mass_kg
        if not math.isfinite(total_mass):
            raise OsimPhysicalInvariantError(f"Total mass overflows float64 in {rel}")
    if total_mass <= 0.0:
        raise OsimPhysicalInvariantError(f"Total mass must be > 0: {total_mass}")
    coords = _count_coordinates(model_el)
    muscles = sum(
        1
        for e in _set_children(model_el, "ForceSet")
        if e.tag == "Muscle" or e.tag.endswith("Muscle")
    )
    sha = hashlib.sha256(raw).hexdigest()
    name = model_el.attrib.get("name", "")
    ver = root.attrib.get("Version", "")
    return OsimModelSummaryV1(
        name,
        ver,
        sha,
        "z_up_rh",
        g_ud,
        len(bodies),
        coords,
        muscles,
        total_mass,
        bodies,
    )


def _is_quarantined(osim_path: Path, repo_root: Path | None) -> bool:
    if repo_root is not None:
        try:
            rel = osim_path.resolve().relative_to(repo_root.resolve()).as_posix()
            if rel in QUARANTINED_BROKEN_OSIM_RELPATHS:
                return True
        except ValueError:
            pass
    p = osim_path.as_posix()
    return any(p == q or p.endswith(f"/{q}") for q in QUARANTINED_BROKEN_OSIM_RELPATHS)


def admit_osim_model_for_role(
    osim_path: Path,
    *,
    role: ModelRole,
    expected_total_mass_kg: float | None = None,
    mass_atol_kg: float = 1.0e-6,
    repo_root: Path | None = None,
) -> OsimModelAdmissionReceiptV1:
    """Gate an .osim file for Track A/B execution and return a sealed receipt."""
    if not isinstance(role, str) or role not in _ROLES:
        raise OsimRoleAdmissionError(f"Unsupported OpenSim model role: {role!r}")
    if not isinstance(osim_path, Path):
        raise OsimXmlParseError(
            str(osim_path), 1, 1, "osim_path must be a pathlib.Path"
        )
    if repo_root is not None and not isinstance(repo_root, Path):
        raise OsimParityGateError(
            f"repo_root must be a pathlib.Path or None: {type(repo_root).__name__}"
        )
    atol = _require_finite(mass_atol_kg, "mass_atol_kg", pos=True)
    exp = (
        _require_finite(expected_total_mass_kg, "expected_total_mass_kg", pos=True)
        if expected_total_mass_kg is not None
        else None
    )
    if _is_quarantined(osim_path, repo_root):
        raise OsimQuarantinedAssetError(f"Quarantined .osim asset blocked: {osim_path}")
    s = inspect_osim_xml_model(osim_path)
    if role == "track_a_canonical_v2" and s.muscle_count != 0:
        raise OsimRoleAdmissionError(f"Track A requires 0 muscles: {s.muscle_count}")
    if role == "track_b_rajagopal_80m" and s.muscle_count != 80:
        raise OsimRoleAdmissionError(f"Track B requires 80 muscles: {s.muscle_count}")
    if exp is not None and abs(s.total_mass_kg - exp) > atol:
        raise OsimRoleAdmissionError(f"Mass {s.total_mass_kg} != {exp} +/- {atol}")
    tmp = OsimModelAdmissionReceiptV1(
        "osim-xml-admission-receipt/v1",
        role,
        s.model_name,
        s.file_sha256,
        "z_up_rh",
        s.body_count,
        s.coordinate_count,
        s.muscle_count,
        s.total_mass_kg,
        True,
        "",
    )
    return replace(tmp, receipt_sha256=_receipt_digest(tmp))


def verify_scaled_distinct_from_unscaled(
    unscaled: OsimModelSummaryV1,
    scaled: OsimModelSummaryV1,
    *,
    min_mass_delta_kg: float = 1.0e-3,
) -> bool:
    """Reject alleged scaled models that are mass/topology clones of unscaled baseline."""
    min_d = _require_finite(min_mass_delta_kg, "min_mass_delta_kg", pos=True)
    u_sig = (unscaled.body_count, unscaled.coordinate_count, unscaled.muscle_count)
    s_sig = (scaled.body_count, scaled.coordinate_count, scaled.muscle_count)
    if u_sig == s_sig:
        tot_d = abs(scaled.total_mass_kg - unscaled.total_mass_kg)
        pairs = zip(unscaled.bodies, scaled.bodies, strict=True)
        body_d = max((abs(a.mass_kg - b.mass_kg) for a, b in pairs), default=0.0)
        if tot_d < min_d and body_d < min_d:
            raise UnscaledModelCloneError(
                f"Unscaled clone: tot_d={tot_d:.6g}, body_d={body_d:.6g}"
            )
    return True


def verify_admission_receipt_sha256(receipt: OsimModelAdmissionReceiptV1) -> bool:
    """Verify deterministic RFC-8259 SHA-256 seal on OsimModelAdmissionReceiptV1.

    Fails closed: returns ``False`` for a non-receipt, a seal that is not 64
    lowercase hex characters or a field that cannot be serialised, instead of
    raising a builtin exception.
    """
    if not isinstance(receipt, OsimModelAdmissionReceiptV1):
        return False
    seal = receipt.receipt_sha256
    if not isinstance(seal, str) or _SHA256_HEX_RE.fullmatch(seal) is None:
        return False
    try:
        digest = _receipt_digest(receipt)
    except (TypeError, ValueError, OverflowError):
        return False
    return hmac.compare_digest(digest, seal)
