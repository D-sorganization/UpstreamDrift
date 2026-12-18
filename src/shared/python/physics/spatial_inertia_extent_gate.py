"""Spatial inertia realizability, URDF-to-MJCF extent parity, and SE(3) gate."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import posixpath
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from src.shared.python.contracts import ContractViolationError

EMPTY_SHA256: str = hashlib.sha256(b"").hexdigest()
FRAME_ID: str = "z_up_rh"
UNITS: str = "SI"
TOL: float = 1.0e-12
_HELD: tuple[str, ...] = ("driver-head-460cc.xml", "driver-head-460cc.stl")


class SpatialGateContractError(ContractViolationError):
    """Raised when a spatial-inertia or extent gate contract is violated."""

    def __init__(self, message: str, value: Any = None) -> None:
        super().__init__("spatial-gate", message, value)


class InertiaTriangleInequalityError(SpatialGateContractError):
    """Raised when inertia violates the 3D principal-moment triangle law."""


class ExtentConversionParityError(SpatialGateContractError):
    """Raised when URDF full-extent to MJCF half-extent conversion drifts."""


class HeldAssetBoundaryError(SpatialGateContractError):
    """Raised when a #16387 held asset is accessed with allow_held_skip=False."""


class RightHandedFrameError(SpatialGateContractError):
    """Raised when a rotation matrix is non-orthogonal or det != +1."""


class QuaternionManifoldError(SpatialGateContractError):
    """Raised when a quaternion leaves the unit S^3 manifold."""


def _req(
    cond: bool,
    msg: str,
    exc: type[SpatialGateContractError] = SpatialGateContractError,
    val: Any = None,
) -> None:
    if not cond:
        raise exc(msg, val)


def _nz(v: float) -> float:
    return 0.0 if v == 0.0 else float(v)


def _real_float(name: str, val: object) -> float:
    _req(not isinstance(val, (bool, np.bool_)), f"{name} must not be bool")
    _req(
        isinstance(val, (int, float, np.integer, np.floating)),
        f"{name} must be a real scalar",
    )
    try:
        num = float(val)  # type: ignore[arg-type]
    except OverflowError as exc:
        raise SpatialGateContractError(f"{name} overflows float64", val) from exc
    _req(math.isfinite(num), f"{name} must be finite", val=num)
    return num


def _real_array(name: str, val: object, shape: tuple[int, ...]) -> NDArray[np.float64]:
    _req(not isinstance(val, (bool, np.bool_)), f"{name} must not be bool")
    try:
        raw = np.asarray(val)
    except (TypeError, ValueError) as exc:
        raise SpatialGateContractError(
            f"{name} must be a rectangular real array", val
        ) from exc
    _req(raw.dtype not in (np.bool_, object), f"{name} bad dtype {raw.dtype}")
    is_real = np.issubdtype(raw.dtype, np.number) and not np.issubdtype(
        raw.dtype, np.complexfloating
    )
    _req(is_real, f"{name} must have real numeric dtype")
    _req(raw.size > 0 and raw.shape == shape, f"{name} must have shape {shape}")
    out = np.asarray(raw, dtype=np.float64)
    _req(bool(np.all(np.isfinite(out))), f"{name} must be finite")
    return out


def _is_held_16387(asset_relpath: str) -> bool:
    norm = posixpath.normpath(asset_relpath.replace("\\", "/")).lower()
    parts = set(norm.split("/"))
    return "driver-head-460cc" in parts or any(norm.endswith(t) for t in _HELD)


@dataclass(frozen=True, slots=True)
class SpatialInertiaAudit:
    """Result of validating a rigid-body 3D spatial inertia tensor."""

    link_name: str
    mass_kg: float
    principal_moments_kgm2: tuple[float, float, float]
    triangle_margin_kgm2: float
    passed: bool


@dataclass(frozen=True, slots=True)
class ExtentParityAudit:
    """Result of verifying URDF full-extent to MJCF half-extent parity."""

    asset_relpath: str
    geom_kind: str
    status: Literal["VERIFIED", "SKIPPED_STANDING_HOLD"]
    max_abs_err_m: float


@dataclass(frozen=True, slots=True)
class FloatingBasePoseAudit:
    """Result of validating an SE(3) floating-base pose in z_up_rh / SI."""

    position_m: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float]
    quat_norm: float
    frame_id: str
    units: str


@dataclass(frozen=True, slots=True)
class SpatialRigorReceiptV1:
    """Tamper-evident canonical JSON receipt for spatial rigor audits."""

    schema_version: str
    coordinate_frame: str
    units: str
    inertia_audits: tuple[SpatialInertiaAudit, ...]
    extent_audits: tuple[ExtentParityAudit, ...]
    rotational_ke_samples_j: tuple[float, ...]
    active_holds: tuple[str, ...]
    epic_ready_to_close: bool
    receipt_sha256: str

    def canonical_payload(self) -> dict[str, Any]:
        """Return the canonical dictionary excluding the digest field."""
        d = asdict(self)
        d.pop("receipt_sha256", None)
        d["rotational_ke_samples_j"] = [_nz(v) for v in self.rotational_ke_samples_j]
        return d

    def to_canonical_json(self) -> str:
        """Serialize the canonical payload as RFC-8259 sorted JSON."""
        return json.dumps(self.canonical_payload(), sort_keys=True, allow_nan=False)


def validate_spatial_inertia(
    link_name: str, mass_kg: float, inertia_body_kgm2: object
) -> SpatialInertiaAudit:
    """Validate positive mass, symmetry, SPD, and 3D triangle inequality."""
    _req(isinstance(link_name, str) and bool(link_name.strip()), "bad link_name")
    mass = _real_float("mass_kg", mass_kg)
    _req(mass > 0.0, f"mass_kg must be positive for {link_name}", val=mass)
    inertia = _real_array("inertia_body_kgm2", inertia_body_kgm2, (3, 3))
    asym = float(np.max(np.abs(inertia - inertia.T)))
    _req(asym <= TOL, f"inertia for {link_name} is asymmetric ({asym})", val=asym)
    eig = np.linalg.eigvalsh(0.5 * (inertia + inertia.T))
    l1, l2, l3 = float(eig[0]), float(eig[1]), float(eig[2])
    _req(l1 > 0.0, f"{link_name} not SPD ({l1})", InertiaTriangleInequalityError)
    margin = float(l1 + l2 - l3)
    msg = f"3D inertia triangle inequality violated for {link_name}: {margin}"
    # Rigid-body triangle law is I1 + I2 >= I3; equality is a realizable planar
    # (thin-rod / lamina) boundary, so admit it within a magnitude-scaled bound.
    _req(margin >= -TOL * max(1.0, l3), msg, InertiaTriangleInequalityError, margin)
    return SpatialInertiaAudit(link_name, mass, (l1, l2, l3), margin, True)


def verify_urdf_mjcf_extent_parity(
    geom_kind: str,
    urdf_extents_m: object,
    mjcf_size_m: object,
    *,
    asset_relpath: str,
    allow_held_skip: bool = True,
) -> ExtentParityAudit:
    """Verify URDF full-extent to MJCF half-extent parity and #16387 boundary."""
    _req(isinstance(asset_relpath, str) and bool(asset_relpath.strip()), "bad path")
    if _is_held_16387(asset_relpath):
        msg = f"Standing-hold #16387 asset refused: {asset_relpath}"
        _req(allow_held_skip, msg, HeldAssetBoundaryError)
        return ExtentParityAudit(asset_relpath, geom_kind, "SKIPPED_STANDING_HOLD", 0.0)
    _req(geom_kind in ("box", "cylinder", "capsule"), f"bad kind: {geom_kind!r}")
    shape = (3,) if geom_kind == "box" else (2,)
    urdf = _real_array("urdf_extents_m", urdf_extents_m, shape)
    mjcf = _real_array("mjcf_size_m", mjcf_size_m, shape)
    _req(bool(np.all(urdf > 0.0)) and bool(np.all(mjcf > 0.0)), "extents <= 0")
    exp = (
        0.5 * urdf
        if geom_kind == "box"
        else np.array([urdf[0], 0.5 * urdf[1]], dtype=np.float64)
    )
    err = float(np.max(np.abs(mjcf - exp)))
    msg = f"URDF-to-MJCF half-extent parity failed for {geom_kind}: err={err}"
    _req(err <= TOL, msg, ExtentConversionParityError, err)
    return ExtentParityAudit(asset_relpath, geom_kind, "VERIFIED", err)


def compute_rotated_rotational_ke_j(
    rotation_wb: object, inertia_body_kgm2: object, omega_world_rad_s: object
) -> float:
    """Compute 0.5 * omega_W^T (R I_B R^T) omega_W on right-handed SO(3)."""
    rot = _real_array("rotation_wb", rotation_wb, (3, 3))
    inertia_b = _real_array("inertia_body_kgm2", inertia_body_kgm2, (3, 3))
    omega_w = _real_array("omega_world_rad_s", omega_world_rad_s, (3,))
    ortho_err = float(np.max(np.abs(rot.T @ rot - np.eye(3, dtype=np.float64))))
    _req(ortho_err <= TOL, f"not orthogonal ({ortho_err})", RightHandedFrameError)
    det_r = float(np.linalg.det(rot))
    msg = f"rotation_wb must be right-handed SO(3) (det={det_r})"
    _req(abs(det_r - 1.0) <= TOL, msg, RightHandedFrameError, det_r)
    _req(float(np.max(np.abs(inertia_b - inertia_b.T))) <= TOL, "asymmetric inertia")
    ke_w = 0.5 * float(omega_w.T @ (rot @ inertia_b @ rot.T) @ omega_w)
    omega_b = rot.T @ omega_w
    ke_b = 0.5 * float(omega_b.T @ inertia_b @ omega_b)
    # Both forms are mathematically identical; bound roundoff relative to the
    # magnitude scale |omega|^2 * ||I|| rather than with an absolute epsilon.
    scale = float(omega_w @ omega_w) * float(np.linalg.norm(inertia_b))
    inv_tol = TOL * max(1.0, scale)
    _req(abs(ke_w - ke_b) <= inv_tol and ke_w >= -inv_tol, "Frame-invariance failed")
    ke_w = max(ke_w, 0.0)
    return ke_w


def validate_floating_base_pose(
    position_m: object,
    quat_wxyz: object,
    *,
    frame_id: str = FRAME_ID,
    units: str = UNITS,
) -> FloatingBasePoseAudit:
    """Validate SE(3) floating-base position and scalar-first unit quaternion."""
    _req(frame_id == FRAME_ID, f"frame_id must be {FRAME_ID!r}, got {frame_id!r}")
    _req(units == UNITS, f"units must be {UNITS!r}, got {units!r}")
    pos = _real_array("position_m", position_m, (3,))
    quat = _real_array("quat_wxyz", quat_wxyz, (4,))
    qnorm = float(np.linalg.norm(quat))
    msg = f"quat_wxyz must be a unit quaternion on S^3 (norm={qnorm})"
    _req(abs(qnorm - 1.0) <= TOL, msg, QuaternionManifoldError, qnorm)
    p = (float(pos[0]), float(pos[1]), float(pos[2]))
    q = (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
    return FloatingBasePoseAudit(p, q, qnorm, frame_id, units)


def _check_inertia_audit(audit: object) -> None:
    """Re-validate an audit's magnitudes so forged records fail closed."""
    _req(
        isinstance(audit, SpatialInertiaAudit),
        "inertia_audits entries must be SpatialInertiaAudit",
    )
    a = cast(SpatialInertiaAudit, audit)
    mass = _real_float("mass_kg", a.mass_kg)
    _req(mass > 0.0, f"audit mass must be positive for {a.link_name!r}", val=mass)
    moments = a.principal_moments_kgm2
    _req(
        isinstance(moments, tuple) and len(moments) == 3,
        "principal_moments_kgm2 must be a 3-tuple",
    )
    m1, m2, m3 = (_real_float("principal_moment_kgm2", m) for m in moments)
    _req(
        m1 > 0.0 and m2 > 0.0 and m3 > 0.0 and m1 <= m2 <= m3,
        "principal moments must be positive and ascending",
    )
    margin = _real_float("triangle_margin_kgm2", a.triangle_margin_kgm2)
    boundary = TOL * max(1.0, m3)
    _req(
        abs(margin - (m1 + m2 - m3)) <= boundary,
        f"triangle margin {margin} inconsistent with moments for {a.link_name!r}",
        val=margin,
    )
    msg = f"3D inertia triangle inequality violated for {a.link_name!r}: {margin}"
    _req(margin >= -boundary, msg, InertiaTriangleInequalityError, margin)


def _check_extent_audit(audit: object) -> None:
    """Re-validate an extent audit's status and error so forged records fail closed."""
    _req(
        isinstance(audit, ExtentParityAudit),
        "extent_audits entries must be ExtentParityAudit",
    )
    a = cast(ExtentParityAudit, audit)
    _req(
        isinstance(a.asset_relpath, str) and bool(a.asset_relpath.strip()),
        "bad audit asset_relpath",
    )
    _req(
        a.status in ("VERIFIED", "SKIPPED_STANDING_HOLD"),
        f"bad audit status: {a.status!r}",
    )
    err = _real_float("max_abs_err_m", a.max_abs_err_m)
    _req(err >= 0.0, "max_abs_err_m must be non-negative", val=err)
    if a.status == "VERIFIED":
        _req(
            a.geom_kind in ("box", "cylinder", "capsule"),
            f"bad audit kind: {a.geom_kind!r}",
        )
        _req(
            not _is_held_16387(a.asset_relpath),
            f"held #16387 asset cannot be VERIFIED: {a.asset_relpath}",
            HeldAssetBoundaryError,
        )
        _req(
            err <= TOL,
            f"VERIFIED audit error {err} exceeds half-extent parity tolerance",
            ExtentConversionParityError,
            err,
        )
        return
    _req(
        _is_held_16387(a.asset_relpath),
        "SKIPPED_STANDING_HOLD applies only to held #16387 assets",
        HeldAssetBoundaryError,
    )
    _req(err == 0.0, "skipped audit must carry zero error", val=err)


def build_spatial_rigor_receipt(
    *,
    inertia_audits: tuple[SpatialInertiaAudit, ...],
    extent_audits: tuple[ExtentParityAudit, ...],
    rotational_ke_samples_j: tuple[float, ...],
    active_holds: tuple[str, ...] = (),
) -> SpatialRigorReceiptV1:
    """Build a deterministic, hold-aware SHA-256 receipt for spatial audits."""
    _req(isinstance(inertia_audits, tuple), "inertia_audits must be a tuple of audits")
    _req(isinstance(extent_audits, tuple), "extent_audits must be a tuple of audits")
    _req(
        isinstance(rotational_ke_samples_j, tuple),
        "rotational_ke_samples_j must be a tuple of floats",
    )
    _req(isinstance(active_holds, tuple), "active_holds must be a tuple of strings")
    for audit in inertia_audits:
        _check_inertia_audit(audit)
    for extent_audit in extent_audits:
        _check_extent_audit(extent_audit)
    ke = tuple(_nz(_real_float("ke", k)) for k in rotational_ke_samples_j)
    for sample in ke:
        _req(sample >= 0.0, f"rotational KE sample must be non-negative: {sample}")
    holds = tuple(str(h) for h in active_holds)
    ready = (
        len(holds) == 0
        and len(inertia_audits) > 0
        and len(extent_audits) > 0
        and all(a.passed for a in inertia_audits)
        and all(a.status == "VERIFIED" for a in extent_audits)
    )
    i_audits, e_audits = tuple(inertia_audits), tuple(extent_audits)
    draft = SpatialRigorReceiptV1(
        "spatial_rigor_receipt_v1",
        FRAME_ID,
        UNITS,
        i_audits,
        e_audits,
        ke,
        holds,
        ready,
        "",
    )
    digest = hashlib.sha256(draft.to_canonical_json().encode("utf-8")).hexdigest()
    _req(digest != EMPTY_SHA256 and len(digest) == 64, "Invalid SHA-256 digest")
    return replace(draft, receipt_sha256=digest)


def verify_spatial_receipt_digest(receipt: SpatialRigorReceiptV1) -> bool:
    """Verify receipt SHA-256 integrity using constant-time comparison."""
    if not isinstance(receipt, SpatialRigorReceiptV1):
        return False
    try:
        expected = hashlib.sha256(
            receipt.to_canonical_json().encode("utf-8")
        ).hexdigest()
    except (TypeError, ValueError):
        return False
    return hmac.compare_digest(expected, receipt.receipt_sha256)
