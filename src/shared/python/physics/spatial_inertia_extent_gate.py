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
_MAX_CONTAINER_DEPTH: int = 64
# No real rig link approaches 1e12 kg*m^2; larger moments only arise from
# non-finite or overflowed arithmetic and are refused rather than propagated.
_SI_INERTIA_CEILING_KGM2: float = 1.0e12
_SMALLEST_NORMAL_M: float = float(np.finfo(np.float64).tiny)
_HELD: tuple[str, ...] = (
    "driver-head-460cc.xml",
    "driver-head-460cc.stl",
    "driver-head-460cc.obj",
)
_HELD_STEM: str = "driver-head-460cc"
_VALID_GEOM_KINDS: tuple[str, ...] = ("box", "cylinder", "capsule")
_VALID_EXTENT_STATUSES: tuple[str, ...] = ("VERIFIED", "SKIPPED_STANDING_HOLD")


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


def _frobenius_norm(arr: NDArray[np.float64]) -> float:
    """Return the Euclidean/Frobenius norm without squaring overflow/underflow."""
    if arr.size == 0:
        return 0.0
    peak = float(np.max(np.abs(arr)))
    if peak == 0.0:
        return 0.0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        return peak * float(np.linalg.norm(arr / peak))


def _scaled_asymmetry(mat: NDArray[np.float64]) -> tuple[float, float]:
    """Return (asymmetry, bound) with the bound scaled by ``||mat||_F``.

    A bare absolute bound false-rejects roundoff-level asymmetry of large
    inertias and false-admits magnitude-relative asymmetry of tiny ones.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        asym = float(np.max(np.abs(mat - mat.T))) if mat.size else 0.0
    return asym, TOL * _frobenius_norm(mat)


def _real_float(name: str, val: object) -> float:
    _req(not isinstance(val, (bool, np.bool_)), f"{name} must not be bool")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise SpatialGateContractError(f"{name} must be a real scalar", val)
    try:
        num = float(val)
    except OverflowError as exc:
        raise SpatialGateContractError(f"{name} overflows float64", val) from exc
    _req(math.isfinite(num), f"{name} must be finite", val=num)
    return num


def _contains_bool_element(
    val: object,
    _active: set[int] | None = None,
    _depth: int = 0,
) -> bool:
    """Return True if val or any nested sequence element is a bool.

    ``np.asarray`` silently promotes ``True`` to ``1.0`` inside a numeric
    sequence, so bools must be refused by walking the raw input *before*
    any array coercion runs. numpy coerces any integer-indexable object, not
    only lists and tuples, so the walk follows the same surface; self
    references and over-deep nesting fail closed instead of raising
    ``RecursionError``.
    """
    if isinstance(val, (bool, np.bool_)):
        return True
    _req(
        _depth <= _MAX_CONTAINER_DEPTH,
        "input nests deeper than the contract allows",
        val=val,
    )
    if isinstance(val, np.ndarray):
        if val.dtype == np.bool_:
            return True
        if val.dtype != object:
            return False
        children: Any = val.flat
    elif isinstance(val, (list, tuple, set, frozenset)):
        children = val
    elif (
        hasattr(val, "__len__")
        and hasattr(val, "__getitem__")
        and not isinstance(val, (str, bytes, bytearray, dict))
    ):
        try:
            children = [val[i] for i in range(len(val))]  # type: ignore[index]
        except (TypeError, KeyError, IndexError):
            return False
    else:
        return False
    active = set() if _active is None else _active
    key = id(val)
    _req(key not in active, "input contains a cyclic container", val=val)
    active.add(key)
    try:
        return any(
            _contains_bool_element(item, active, _depth + 1) for item in children
        )
    finally:
        active.discard(key)


def _real_array(name: str, val: object, shape: tuple[int, ...]) -> NDArray[np.float64]:
    _req(not isinstance(val, (bool, np.bool_)), f"{name} must not be bool")
    _req(
        not _contains_bool_element(val),
        f"{name} must not contain bool elements",
        val=val,
    )
    try:
        raw = np.asarray(val)
    except (TypeError, ValueError) as exc:
        # Ragged input raises before any dtype/shape guard can run, so it must be
        # re-raised as the contract error instead of leaking a bare ValueError.
        raise SpatialGateContractError(
            f"{name} is not a homogeneous array", val
        ) from exc
    _req(raw.dtype not in (np.bool_, object), f"{name} bad dtype {raw.dtype}")
    is_real = np.issubdtype(raw.dtype, np.number) and not np.issubdtype(
        raw.dtype, np.complexfloating
    )
    _req(is_real, f"{name} must have real numeric dtype")
    _req(raw.size > 0 and raw.shape == shape, f"{name} must have shape {shape}")
    if np.issubdtype(raw.dtype, np.integer):
        # Integers beyond +/-2**53 have no exact float64 counterpart, so the
        # coercion below would silently round the caller's input instead of
        # refusing it.
        limit = 2**53
        for label, extreme in (("max", int(raw.max())), ("min", int(raw.min()))):
            _req(
                -limit <= extreme <= limit,
                f"{name} integer {label} {extreme} is not exactly "
                "representable in float64",
                val=extreme,
            )
    elif np.issubdtype(raw.dtype, np.floating):
        _req(
            raw.dtype.itemsize in (4, 8),
            f"{name} dtype {raw.dtype} cannot round-trip through float64",
            val=str(raw.dtype),
        )
    out = np.asarray(raw, dtype=np.float64)
    _req(bool(np.all(np.isfinite(out))), f"{name} must be finite")
    return out


def _validate_asset_relpath(asset_relpath: object, prefix: str = "") -> str:
    """Validate that asset_relpath is a clean, printable, trimmed string."""
    if not isinstance(asset_relpath, str):
        raise SpatialGateContractError(f"{prefix}bad path")
    _req(bool(asset_relpath.strip()), f"{prefix}bad path")
    _req(
        asset_relpath == asset_relpath.strip(),
        f"{prefix}asset_relpath must not have leading or trailing whitespace",
        val=asset_relpath,
    )
    _req(
        asset_relpath.isprintable(),
        f"{prefix}asset_relpath must not contain control characters",
        val=asset_relpath,
    )
    return asset_relpath


def _validate_repo_relative_asset_path(asset_relpath: str) -> None:
    """Refuse paths whose Windows resolution escapes the repository.

    Parent segments, absolute POSIX paths, drive letters, UNC shares, 8.3
    short-name aliases, NTFS alternate data streams (``file:stream``) and
    trailing-dot/space component spellings all let a caller name an asset
    that is not the file the receipt records, so they are contract
    violations rather than holds.
    """
    raw = asset_relpath.strip().replace("\\", "/")
    _req(not raw.startswith("/"), "asset_relpath must be repo-relative", val=raw)
    drive = len(raw) >= 2 and raw[0].isascii() and raw[0].isalpha() and raw[1] == ":"
    _req(not drive, "asset_relpath must not carry a drive letter", val=raw)
    parts = raw.split("/")
    _req(
        ".." not in parts,
        "asset_relpath must not contain parent segments",
        val=raw,
    )
    for part in parts:
        _req(
            ":" not in part,
            "asset_relpath must not use an NTFS alternate data stream",
            val=raw,
        )
        if part not in (".", ".."):
            _req(
                part == part.rstrip(". "),
                "asset_relpath must not end a component with a dot or space",
                val=raw,
            )
        stem = part.partition(".")[0]
        if "~" in stem and stem.rpartition("~")[2].isdigit():
            raise SpatialGateContractError(
                "asset_relpath must not use a Windows 8.3 short-name alias",
                part,
            )


def _windows_component(component: str) -> str:
    """Return the name Windows opens for one path component.

    Win32 drops everything from the first ``:`` (an NTFS alternate data stream
    such as ``::$DATA``) and then strips trailing dots and spaces, so
    ``driver-head-460cc.xml.`` and ``driver-head-460cc.xml::$DATA`` both open
    ``driver-head-460cc.xml``.
    """
    return component.partition(":")[0].rstrip(". ")


def _is_held_16387(asset_relpath: str) -> bool:
    """Return True if asset_relpath refers to the #16387 held driver-head-460cc asset.

    Normalizes separators, case, ``..`` segments, and underscore variants, then
    reduces every component to the name Windows would open (no ``:stream``
    suffix, no trailing dots or spaces). The asset is held whenever any
    component's stem (the text before its first dot) is ``driver-head-460cc``,
    which covers ``.xml``, ``.stl``, ``.obj``, ``.urdf`` and ``.mjcf.xml``.
    Refuses whitespace edges and control characters via
    ``_validate_asset_relpath``.
    """
    clean = _validate_asset_relpath(asset_relpath)
    raw = clean.strip().replace("\\", "/").lower().replace("_", "-")
    if len(raw) >= 2 and raw[0].isascii() and raw[0].isalpha() and raw[1] == ":":
        raw = raw[2:]
    norm = posixpath.normpath(raw)
    # Check the raw segments as well: a trailing ``..`` collapses the held file
    # out of the normalized path, yet opening the path still reads that file.
    parts = [_windows_component(part) for part in (*raw.split("/"), *norm.split("/"))]
    if any(part.partition(".")[0] == _HELD_STEM for part in parts):
        return True
    return any("/".join(norm.split("/")).endswith(t) for t in _HELD)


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
        d["inertia_audits"] = [
            {
                **ia,
                "mass_kg": _nz(ia["mass_kg"]),
                "principal_moments_kgm2": [
                    _nz(m) for m in ia["principal_moments_kgm2"]
                ],
                "triangle_margin_kgm2": _nz(ia["triangle_margin_kgm2"]),
            }
            for ia in d["inertia_audits"]
        ]
        d["extent_audits"] = [
            {**ea, "max_abs_err_m": _nz(ea["max_abs_err_m"])}
            for ea in d["extent_audits"]
        ]
        d["rotational_ke_samples_j"] = [_nz(v) for v in self.rotational_ke_samples_j]
        return d

    def to_canonical_json(self) -> str:
        """Serialize the canonical payload as RFC-8259 sorted JSON."""
        return json.dumps(self.canonical_payload(), sort_keys=True, allow_nan=False)


def _realizable_principal_moments(
    inertia: NDArray[np.float64], label: str
) -> tuple[float, float, float]:
    """Return ascending principal moments of a physically realizable inertia.

    A rigid body requires a positive-definite tensor (``lambda_1 > 0``) and the
    3D principal-moment triangle law ``lambda_1 + lambda_2 >= lambda_3``. Both
    are preconditions of any rotational-energy query, so every caller that uses
    an inertia tensor for physics checks them here. Symmetrization halves each
    product before summing so finite entries cannot overflow to ``inf``, and
    the triangle margin is evaluated as ``l1 - (l3 - l2)`` so the law stays
    meaningful for a near-lamina tensor.
    """
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            eig = np.linalg.eigvalsh(0.5 * inertia + 0.5 * inertia.T)
    except np.linalg.LinAlgError as exc:
        raise SpatialGateContractError(
            f"{label} eigenvalues are not computable", label
        ) from exc
    l1, l2, l3 = float(eig[0]), float(eig[1]), float(eig[2])
    _req(
        math.isfinite(l1) and math.isfinite(l2) and math.isfinite(l3),
        f"{label} principal moments must be finite",
        val=(l1, l2, l3),
    )
    _req(
        l3 <= _SI_INERTIA_CEILING_KGM2,
        f"{label} principal moment {l3} exceeds the SI ceiling "
        f"{_SI_INERTIA_CEILING_KGM2}",
        val=l3,
    )
    _req(l1 > 0.0, f"{label} not SPD ({l1})", val=l1)
    margin = float(l1 - (l3 - l2))
    _req(
        math.isfinite(margin),
        f"{label} triangle margin must be finite",
        val=margin,
    )
    msg = f"3D inertia triangle inequality violated for {label}: {margin}"
    # Rigid-body triangle law is I1 + I2 >= I3; equality is a realizable planar
    # (thin-rod / lamina) boundary, so admit it within a purely relative bound.
    _req(margin >= -TOL * l3, msg, InertiaTriangleInequalityError, margin)
    return l1, l2, l3


def validate_spatial_inertia(
    link_name: str,
    mass_kg: float,
    inertia_body_kgm2: object,
    *,
    com_offset_m: object = None,
    inertia_frame: Literal["com", "link_origin"] = "com",
) -> SpatialInertiaAudit:
    """Validate positive mass, symmetry, SPD, and 3D triangle inequality.

    Precondition: asymmetry is checked against ``TOL * ||I||_F`` and the
    triangle margin bound scales purely as ``TOL * I3``. A tensor measured at
    the link origin (``inertia_frame="link_origin"``) must name its CoM offset
    ``com_offset_m``; the Huygens-Steiner shift
    ``I_CoM = I_O - m (||c||^2 I - c c^T)`` is then required to be realizable,
    which is exactly the Schur-complement condition for the 6x6 spatial
    inertia to be positive definite.
    """
    _req(isinstance(link_name, str) and bool(link_name.strip()), "bad link_name")
    _req(
        isinstance(inertia_frame, str) and inertia_frame in ("com", "link_origin"),
        f"bad inertia_frame {inertia_frame!r}",
    )
    mass = _real_float("mass_kg", mass_kg)
    _req(mass > 0.0, f"mass_kg must be positive for {link_name}", val=mass)
    inertia = _real_array("inertia_body_kgm2", inertia_body_kgm2, (3, 3))
    if inertia_frame == "link_origin":
        _req(
            com_offset_m is not None,
            "com_offset_m is required when inertia_frame='link_origin'",
        )
        offset = _real_array("com_offset_m", com_offset_m, (3,))
        with np.errstate(over="ignore", invalid="ignore"):
            shift = mass * (
                float(offset @ offset) * np.eye(3, dtype=np.float64)
                - np.outer(offset, offset)
            )
            inertia = inertia - shift
        _req(
            bool(np.all(np.isfinite(inertia))),
            f"origin-referenced inertia for {link_name} overflows the CoM shift",
            val=link_name,
        )
    else:
        _req(
            com_offset_m is None,
            "com_offset_m is only valid when inertia_frame='link_origin'",
        )
    asym, asym_tol = _scaled_asymmetry(inertia)
    _req(
        asym <= asym_tol,
        f"inertia for {link_name} is asymmetric ({asym})",
        val=asym,
    )
    l1, l2, l3 = _realizable_principal_moments(inertia, link_name)
    margin = _nz(l1 - (l3 - l2))
    return SpatialInertiaAudit(
        link_name, _nz(mass), (_nz(l1), _nz(l2), _nz(l3)), margin, True
    )


def verify_urdf_mjcf_extent_parity(
    geom_kind: str,
    urdf_extents_m: object,
    mjcf_size_m: object,
    *,
    asset_relpath: str,
    allow_held_skip: bool = True,
) -> ExtentParityAudit:
    """Verify URDF full-extent to MJCF half-extent parity and #16387 boundary.

    Precondition: both extent arrays are validated (real, finite, positive,
    correctly shaped) on every code path, including the held-asset early
    return; half-extent parity error is checked against both relative ``TOL``
    per component and absolute ``TOL = 1e-12`` m (matching the
    ``ExtentParityAudit`` receipt contract).
    """
    _validate_asset_relpath(asset_relpath)
    _req(
        isinstance(geom_kind, str) and geom_kind in _VALID_GEOM_KINDS,
        f"bad kind: {geom_kind!r}",
    )
    _req(isinstance(allow_held_skip, bool), "allow_held_skip must be bool")
    held = _is_held_16387(asset_relpath)
    # Holds win over hygiene so a held asset spelled through a drive letter or
    # an alias still raises HeldAssetBoundaryError instead of a generic refusal.
    if not held:
        _validate_repo_relative_asset_path(asset_relpath)
    shape = (3,) if geom_kind == "box" else (2,)
    urdf = _real_array("urdf_extents_m", urdf_extents_m, shape)
    mjcf = _real_array("mjcf_size_m", mjcf_size_m, shape)
    _req(bool(np.all(urdf > 0.0)) and bool(np.all(mjcf > 0.0)), "extents <= 0")
    if held:
        msg = f"Standing-hold #16387 asset refused: {asset_relpath}"
        _req(allow_held_skip, msg, HeldAssetBoundaryError)
        return ExtentParityAudit(asset_relpath, geom_kind, "SKIPPED_STANDING_HOLD", 0.0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        exp = (
            0.5 * urdf
            if geom_kind == "box"
            else np.array([urdf[0], 0.5 * urdf[1]], dtype=np.float64)
        )
        _req(
            bool(np.all(urdf >= _SMALLEST_NORMAL_M)) and bool(np.all(exp > 0.0)),
            "extents must be at least the smallest normal float64 extent",
        )
        abs_diff = np.abs(mjcf - exp)
        err = float(np.max(abs_diff))
        rel_err = float(np.max(abs_diff / exp))
    msg = (
        f"URDF-to-MJCF half-extent parity failed for {geom_kind}: "
        f"err={err}, rel_err={rel_err}"
    )
    _req(err <= TOL and rel_err <= TOL, msg, ExtentConversionParityError, err)
    return ExtentParityAudit(asset_relpath, geom_kind, "VERIFIED", err)


def compute_rotated_rotational_ke_j(
    rotation_wb: object, inertia_body_kgm2: object, omega_world_rad_s: object
) -> float:
    """Compute 0.5 * omega_W^T (R I_B R^T) omega_W on right-handed SO(3).

    Precondition: orthogonality and ``det(R) == +1`` are checked against
    absolute ``TOL = 1e-12`` (unit scale); inertia symmetry against
    ``TOL * ||I||_F``; ``I_B`` must be realizable (SPD and triangle law);
    frame-invariance and non-negativity against
    ``TOL * |omega|^2 * ||I||_F``.
    """
    rot = _real_array("rotation_wb", rotation_wb, (3, 3))
    inertia_b = _real_array("inertia_body_kgm2", inertia_body_kgm2, (3, 3))
    omega_w = _real_array("omega_world_rad_s", omega_world_rad_s, (3,))
    with np.errstate(over="ignore", invalid="ignore"):
        ortho_err = float(np.max(np.abs(rot.T @ rot - np.eye(3, dtype=np.float64))))
    _req(ortho_err <= TOL, f"not orthogonal ({ortho_err})", RightHandedFrameError)
    with np.errstate(over="ignore", invalid="ignore"):
        det_r = float(np.linalg.det(rot))
    msg = f"rotation_wb must be right-handed SO(3) (det={det_r})"
    _req(abs(det_r - 1.0) <= TOL, msg, RightHandedFrameError, det_r)
    ke_asym, ke_asym_tol = _scaled_asymmetry(inertia_b)
    _req(ke_asym <= ke_asym_tol, "asymmetric inertia")
    # An unrealizable tensor makes T_rot meaningless (an indefinite I_B can
    # return positive energy for one omega and negative for another), so the
    # realizability precondition is enforced before any energy is computed.
    _realizable_principal_moments(inertia_b, "inertia_body_kgm2")
    with np.errstate(over="ignore", invalid="ignore"):
        ke_w = 0.5 * float(omega_w.T @ (rot @ inertia_b @ rot.T) @ omega_w)
        omega_b = rot.T @ omega_w
        ke_b = 0.5 * float(omega_b.T @ inertia_b @ omega_b)
    # Both forms are mathematically identical; bound roundoff purely relative
    # to |omega|^2 * ||I||_F with no bare absolute floor.
    omega_norm = _frobenius_norm(omega_w)
    inertia_norm = _frobenius_norm(inertia_b)
    scale = (omega_norm * inertia_norm) * omega_norm
    inv_tol = TOL * scale
    _req(
        math.isfinite(ke_w)
        and math.isfinite(ke_b)
        and math.isfinite(inv_tol)
        and abs(ke_w - ke_b) <= inv_tol
        and ke_w >= -inv_tol,
        "Frame-invariance failed",
    )
    # With a realizable I_B the quadratic form is non-negative; only signed
    # roundoff bounded by ``inv_tol`` can land below zero, so the clamp absorbs
    # that residue and never masks an unphysical inertia.
    return max(ke_w, 0.0)


def validate_floating_base_pose(
    position_m: object,
    quat_wxyz: object,
    *,
    frame_id: str = FRAME_ID,
    units: str = UNITS,
) -> FloatingBasePoseAudit:
    """Validate SE(3) floating-base position and scalar-first unit quaternion.

    Precondition: quaternion unit-norm error is checked against absolute
    ``TOL = 1e-12``. The sealed DTO is canonical: signed zeros are stripped and
    ``q`` and ``-q`` (the S^3 double cover of one rotation) collapse to the
    ``q_w >= 0`` hemisphere, with a first-nonzero-positive tie-break when
    ``q_w == 0``, so one pose has exactly one receipt digest.
    """
    _req(frame_id == FRAME_ID, f"frame_id must be {FRAME_ID!r}, got {frame_id!r}")
    _req(units == UNITS, f"units must be {UNITS!r}, got {units!r}")
    pos = _real_array("position_m", position_m, (3,))
    quat = _real_array("quat_wxyz", quat_wxyz, (4,))
    qnorm = _frobenius_norm(quat)
    msg = f"quat_wxyz must be a unit quaternion on S^3 (norm={qnorm})"
    _req(abs(qnorm - 1.0) <= TOL, msg, QuaternionManifoldError, qnorm)
    p = (_nz(float(pos[0])), _nz(float(pos[1])), _nz(float(pos[2])))
    q = (
        _nz(float(quat[0])),
        _nz(float(quat[1])),
        _nz(float(quat[2])),
        _nz(float(quat[3])),
    )
    negate = q[0] < 0.0
    if q[0] == 0.0:
        first = next((v for v in q if v != 0.0), 0.0)
        negate = first < 0.0
    if negate:
        q = (_nz(-q[0]), _nz(-q[1]), _nz(-q[2]), _nz(-q[3]))
    return FloatingBasePoseAudit(p, q, qnorm, frame_id, units)


def _check_inertia_audit(audit: SpatialInertiaAudit) -> None:
    """Validate inertia audit types/finiteness, and inequalities when passing."""
    _req(
        isinstance(audit.passed, bool),
        f"receipt: passed flag must be bool for {audit.link_name}",
        val=audit.passed,
    )
    name = audit.link_name
    _req(isinstance(name, str) and bool(name.strip()), "receipt: bad link_name")
    mass = _real_float("mass_kg", audit.mass_kg)
    moments = audit.principal_moments_kgm2
    _req(
        isinstance(moments, (tuple, list)) and len(moments) == 3,
        f"receipt: bad principal moments for {name}",
    )
    vals = tuple(_real_float("principal_moment", m) for m in moments)
    margin = _real_float("triangle_margin_kgm2", audit.triangle_margin_kgm2)
    if not audit.passed:
        return
    _req(mass > 0.0, f"receipt: non-positive mass_kg for {name}", val=mass)
    _req(
        all(m > 0.0 for m in vals),
        f"receipt: non-positive principal moment for {name}",
        val=vals,
    )
    _req(
        vals[0] <= vals[1] <= vals[2],
        f"receipt: principal moments must be canonical ascending for {name}",
        val=vals,
    )
    l1, l2, l3 = vals
    with np.errstate(over="ignore", invalid="ignore"):
        actual_margin = l1 - (l3 - l2)
    scale = l3
    _req(
        actual_margin >= -TOL * scale
        and margin >= -TOL * scale
        and abs(margin - actual_margin) <= TOL * scale,
        f"receipt: triangle margin violated for {name}",
        InertiaTriangleInequalityError,
        margin,
    )


def _check_extent_audit(audit: ExtentParityAudit) -> None:
    """Re-check an extent audit's path, kind, status, hold boundary, and error."""
    _validate_asset_relpath(audit.asset_relpath, "receipt: ")
    _req(
        isinstance(audit.geom_kind, str) and audit.geom_kind in _VALID_GEOM_KINDS,
        f"receipt: bad geom_kind {audit.geom_kind!r}",
    )
    _req(
        isinstance(audit.status, str) and audit.status in _VALID_EXTENT_STATUSES,
        f"receipt: bad extent status {audit.status!r}",
    )
    err = _real_float("max_abs_err_m", audit.max_abs_err_m)
    _req(
        err >= 0.0,
        f"receipt: bad parity error for {audit.asset_relpath}",
        val=err,
    )
    held = _is_held_16387(audit.asset_relpath)
    if audit.status == "VERIFIED":
        _req(
            not held,
            f"receipt: held #16387 asset cannot be VERIFIED: {audit.asset_relpath}",
            HeldAssetBoundaryError,
            audit.asset_relpath,
        )
        _validate_repo_relative_asset_path(audit.asset_relpath)
        _req(
            err <= TOL,
            f"receipt: parity error {err} exceeds tolerance for {audit.asset_relpath}",
            ExtentConversionParityError,
            err,
        )
    else:
        _req(
            held,
            f"receipt: non-held asset cannot be SKIPPED_STANDING_HOLD: {audit.asset_relpath}",
            HeldAssetBoundaryError,
            audit.asset_relpath,
        )
        _req(
            err == 0.0,
            f"receipt: SKIPPED_STANDING_HOLD must have max_abs_err_m == 0.0 for {audit.asset_relpath}",
            val=err,
        )


def _validated_receipt_contents(
    inertia_audits: object,
    extent_audits: object,
    rotational_ke_samples_j: object,
    active_holds: object,
) -> tuple[tuple[float, ...], tuple[str, ...], bool]:
    """Re-check every receipt input and recompute the ready verdict from them."""
    for label, seq in (
        ("inertia_audits", inertia_audits),
        ("extent_audits", extent_audits),
        ("rotational_ke_samples_j", rotational_ke_samples_j),
        ("active_holds", active_holds),
    ):
        _req(
            isinstance(seq, (tuple, list)),
            f"{label} must be a sequence of audits or samples",
            val=type(seq).__name__,
        )
    inertia_items = tuple(cast(Any, inertia_audits))
    extent_items = tuple(cast(Any, extent_audits))
    for inertia_audit in inertia_items:
        _req(
            isinstance(inertia_audit, SpatialInertiaAudit),
            "inertia audit has bad type",
        )
        _check_inertia_audit(inertia_audit)
    for extent_audit in extent_items:
        _req(
            isinstance(extent_audit, ExtentParityAudit),
            "extent audit has bad type",
        )
        _check_extent_audit(extent_audit)
    ke = tuple(
        _nz(_real_float("ke", k)) for k in tuple(cast(Any, rotational_ke_samples_j))
    )
    _req(
        all(k >= 0.0 for k in ke),
        "receipt: rotational KE samples must be non-negative",
        val=ke,
    )
    _req(
        all(isinstance(h, str) for h in tuple(cast(Any, active_holds))),
        "active_holds must contain only strings",
    )
    holds = cast(tuple[str, ...], tuple(cast(Any, active_holds)))
    _req(
        all(bool(h.strip()) for h in holds),
        "active_holds labels must be non-blank",
        val=holds,
    )
    ready = (
        len(holds) == 0
        and len(inertia_items) > 0
        and len(extent_items) > 0
        and all(a.passed for a in inertia_items)
        and all(a.status == "VERIFIED" for a in extent_items)
    )
    return ke, holds, ready


def build_spatial_rigor_receipt(
    *,
    inertia_audits: tuple[SpatialInertiaAudit, ...],
    extent_audits: tuple[ExtentParityAudit, ...],
    rotational_ke_samples_j: tuple[float, ...],
    active_holds: tuple[str, ...] = (),
) -> SpatialRigorReceiptV1:
    """Build a deterministic, hold-aware SHA-256 receipt for spatial audits."""
    ke, holds, ready = _validated_receipt_contents(
        inertia_audits, extent_audits, rotational_ke_samples_j, active_holds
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
    """Verify receipt integrity, recomputing every verdict from its inputs.

    A correct digest alone is not sufficient: a directly constructed receipt
    can be sealed with a valid SHA-256, so the schema/frame/units, every
    audit, the KE samples, and the ``epic_ready_to_close`` flag are all
    re-checked here. Any forged or malformed content verifies as False.
    """
    _req(
        isinstance(receipt, SpatialRigorReceiptV1),
        "receipt must be a SpatialRigorReceiptV1",
        val=type(receipt).__name__,
    )
    if not isinstance(receipt.receipt_sha256, str):
        return False
    try:
        _req(
            receipt.schema_version == "spatial_rigor_receipt_v1"
            and receipt.coordinate_frame == FRAME_ID
            and receipt.units == UNITS,
            "receipt metadata mismatch",
        )
        _req(
            isinstance(receipt.epic_ready_to_close, bool),
            "receipt ready flag must be bool",
        )
        _, _, ready = _validated_receipt_contents(
            receipt.inertia_audits,
            receipt.extent_audits,
            receipt.rotational_ke_samples_j,
            receipt.active_holds,
        )
        _req(
            receipt.epic_ready_to_close == ready,
            "receipt ready flag does not match recomputed verdict",
        )
        expected = hashlib.sha256(
            receipt.to_canonical_json().encode("utf-8")
        ).hexdigest()
    except (SpatialGateContractError, TypeError, ValueError, AttributeError):
        return False
    return hmac.compare_digest(expected, receipt.receipt_sha256)
