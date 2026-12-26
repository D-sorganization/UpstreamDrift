"""Shared contracts, DTOs, numeric guards, and path hygiene for spatial gates."""

from __future__ import annotations

import hashlib
import json
import math
import posixpath
from dataclasses import asdict, dataclass
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from src.shared.python.contracts import ContractViolationError

EMPTY_SHA256: str = hashlib.sha256(b"").hexdigest()
FRAME_ID: str = "z_up_rh"
UNITS: str = "SI"
TOL: float = 1.0e-12
_EXACT_FLOAT64_INT_LIMIT: int = 2**53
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
# URDF full-extent arity per MJCF primitive family. ``cylinder``/``capsule``
# additionally accept an MJCF ``fromto`` axis, in which case ``size`` carries
# only the radius and the half-length is measured from the two endpoints.
_URDF_EXTENT_ARITY: dict[str, int] = {
    "box": 3,
    "cylinder": 2,
    "capsule": 2,
    "sphere": 1,
    "ellipsoid": 3,
}
_VALID_GEOM_KINDS: tuple[str, ...] = tuple(_URDF_EXTENT_ARITY)
_FROMTO_AXIS_KINDS: tuple[str, ...] = ("cylinder", "capsule")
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


def _is_masked_value(val: object) -> bool:
    """True for a MaskedArray or the masked-constant singleton."""
    return isinstance(val, np.ma.MaskedArray) or val is np.ma.masked


def _nz(v: float) -> float:
    return 0.0 if v == 0.0 else float(v)


def _frobenius_norm(arr: NDArray[np.float64]) -> float:
    """Return the Euclidean/Frobenius norm without squaring overflow/underflow."""
    if arr.size == 0:
        return 0.0
    peak = float(np.max(np.abs(arr)))
    if peak == 0.0:
        return 0.0
    with np.errstate(all="ignore"):
        return peak * float(np.linalg.norm(arr / peak))


def _scaled_asymmetry(mat: NDArray[np.float64]) -> tuple[float, float]:
    """Return (asymmetry, bound) with the bound scaled by ``||mat||_F``.

    A bare absolute bound false-rejects roundoff-level asymmetry of large
    inertias and false-admits magnitude-relative asymmetry of tiny ones.
    """
    with np.errstate(all="ignore"):
        asym = float(np.max(np.abs(mat - mat.T))) if mat.size else 0.0
    return asym, TOL * _frobenius_norm(mat)


def _real_float(name: str, val: object) -> float:
    """Validate a real scalar and coerce losslessly to finite float64.

    Refuses bools, non-real scalars, integers outside ``[-2**53, 2**53]``, and
    floating-point dtypes that cannot round-trip through float64 (matching
    ``_real_array``).
    """
    _req(not isinstance(val, (bool, np.bool_)), f"{name} must not be bool")
    _req(
        not _is_masked_value(val),
        f"{name} must not be masked",
    )
    if isinstance(val, (int, np.integer)):
        ival = int(val)
        _req(
            -_EXACT_FLOAT64_INT_LIMIT <= ival <= _EXACT_FLOAT64_INT_LIMIT,
            f"{name} integer {ival} is not exactly representable in float64",
            val=ival,
        )
        num = float(ival)
    elif isinstance(val, np.floating):
        _req(
            val.dtype.itemsize in (4, 8),
            f"{name} dtype {val.dtype} cannot round-trip through float64",
            val=str(val.dtype),
        )
        try:
            num = float(val)
        except OverflowError as exc:
            raise SpatialGateContractError(f"{name} overflows float64", val) from exc
    elif isinstance(val, float):
        num = float(val)
    else:
        raise SpatialGateContractError(f"{name} must be a real scalar", val)
    _req(math.isfinite(num), f"{name} must be finite", val=num)
    return num


def _contains_bool_or_masked_element(
    val: object,
    _active: set[int] | None = None,
    _depth: int = 0,
) -> bool:
    """Return True if val or any nested sequence element is a bool or masked.

    ``np.asarray`` silently promotes ``True`` to ``1.0`` and drops a
    ``MaskedArray``'s mask inside a numeric sequence, so both must be
    refused by walking the raw input *before* any array coercion runs.
    numpy coerces any integer-indexable object, not only lists and tuples,
    so the walk follows the same surface; self references and over-deep
    nesting fail closed instead of raising ``RecursionError``.
    """
    if isinstance(val, (bool, np.bool_)) or _is_masked_value(val):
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
        seq_val = cast(Any, val)
        try:
            children = [seq_val[i] for i in range(len(seq_val))]
        except SpatialGateContractError:
            raise
        except Exception:
            # A hostile sequence protocol may raise anything; fall through so
            # the np.asarray coercion below fails closed as a contract error.
            return False
    else:
        return False
    active = set() if _active is None else _active
    key = id(val)
    _req(key not in active, "input contains a cyclic container", val=val)
    active.add(key)
    try:
        return any(
            _contains_bool_or_masked_element(item, active, _depth + 1)
            for item in children
        )
    finally:
        active.discard(key)


def _real_array(name: str, val: object, shape: tuple[int, ...]) -> NDArray[np.float64]:
    _req(not isinstance(val, (bool, np.bool_)), f"{name} must not be bool")
    # np.asarray silently drops a MaskedArray's mask and exposes the hidden
    # data, so masked input is refused instead of being unmasked.
    _req(not isinstance(val, np.ma.MaskedArray), f"{name} must not be masked")
    _req(
        not _contains_bool_or_masked_element(val),
        f"{name} must not contain bool or masked elements",
        val=val,
    )
    try:
        # asanyarray (unlike asarray) preserves a MaskedArray handed back by
        # a hostile __array__, so the mask check below can refuse it instead
        # of silently unmasking the hidden data.
        raw = np.asanyarray(val)
    except SpatialGateContractError:
        raise
    except Exception as exc:
        # Ragged input raises before any dtype/shape guard can run, and hostile
        # __array__ implementations may raise anything, so every coercion
        # failure is re-raised as the contract error, never leaked raw.
        raise SpatialGateContractError(
            f"{name} is not a homogeneous array", val
        ) from exc
    _req(not isinstance(raw, np.ma.MaskedArray), f"{name} must not be masked")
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
        for label, extreme in (("max", int(raw.max())), ("min", int(raw.min()))):
            _req(
                -_EXACT_FLOAT64_INT_LIMIT <= extreme <= _EXACT_FLOAT64_INT_LIMIT,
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
    # A directory spelling (".", "./", "models/", "models/.") names no file
    # asset, so it cannot seal a VERIFIED parity audit.
    _req(
        parts[-1] not in ("", ".", ".."),
        "asset_relpath must name a file asset",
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
