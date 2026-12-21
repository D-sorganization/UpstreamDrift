"""Input-contract primitives for the SHOW-C3 target-deviation ledger (#14559).

Private to :mod:`target_deviation_ledger`: the domain error, the ``python -O``
safe ``_require``/``_ensure`` guards, pre-coercion float64 scalar and vector
validation, record-field validators, the overflow-safe L2 norm and the
canonical RFC-8259 SHA-256 digest.  Split out so the ledger module stays below
the monolith-register threshold; import the public names from
:mod:`src.shared.python.impact_optimization`.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from src.shared.python.contracts import ContractViolationError, ensure, require

EMPTY_SHA256: str = hashlib.sha256(b"").hexdigest()
_MAX_SEED: int = 2**63 - 1
_CANONICAL_FRAME_ID: str = "z_up_rh"
_HEX_DIGITS: frozenset[str] = frozenset("0123456789abcdef")


class TargetDeviationContractError(ContractViolationError, ValueError):
    """Domain contract violation for target-deviation ledger evaluation."""

    def __init__(self, message: str, condition_type: str = "TargetDeviation") -> None:
        super().__init__(condition_type=condition_type, message=message)


def _require(condition: bool, message: str) -> None:
    """Enforce precondition identically under normal execution and python -O."""
    if not condition:
        raise TargetDeviationContractError(message)
    require(condition, message)


def _ensure(condition: bool, message: str) -> None:
    """Enforce postcondition identically under normal execution and python -O."""
    if not condition:
        raise TargetDeviationContractError(message)
    ensure(condition, message)


def _norm_f64(value: float) -> float:
    """Normalize -0.0 to +0.0 for deterministic IEEE-754 serialization."""
    return 0.0 if value == 0.0 else value


def _set_fields(obj: object, **fields: Any) -> None:
    """Assign validated attributes on a frozen dataclass during __post_init__."""
    for key, value in fields.items():
        object.__setattr__(obj, key, value)


def _require_seed(seed: object) -> int:
    """Validate deterministic RNG seed is a non-bool int in [0, 2**63 - 1]."""
    _require(
        isinstance(seed, int) and not isinstance(seed, bool) and 0 <= seed <= _MAX_SEED,
        f"seed must be a non-bool int in [0, {_MAX_SEED}], got {seed!r}",
    )
    assert isinstance(seed, int)
    return seed


def _require_frame_id(frame_id: object) -> str:
    """Validate canonical coordinate frame identifier.

    Requires an exact ``str`` (rejecting subclasses whose ``__eq__`` could
    spoof the canonical frame) equal to ``_CANONICAL_FRAME_ID``.
    Raises ``TargetDeviationContractError`` otherwise.
    """
    _require(
        type(frame_id) is str and frame_id == _CANONICAL_FRAME_ID,
        f"frame_id must be {_CANONICAL_FRAME_ID!r}, got {frame_id!r}",
    )
    assert type(frame_id) is str
    return frame_id


def _require_bool(val: object, name: str) -> bool:
    """Validate strict Python bool."""
    _require(isinstance(val, bool), f"{name} must be bool, got {type(val).__name__}")
    assert isinstance(val, bool)
    return val


def _require_sha256_hex(digest: object, name: str = "ledger_sha256") -> str:
    """Validate a 64-character lowercase hexadecimal non-empty SHA-256 digest."""
    _require(
        isinstance(digest, str)
        and len(digest) == 64
        and digest != EMPTY_SHA256
        and all(ch in _HEX_DIGITS for ch in digest),
        f"{name} must be a valid non-empty 64-char lowercase hex SHA-256 digest",
    )
    assert isinstance(digest, str)
    return digest


def _require_active_bounds(bounds: object) -> tuple[tuple[str, int], ...]:
    """Validate active torque bound classification tuples."""
    _require(isinstance(bounds, tuple), "active_torque_bounds must be a tuple")
    assert isinstance(bounds, tuple)
    previous_idx = -1
    for entry in bounds:
        _require(
            isinstance(entry, tuple) and len(entry) == 2,
            f"active_torque_bounds entry must be a 2-tuple, got {entry!r}",
        )
        kind, idx = entry
        _require(
            isinstance(kind, str) and kind in ("lower", "upper"),
            f"active bound kind must be 'lower' or 'upper', got {kind!r}",
        )
        _require(
            isinstance(idx, int) and not isinstance(idx, bool) and idx >= 0,
            f"active bound index must be non-negative int, got {idx!r}",
        )
        _require(
            idx > previous_idx,
            "active_torque_bounds indices must be strictly increasing "
            f"(one bound per coordinate, in order), got {bounds!r}",
        )
        previous_idx = idx
    return bounds


def _require_f64_scalar(
    val: object,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    lo_inc: bool = True,
) -> float:
    """Validate and convert a scalar to finite float64 before numeric coercion."""
    if isinstance(val, (bool, np.bool_)):
        raise TargetDeviationContractError(f"{name} must not be bool, got {val!r}")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise TargetDeviationContractError(
            f"{name} must be real numeric, got {type(val).__name__}"
        )
    try:
        fval = float(val)
    except (OverflowError, ValueError, TypeError) as exc:
        raise TargetDeviationContractError(
            f"{name} cannot be represented as float64: {val!r}"
        ) from exc
    if not math.isfinite(fval):
        raise TargetDeviationContractError(f"{name} must be finite, got {val!r}")
    if lo is not None and not (fval >= lo if lo_inc else fval > lo):
        raise TargetDeviationContractError(f"{name} violates lower bound {lo}: {fval}")
    if hi is not None and not (fval <= hi):
        raise TargetDeviationContractError(f"{name} violates upper bound {hi}: {fval}")
    return _norm_f64(fval)


def _require_f64_1d(arr: object, name: str) -> np.ndarray:
    """Validate and return a read-only 1-D float64 copy of a numeric vector."""
    if isinstance(arr, np.ndarray):
        if isinstance(arr, np.ma.MaskedArray):
            raise TargetDeviationContractError(f"{name} must not be a masked array")
        if arr.dtype == np.bool_ or arr.dtype == object:
            raise TargetDeviationContractError(
                f"{name} must not have dtype {arr.dtype}"
            )
        if not np.issubdtype(arr.dtype, np.number) or np.issubdtype(
            arr.dtype, np.complexfloating
        ):
            raise TargetDeviationContractError(
                f"{name} must have real numeric dtype, got {arr.dtype}"
            )
        try:
            vec = np.array(arr, dtype=np.float64, copy=True)
        except (OverflowError, ValueError, TypeError) as exc:
            raise TargetDeviationContractError(
                f"{name} cannot be converted to float64 array"
            ) from exc
    else:
        if not isinstance(arr, Sequence) or isinstance(arr, (str, bytes, bytearray)):
            raise TargetDeviationContractError(
                f"{name} must be 1-D numeric sequence, got {type(arr).__name__}"
            )
        items = [_require_f64_scalar(item, f"{name}[]") for item in arr]
        vec = np.array(items, dtype=np.float64, copy=True)

    _require(vec.ndim == 1, f"{name} must be 1-D, got ndim={vec.ndim}")
    _require(vec.size >= 1, f"{name} must be non-empty")
    _require(bool(np.all(np.isfinite(vec))), f"{name} must contain only finite values")
    vec[vec == 0.0] = 0.0
    vec.flags.writeable = False
    return vec


def _l2_norm_scaled(diff: np.ndarray) -> float:
    """Overflow-safe L2 norm scaled by the largest absolute component."""
    with np.errstate(over="ignore", invalid="ignore"):
        scale = float(np.max(np.abs(diff))) if diff.size else 0.0
        if scale == 0.0:
            return 0.0
        if not math.isfinite(scale):
            return math.inf
        return scale * float(np.linalg.norm(diff / scale, ord=2))


def _canonical_ledger_sha256(payload: dict[str, Any]) -> str:
    """Compute canonical RFC-8259 UTF-8 JSON SHA-256 digest."""
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
