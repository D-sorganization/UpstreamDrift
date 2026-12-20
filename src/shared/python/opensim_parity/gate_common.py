"""Shared helpers for the Track B OpenSim parity gates (UD #15793).

Used by :mod:`moco_tracking_gate` and :mod:`rra_reconciliation_gate` so the
identity checks, numeric coercion, residual metrics, failure formatting and
receipt hashing exist once. Every check raises explicitly, so it also holds
under ``python -O``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping

import numpy as np
from numpy.typing import NDArray

SHA256_RE = re.compile(r"[0-9a-f]{64}")
Array = NDArray[np.float64]


def require_non_empty_str(
    name: str,
    value: object,
    error: type[Exception],
    allowed: tuple[str, ...] = (),
) -> str:
    """Return ``value`` if it is a non-blank ``str`` (one of ``allowed`` if given)."""
    if not isinstance(value, str) or not value.strip():
        raise error(f"{name} must be a non-empty string")
    if allowed and value not in allowed:
        raise error(f"{name} must be one of {allowed}: {value!r}")
    return value


def require_sha256(name: str, value: object, error: type[Exception]) -> str:
    """Return ``value`` if it is 64 lowercase hex characters."""
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise error(f"{name} must be 64 lowercase hex characters")
    return value


_MAX_EXACT_INT = 2**53
_MAX_CONTAINER_DEPTH = 32


class _ContainerCycleError(ValueError):
    """A payload container is cyclic or nested past the depth cap (audit 3018 P0-1).

    A ``ValueError`` so untyped callers still see a contract error; gates map it
    to their own contract error type at the call site.
    """


def _enter_container(value: object, active: set[int], depth: int) -> None:
    """Register ``value`` on the active path, or fail closed on cycle/depth breach."""
    key = id(value)
    if key in active:
        raise _ContainerCycleError("container payload must be acyclic")
    if depth > _MAX_CONTAINER_DEPTH:
        raise _ContainerCycleError(
            f"container payload nested deeper than {_MAX_CONTAINER_DEPTH} levels"
        )
    active.add(key)


def _contains_bool_or_imprecise_int(
    value: object,
    _active: set[int] | None = None,
    _depth: int = 0,
) -> bool:
    """True if ``value`` holds a bool element or an int beyond exact float64 range.

    Scans Python sequences before ``np.asarray`` promotion, because a mixed
    sequence like ``[True, 26.5]`` promotes to float64 and would hide the bool.
    Containers are tracked by identity on the active path, so a self-referential
    list or object array raises instead of recursing forever, while a container
    reused across sibling branches stays legal.
    """
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return abs(int(value)) > _MAX_EXACT_INT
    active: set[int] = set() if _active is None else _active
    if isinstance(value, (np.ndarray, Iterable)) and not isinstance(
        value, (str, bytes)
    ):
        _enter_container(value, active, _depth)
        try:
            items = value.flat if isinstance(value, np.ndarray) else value
            return any(
                _contains_bool_or_imprecise_int(item, active, _depth + 1)
                for item in items
            )
        finally:
            active.discard(id(value))
    return False


def real_f64_copy(name: str, value: object, error: type[Exception]) -> Array:
    """Return a float64 copy after rejecting bool, complex, object, NaN and inf.

    Booleans and integers beyond 2**53 are rejected before NumPy promotion,
    so they cannot silently become 1.0 or lose precision.
    """
    try:
        cyclic = _contains_bool_or_imprecise_int(value)
    except _ContainerCycleError as exc:
        raise error(f"{name} must be a real payload: {exc}") from None
    if cyclic:
        raise error(f"{name} must be real numeric without bool or imprecise ints")
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise error(f"{name} must be real numeric, got {raw.dtype}")
    if raw.dtype.kind in "iu" and raw.size:
        # Signed min/max: ``np.abs(np.int64(-2**63))`` overflows back to
        # ``-2**63`` and would read as exactly representable.
        low, high = int(raw.min()), int(raw.max())
        if low < -_MAX_EXACT_INT or high > _MAX_EXACT_INT:
            raise error(f"{name} contains integers beyond exact float64 range")
    out = np.array(raw, dtype=np.float64, copy=True)
    if not np.isfinite(out).all():
        raise error(f"{name} contains NaN or inf")
    return out


def _scaled(x: Array) -> tuple[Array, float]:
    scale = float(np.max(np.abs(x))) if x.size else 0.0
    if scale == 0.0:
        return x, scale
    return x / scale, scale


def row_norm_rms(x: Array) -> float:
    """RMS of the per-row Euclidean norms of a 2-D array (max-abs scaled)."""
    scaled, scale = _scaled(x)
    if scale == 0.0:
        return 0.0
    norms_sq = np.sum(np.square(scaled), axis=1)
    return float(np.sqrt(np.mean(norms_sq)) * scale)


def row_norm_peak(x: Array) -> float:
    """Largest per-row Euclidean norm of a 2-D array (max-abs scaled)."""
    scaled, scale = _scaled(x)
    if scale == 0.0:
        return 0.0
    return float(np.max(np.sqrt(np.sum(np.square(scaled), axis=1))) * scale)


def limit_failures(checks: Iterable[tuple[str, float, float]]) -> tuple[str, ...]:
    """Format ``label: measured > limit`` for each check whose measure exceeds it.

    A measure equal to its limit passes.
    """
    return tuple(
        f"{label}: {measured:.12g} > {limit}"
        for label, measured, limit in checks
        if measured > limit
    )


def _normalise(
    value: object,
    _active: set[int] | None = None,
    _depth: int = 0,
) -> object:
    """-0.0 -> +0.0, tuples -> lists, recursively through dicts and sequences.

    Containers are tracked by identity on the active path: a self-referential
    body raises ``_ContainerCycleError`` (a ``ValueError``) instead of exhausting
    the interpreter stack, so the hash fails closed on a tampered payload.
    """
    if isinstance(value, float):
        return value + 0.0
    if isinstance(value, (tuple, list, Mapping)):
        active: set[int] = set() if _active is None else _active
        _enter_container(value, active, _depth)
        try:
            if isinstance(value, (tuple, list)):
                return [_normalise(item, active, _depth + 1) for item in value]
            return {
                key: _normalise(item, active, _depth + 1) for key, item in value.items()
            }
        finally:
            active.discard(id(value))
    return value


def receipt_sha256(body: Mapping[str, object]) -> str:
    """SHA-256 of the canonical (sorted-key, NaN-free) JSON encoding of ``body``."""
    text = json.dumps(_normalise(body), sort_keys=True, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
