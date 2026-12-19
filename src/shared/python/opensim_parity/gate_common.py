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


def _contains_bool_or_imprecise_int(value: object) -> bool:
    """True if ``value`` holds a bool element or an int beyond exact float64 range.

    Scans Python sequences before ``np.asarray`` promotion, because a mixed
    sequence like ``[True, 26.5]`` promotes to float64 and would hide the bool.
    """
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return abs(int(value)) > _MAX_EXACT_INT
    if isinstance(value, np.ndarray):
        return any(_contains_bool_or_imprecise_int(item) for item in value.flat)
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        return any(_contains_bool_or_imprecise_int(item) for item in value)
    return False


def real_f64_copy(name: str, value: object, error: type[Exception]) -> Array:
    """Return a float64 copy after rejecting bool, complex, object, NaN and inf.

    Booleans and integers beyond 2**53 are rejected before NumPy promotion,
    so they cannot silently become 1.0 or lose precision.
    """
    if _contains_bool_or_imprecise_int(value):
        raise error(f"{name} must be real numeric without bool or imprecise ints")
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise error(f"{name} must be real numeric, got {raw.dtype}")
    if (
        raw.dtype.kind in "iu"
        and raw.size
        and int(np.max(np.abs(raw))) > _MAX_EXACT_INT
    ):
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


def _normalise(value: object) -> object:
    """-0.0 -> +0.0, tuples -> lists, recursively through dicts and sequences."""
    if isinstance(value, float):
        return value + 0.0
    if isinstance(value, (tuple, list)):
        return [_normalise(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _normalise(item) for key, item in value.items()}
    return value


def receipt_sha256(body: Mapping[str, object]) -> str:
    """SHA-256 of the canonical (sorted-key, NaN-free) JSON encoding of ``body``."""
    text = json.dumps(_normalise(body), sort_keys=True, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
