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


def real_f64_copy(name: str, value: object, error: type[Exception]) -> Array:
    """Return a float64 copy after rejecting bool, complex, object, NaN and inf."""
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise error(f"{name} must be real numeric, got {raw.dtype}")
    out = np.array(raw, dtype=np.float64, copy=True)
    if not np.isfinite(out).all():
        raise error(f"{name} contains NaN or inf")
    return out


def row_norm_rms(x: Array) -> float:
    """RMS of the per-row Euclidean norms of a 2-D array."""
    return float(np.sqrt(np.mean(np.sum(np.square(x), axis=1))))


def row_norm_peak(x: Array) -> float:
    """Largest per-row Euclidean norm of a 2-D array."""
    return float(np.max(np.linalg.norm(x, axis=1)))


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
