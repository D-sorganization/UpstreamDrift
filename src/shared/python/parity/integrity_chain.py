"""Integrity hash chain for cross-engine parity bundles (UD#14756, slice 2).

A candidate id binds model hash, capture hash, operation and both state vectors.
A bundle seals a canonical JSON envelope plus the digests of its arrays; a chain
links bundles by digest. Every failure raises :class:`IntegrityError` (fail
closed). Nothing here unpickles: bundles load as strict JSON only, and numeric
inputs are checked for bool, NaN, infinity and object dtype *before* conversion.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

SCHEMA = "ud/parity-integrity/v1"
GENESIS = "0" * 64
_HEX64 = re.compile(r"[0-9a-f]{64}")
_OPERATION = re.compile(r"[a-z][a-z0-9_.-]{0,63}")
_BODY_KEYS = ("schema", "payload", "arrays", "prev")
_BUNDLE_KEYS = frozenset((*_BODY_KEYS, "digest"))
_REAL_SCALARS = (int, float, np.integer, np.floating)
__all__ = [
    "GENESIS",
    "IntegrityError",
    "array_digest",
    "candidate_id",
    "load_bundle",
    "seal_bundle",
    "unique_json_object",
    "verify_bundle",
    "verify_chain",
]


class IntegrityError(ValueError):
    """Raised when an integrity precondition or tamper check fails."""


def _digest_text(value: object, name: str) -> str:
    if not isinstance(value, str) or _HEX64.fullmatch(value) is None:
        raise IntegrityError(f"{name} must be a 64-character lowercase hex digest")
    return value


def _canonical(obj: Any) -> bytes:
    try:
        text = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise IntegrityError(f"value is not canonical finite JSON: {exc}") from exc
    return text.encode("ascii")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _finite_vector(values: object, name: str) -> np.ndarray:
    """Validate a non-empty 1-D real vector before any float conversion."""
    if isinstance(values, np.ndarray):
        if values.dtype.kind not in "iuf":
            raise IntegrityError(
                f"{name} must be a real numeric array, not {values.dtype}"
            )
        items: Sequence[Any] = values.ravel().tolist() if values.ndim == 1 else []
        if values.ndim != 1:
            raise IntegrityError(f"{name} must be one-dimensional")
    elif isinstance(values, (list, tuple)):
        items = values
    else:
        raise IntegrityError(f"{name} must be a list, tuple or ndarray")
    if len(items) == 0:
        raise IntegrityError(f"{name} must not be empty")
    for item in items:
        # Complex is excluded explicitly: float() would drop the imaginary part.
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, _REAL_SCALARS):
            raise IntegrityError(f"{name} holds a non-real, non-numeric or bool value")
    try:
        vec = np.asarray(items, dtype="<f8") + 0.0  # + 0.0 folds -0.0 into 0.0
    except OverflowError as exc:
        raise IntegrityError(f"{name} holds a value outside float64 range") from exc
    if not bool(np.isfinite(vec).all()):
        raise IntegrityError(f"{name} holds a NaN, infinite or out-of-range value")
    return vec


def array_digest(values: object, name: str = "array") -> str:
    """SHA-256 over dtype, length and little-endian float64 bytes."""
    vec = _finite_vector(values, name)
    return _sha(b"f8le|" + str(vec.size).encode() + b"|" + vec.tobytes())


def candidate_id(
    *,
    model_hash: str,
    capture_hash: str,
    operation: str,
    state_a: object,
    state_b: object,
) -> str:
    """Provenance-bound candidate id over model, capture, operation and both states."""
    if not isinstance(operation, str) or _OPERATION.fullmatch(operation) is None:
        raise IntegrityError("operation must be a lowercase identifier")
    return _sha(
        _canonical(
            {
                "schema": SCHEMA,
                "model_hash": _digest_text(model_hash, "model_hash"),
                "capture_hash": _digest_text(capture_hash, "capture_hash"),
                "operation": operation,
                "state_a": array_digest(state_a, "state_a"),
                "state_b": array_digest(state_b, "state_b"),
            }
        )
    )


def _body(bundle: Mapping[str, Any]) -> dict[str, Any]:
    return {k: bundle[k] for k in _BODY_KEYS}


def _check_structure(bundle: object) -> Mapping[str, Any]:
    """Require exactly the sealed keys, a mapping payload and hex array digests."""
    if not isinstance(bundle, Mapping):
        raise IntegrityError("bundle must be a mapping")
    keys = set(bundle)
    if keys != _BUNDLE_KEYS:
        missing = sorted(_BUNDLE_KEYS - keys, key=str)
        extra = sorted(keys - _BUNDLE_KEYS, key=str)
        raise IntegrityError(f"bundle keys invalid: missing={missing} extra={extra}")
    if not isinstance(bundle["payload"], Mapping):
        raise IntegrityError("bundle payload must be a mapping")
    arrays = bundle["arrays"]
    if not isinstance(arrays, Mapping):
        raise IntegrityError("bundle arrays must be a mapping of digests")
    for key, digest in arrays.items():
        if not isinstance(key, str):
            raise IntegrityError("bundle arrays keys must be strings")
        _digest_text(digest, f"arrays[{key!r}]")
    return bundle


def seal_bundle(
    payload: Mapping[str, Any],
    arrays: Mapping[str, object],
    *,
    prev_digest: str | None,
) -> dict[str, Any]:
    """Seal a canonical envelope with array digests, linked to ``prev_digest``."""
    prev = GENESIS if prev_digest is None else _digest_text(prev_digest, "prev_digest")
    body: dict[str, Any] = {
        "schema": SCHEMA,
        "payload": dict(payload),
        "arrays": {
            str(k): array_digest(v, f"array {k!r}") for k, v in sorted(arrays.items())
        },
        "prev": prev,
    }
    return {**body, "digest": _sha(_canonical(body))}


def verify_bundle(
    bundle: Mapping[str, Any], arrays: Mapping[str, object] | None = None
) -> str:
    """Recompute a bundle digest; optionally check supplied arrays against it."""
    bundle = _check_structure(bundle)
    try:
        if bundle["schema"] != SCHEMA:
            raise IntegrityError("unsupported bundle schema")
        _digest_text(bundle["prev"], "prev")
        stored = _digest_text(bundle["digest"], "digest")
        if _sha(_canonical(_body(bundle))) != stored:
            raise IntegrityError("bundle digest mismatch (envelope was altered)")
        if arrays is not None:
            if set(arrays) != set(bundle["arrays"]):
                raise IntegrityError("array digest set does not match the bundle")
            for key, value in arrays.items():
                if array_digest(value, f"array {key!r}") != bundle["arrays"][key]:
                    raise IntegrityError(f"array digest mismatch for {key!r}")
    except (KeyError, TypeError) as exc:
        raise IntegrityError(f"malformed bundle: {exc!r}") from exc
    return stored


def verify_chain(bundles: Sequence[Mapping[str, Any]]) -> str:
    """Verify every bundle and every link; return the head digest."""
    if len(bundles) == 0:
        raise IntegrityError("chain is empty")
    expected = GENESIS
    for index, raw in enumerate(bundles):
        bundle = _check_structure(raw)
        if bundle["prev"] != expected:
            kind = "genesis" if index == 0 else "link"
            raise IntegrityError(f"broken chain {kind} at bundle {index}")
        expected = verify_bundle(bundle)
    return expected


def _reject_constant(token: str) -> Any:
    raise IntegrityError(f"non-finite JSON constant {token!r} is not allowed")


def unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build one JSON object, refusing duplicate keys at any nesting level."""
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise IntegrityError(f"duplicate JSON key {key!r} is not allowed")
        out[key] = value
    return out


def load_bundle(data: bytes) -> dict[str, Any]:
    """Load a bundle as strict JSON; pickle and other formats fail closed.

    Duplicate keys at any depth, non-finite constants and a key set other than
    the sealed one are refused before the caller sees the bundle.
    """
    try:
        parsed = json.loads(
            data.decode("utf-8"),
            parse_constant=_reject_constant,
            object_pairs_hook=unique_json_object,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IntegrityError(
            "bundle must be strict UTF-8 JSON (pickle is refused)"
        ) from exc
    if not isinstance(parsed, dict):
        raise IntegrityError("bundle JSON must be an object")
    _check_structure(parsed)
    return parsed
