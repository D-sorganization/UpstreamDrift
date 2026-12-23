"""Sealed cohort provenance binding (band2-upstreamdrift-20261221-6415).

Ties cohort/outcome ids to artifact bytes under an allowed root: SHA-256
must match ``provenance_sha256`` and a value recomputed from the artifact
by an injected callable must match ``outcome_value`` (exact for ints,
relative tolerance for floats). The seal is an unkeyed digest binding a
number to bytes, not proof of who produced them.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import re
import struct
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

__all__ = [
    "CrossBindingError",
    "DigestMismatchError",
    "DuplicateSealError",
    "InvalidRecordError",
    "MissingArtifactError",
    "SealedCohortError",
    "SealedRecord",
    "TruncatedArtifactError",
    "resolve_artifact",
    "seal_cohort",
    "sha256_of",
    "verify_digest",
    "verify_seal",
]
_FIELDS = (
    "cohort_id",
    "outcome_id",
    "artifact_relpath",
    "provenance_sha256",
    "outcome_value",
    "sealed",
)
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")


class SealedCohortError(ValueError):
    """Base class for every sealed-cohort binding failure."""


class MissingArtifactError(SealedCohortError):
    """Artifact is absent or empty."""


class DigestMismatchError(SealedCohortError):
    """Artifact bytes do not hash to the sealed provenance digest."""


class CrossBindingError(SealedCohortError):
    """Artifact binding/value names a different cohort or outcome."""


class TruncatedArtifactError(SealedCohortError):
    """Artifact is shorter than the recompute step requires."""


class DuplicateSealError(SealedCohortError):
    """The same outcome was already sealed."""


class InvalidRecordError(SealedCohortError):
    """Record fields violate the contract (types, numerics, paths, cycles)."""


def _acyclic(v: Any, seen: set[int]) -> None:
    if not isinstance(v, (Mapping, list, tuple, set, frozenset)):
        return
    if id(v) in seen:
        raise InvalidRecordError("record contains a cyclic structure")
    seen.add(id(v))
    try:
        for item in v.values() if isinstance(v, Mapping) else v:
            _acyclic(item, seen)
    finally:
        seen.discard(id(v))


def _num(v: Any, field: str) -> int | float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise InvalidRecordError(f"{field} must be int/float, not {type(v).__name__}")
    try:
        ok = math.isfinite(v)
    except (OverflowError, TypeError, ValueError) as e:  # huge ints overflow
        raise InvalidRecordError(f"{field} is not finite: {v!r}") from e
    if not ok:
        raise InvalidRecordError(f"{field} must be finite, got {v!r}")
    return v


def _id(v: Any, field: str) -> str:
    if not isinstance(v, str) or not v.strip() or v != v.strip():
        raise InvalidRecordError(f"{field} must be a non-empty string")
    if "|" in v or any(ord(c) < 0x20 for c in v):
        raise InvalidRecordError(f"{field} contains forbidden characters")
    return v


def _relpath(v: Any) -> str:
    if not isinstance(v, str) or not v.strip() or v != v.strip() or "\x00" in v:
        raise InvalidRecordError("artifact_relpath must be a non-empty relative string")
    win, posix = PureWindowsPath(v), PurePosixPath(v)
    if win.is_absolute() or win.drive or posix.is_absolute():
        raise InvalidRecordError(f"artifact_relpath must be relative: {v!r}")
    if ".." in win.parts + posix.parts or "." in win.parts + posix.parts:
        raise InvalidRecordError(f"artifact_relpath escapes root: {v!r}")
    return v


def _validate(raw: Mapping[str, Any]) -> dict[str, Any]:
    miss = [n for n in _FIELDS if n not in raw]
    if miss:
        raise InvalidRecordError(f"record missing fields: {', '.join(miss)}")
    dg = raw["provenance_sha256"]
    if not isinstance(dg, str) or not _DIGEST_RE.fullmatch(dg):
        raise InvalidRecordError("provenance_sha256 must be 64 lowercase hex")
    if raw["sealed"] is not True:
        raise InvalidRecordError("sealed must be True")
    return {
        "cohort_id": _id(raw["cohort_id"], "cohort_id"),
        "outcome_id": _id(raw["outcome_id"], "outcome_id"),
        "artifact_relpath": _relpath(raw["artifact_relpath"]),
        "provenance_sha256": dg,
        "outcome_value": _num(raw["outcome_value"], "outcome_value"),
        "sealed": True,
    }


def _coerce(rec: Any) -> dict[str, Any]:
    if isinstance(rec, SealedRecord):
        return {n: getattr(rec, n) for n in _FIELDS}
    if not isinstance(rec, Mapping):
        raise InvalidRecordError(f"record must be a mapping, not {type(rec).__name__}")
    try:
        _acyclic(rec, set())
    except RecursionError as e:
        raise InvalidRecordError("record is cyclic/too deeply nested") from e
    return _validate(rec)


@dataclass(frozen=True, eq=False)
class SealedRecord(Mapping):
    """Immutable sealed cohort record; also a read-only mapping."""

    cohort_id: str
    outcome_id: str
    artifact_relpath: str
    provenance_sha256: str
    outcome_value: int | float
    sealed: bool = True

    def __post_init__(self) -> None:
        for k, v in _validate({n: getattr(self, n) for n in _FIELDS}).items():
            object.__setattr__(self, k, v)

    def __getitem__(self, k: str) -> Any:
        if k not in _FIELDS:
            raise KeyError(k)
        return getattr(self, k)

    def __iter__(self) -> Iterator[str]:
        return iter(_FIELDS)

    def __len__(self) -> int:
        return len(_FIELDS)

    def __eq__(self, o: Any) -> bool:
        return dict(self) == dict(o) if isinstance(o, Mapping) else NotImplemented

    def __hash__(self) -> int:
        return hash(tuple(dict(self)[n] for n in _FIELDS))


def resolve_artifact(root: Any, relpath: str) -> Path:
    """Resolve ``relpath`` inside ``root``, refusing escape from the root."""
    if not isinstance(root, (str, Path)):
        raise InvalidRecordError(f"root must be a path, not {type(root).__name__}")
    root_r = Path(root).resolve()
    _relpath(relpath)
    target = (root_r / relpath).resolve()
    if target != root_r and root_r not in target.parents:
        raise SealedCohortError(f"artifact escapes root: {relpath!r}")
    return target


def sha256_of(path: Path) -> str:
    """Streamed SHA-256 hex digest of a file's bytes."""
    d = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            d.update(chunk)
    return d.hexdigest()


def _header(path: Path) -> tuple[str, str] | None:
    """Best-effort ``cohort|outcome|value`` header for scalar recomputes."""
    try:
        text = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    p = (text.splitlines()[0] if text else "").split("|")
    if len(p) < 3:
        return None
    c, o = p[0].strip(), p[1].strip()
    try:
        val = float(p[2].strip())
    except ValueError:
        return None
    bad = not c or not o or " " in c or " " in o or not math.isfinite(val)
    return None if bad or any(ord(x) < 0x20 for x in c + o) else (c, o)


def _binding(path: Path, recompute: Any, f: dict[str, Any]) -> None:
    if not callable(recompute):
        raise InvalidRecordError("recompute must be callable taking the artifact path")
    try:
        res = recompute(path)
    except (
        IndexError,
        KeyError,
        EOFError,
        UnicodeDecodeError,
        struct.error,
        ValueError,
    ) as e:
        raise TruncatedArtifactError(f["outcome_id"]) from e
    cohort = outcome = None
    value: Any = res
    if isinstance(res, Mapping):
        cohort, outcome = res.get("cohort_id"), res.get("outcome_id")
        value = res.get("outcome_value", res.get("value"))
    elif isinstance(res, (tuple, list)):
        if len(res) == 3:
            cohort, outcome, value = res
        elif len(res) == 1:
            value = res[0]
        else:
            raise InvalidRecordError("recompute sequence must be (value,) or triple")
    got = _num(value, "recompute outcome_value")
    if cohort is not None and cohort != f["cohort_id"]:
        raise CrossBindingError(f"artifact cohort {cohort!r} != record cohort")
    if outcome is not None and outcome != f["outcome_id"]:
        raise CrossBindingError(f"artifact outcome {outcome!r} != record outcome")
    if cohort is None and outcome is None:
        h = _header(path)
        if h is not None and h != (f["cohort_id"], f["outcome_id"]):
            raise CrossBindingError(f"artifact binding {h!r} != record binding")
    rec = f["outcome_value"]
    same = (
        rec == got
        if type(rec) is type(got) is int
        else math.isclose(float(rec), float(got), rel_tol=1e-9, abs_tol=1e-12)
    )
    if not same:
        raise CrossBindingError(f"recomputed {got!r} != recorded {rec!r}")


def _verify(f: dict[str, Any], root: Any, recompute: Any) -> bool:
    path = resolve_artifact(root, f["artifact_relpath"])
    if not path.is_file() or path.stat().st_size == 0:
        raise MissingArtifactError(f["artifact_relpath"])
    if not hmac.compare_digest(sha256_of(path), f["provenance_sha256"]):
        raise DigestMismatchError(f["outcome_id"])
    _binding(path, recompute, f)
    return True


def _prior_ids(priors: Any) -> list[Any]:
    if priors is None:
        return []
    seq = [priors] if isinstance(priors, (Mapping, SealedRecord)) else priors
    try:
        it = iter(seq)
    except TypeError as e:
        raise InvalidRecordError("prior_seals must iterate records") from e
    ids: list[Any] = []
    for p in it:
        if isinstance(p, SealedRecord):
            ids.append(p.outcome_id)
        elif isinstance(p, Mapping):
            _acyclic(p, set())
            ids.append(p.get("outcome_id"))
        else:
            raise InvalidRecordError("prior_seals entries must be records")
    return ids


def seal_cohort(
    a: Any, b: Any, recompute: Any = None, *, prior_seals: Any = ()
) -> SealedRecord:
    """Verify then seal. Canonical order: (root, record, recompute).

    No seal history is stored here: duplicates are refused only against the
    ``prior_seals`` the caller passes in.
    """
    rec, root = (
        (a, b)
        if isinstance(a, (Mapping, SealedRecord)) and isinstance(b, (str, Path))
        else (b, a)
    )
    f = _coerce(rec)
    if f["outcome_id"] in _prior_ids(prior_seals):
        raise DuplicateSealError(f["outcome_id"])
    _verify(f, root, recompute)
    return SealedRecord(**f)


def verify_seal(record: Any, root: Any, recompute: Any) -> bool:
    """True only when digest, binding, and recomputed value all match."""
    return _verify(_coerce(record), root, recompute)


verify_digest = verify_seal
