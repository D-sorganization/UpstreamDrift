"""Design-by-Contract guards for capture evidence integrity (Top-25 Part C #24).

Stateless ``require`` style validators for non-empty capture bytes, non-empty
SHA-256 digests, repository-relative waiver paths and explicit capture epochs.
Every guard raises a typed :class:`CaptureEvidenceIntegrityError` subclass and
never clamps, imputes or silently passes.

Audit references: th_5bd525af6bbb, panel_ref th_c36e4573bb7a.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Literal

from .errors import (
    CaptureEvidenceIntegrityError,
    CaptureManifestSchemaError,
    EmptyCaptureError,
    EmptyFileDigestError,
    EpochZeroFallbackError,
    MachineLocalWaiverPathError,
    MissingCaptureEpochError,
)

if TYPE_CHECKING:
    from .schema import (
        CaptureArtifactEvidenceV1,
        CaptureTimelineRecordV1,
        EvidenceManifestV1,
    )

__all__ = [
    "EMPTY_FILE_SHA256",
    "EMPTY_FILE_SHA256_PREFIX",
    "MIN_CAPTURE_EPOCH_UTC",
    "TIME_BASES",
    "ingest_capture_bytes",
    "ingest_capture_file",
    "load_evidence_manifest",
    "serialize_capture_offsets",
    "serialize_offset_to_utc",
    "validate_capture_epoch_utc",
    "validate_capture_evidence_tree",
    "validate_evidence_manifest",
    "validate_non_empty_size",
    "validate_sha256_digest",
    "validate_time_basis",
    "validate_waiver_path",
    "validate_waiver_registry",
]

#: SHA-256 of the empty byte string: never valid capture evidence.
EMPTY_FILE_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

#: Truncated prefix of :data:`EMPTY_FILE_SHA256` for short-digest slots.
EMPTY_FILE_SHA256_PREFIX = "e3b0c442"

#: Earliest plausible capture epoch; anything below is a 1970-style fallback.
MIN_CAPTURE_EPOCH_UTC = datetime(2000, 1, 1, tzinfo=timezone.utc)

TIME_BASES: tuple[str, ...] = ("utc_anchored", "relative_only")

TimeBasis = Literal["utc_anchored", "relative_only"]

_FULL_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_PREFIX_SHA256_RE = re.compile(r"[0-9a-f]{7,64}")
_REPO_RELATIVE_PATH_RE = re.compile(r"[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*")
_DRIVE_PREFIX_RE = re.compile(r"[A-Za-z]:[\\/]")
_TIMEZONE_SUFFIX_RE = re.compile(r"(?:Z|[+-]\d{2}:\d{2})$")

_CAPTURE_EVIDENCE_DIR = "evidence/capture_evidence"


def _field(field: str) -> str:
    return f"{field}: " if field else ""


def validate_non_empty_size(size_bytes: object, *, field: str = "size_bytes") -> int:
    """Require a non-boolean integer byte count of at least one byte (EVID-01)."""
    if isinstance(size_bytes, bool):
        raise EmptyCaptureError(
            f"{_field(field)}boolean {size_bytes!r} is not a valid byte count"
        )
    if not isinstance(size_bytes, int):
        raise CaptureManifestSchemaError(
            f"{_field(field)}expected an integer byte count, "
            f"got {type(size_bytes).__name__}"
        )
    if size_bytes <= 0:
        raise EmptyCaptureError(
            f"{_field(field)}capture must be at least 1 byte, got {size_bytes}"
        )
    return size_bytes


def validate_sha256_digest(
    digest: object, *, allow_prefix: bool = False, field: str = "sha256"
) -> str:
    """Require canonical lowercase hex and reject the empty-file digest (EVID-02)."""
    if not isinstance(digest, str):
        raise CaptureManifestSchemaError(
            f"{_field(field)}expected a hex string, got {type(digest).__name__}"
        )
    if digest.lower().startswith(EMPTY_FILE_SHA256_PREFIX):
        raise EmptyFileDigestError(
            f"{_field(field)}empty-file SHA-256 digest {digest!r} "
            "is not valid capture evidence"
        )
    pattern = _PREFIX_SHA256_RE if allow_prefix else _FULL_SHA256_RE
    if pattern.fullmatch(digest) is None:
        kind = "short lowercase hex" if allow_prefix else "lowercase 64-hex SHA-256"
        raise CaptureManifestSchemaError(
            f"{_field(field)}expected {kind}, got {digest!r}"
        )
    return digest


def validate_waiver_path(path: object, *, field: str = "target_path") -> str:
    """Require a canonical repository-relative POSIX path (EVID-03)."""
    prefix = _field(field)
    if not isinstance(path, str):
        raise MachineLocalWaiverPathError(
            f"{prefix}expected a string path, got {type(path).__name__}"
        )
    if not path.strip():
        raise MachineLocalWaiverPathError(f"{prefix}path is empty or whitespace-only")
    if "\x00" in path:
        raise MachineLocalWaiverPathError(f"{prefix}path contains a NUL byte")
    if "\\" in path:
        raise MachineLocalWaiverPathError(
            f"{prefix}backslash separators are machine-local: {path!r}"
        )
    if _DRIVE_PREFIX_RE.match(path):
        raise MachineLocalWaiverPathError(
            f"{prefix}Windows drive path is machine-local: {path!r}"
        )
    if path.startswith("/"):
        raise MachineLocalWaiverPathError(
            f"{prefix}absolute path is machine-local: {path!r}"
        )
    if path.startswith("~"):
        raise MachineLocalWaiverPathError(
            f"{prefix}home-relative path is machine-local: {path!r}"
        )
    if "%" in path or "$" in path:
        raise MachineLocalWaiverPathError(
            f"{prefix}environment token is machine-local: {path!r}"
        )
    if "://" in path:
        raise MachineLocalWaiverPathError(
            f"{prefix}URI scheme is not a repository path: {path!r}"
        )
    if any(segment in (".", "..") for segment in path.split("/")):
        raise MachineLocalWaiverPathError(
            f"{prefix}traversal or relative segment is not allowed: {path!r}"
        )
    if _REPO_RELATIVE_PATH_RE.fullmatch(path) is None:
        raise MachineLocalWaiverPathError(
            f"{prefix}not a canonical repository-relative POSIX path: {path!r}"
        )
    return path


def validate_time_basis(value: object) -> TimeBasis:
    """Require one of the two declared time bases."""
    if value == "utc_anchored":
        return "utc_anchored"
    if value == "relative_only":
        return "relative_only"
    raise CaptureManifestSchemaError(
        f"time_basis: expected one of {TIME_BASES}, got {value!r}"
    )


def _parse_capture_epoch(value: object) -> datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise MissingCaptureEpochError(
                "capture_epoch_utc: naive datetime has no timezone"
            )
        return value.astimezone(timezone.utc)
    if not isinstance(value, str):
        raise MissingCaptureEpochError(
            "capture_epoch_utc: expected an RFC 3339 string or aware datetime, "
            f"got {type(value).__name__}"
        )
    text = value.strip()
    if not text:
        raise MissingCaptureEpochError("capture_epoch_utc: epoch is empty")
    if _TIMEZONE_SUFFIX_RE.search(text) is None:
        raise MissingCaptureEpochError(
            f"capture_epoch_utc: {value!r} has no explicit timezone designator"
        )
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise MissingCaptureEpochError(
            f"capture_epoch_utc: {value!r} is not a valid RFC 3339 timestamp"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise MissingCaptureEpochError(
            f"capture_epoch_utc: {value!r} parsed without a timezone"
        )
    return parsed.astimezone(timezone.utc)


def validate_capture_epoch_utc(value: object) -> datetime:
    """Require an explicit, timezone-aware epoch at or above the 2000 floor (EVID-04)."""
    epoch_utc = _parse_capture_epoch(value)
    if epoch_utc < MIN_CAPTURE_EPOCH_UTC:
        raise EpochZeroFallbackError(
            "capture_epoch_utc: "
            f"{epoch_utc.isoformat()} is below the capture floor "
            f"{MIN_CAPTURE_EPOCH_UTC.isoformat()}"
        )
    return epoch_utc


def _format_utc(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _validate_offset(offset_s: object, *, field: str = "relative_offset_s") -> float:
    if isinstance(offset_s, bool) or not isinstance(offset_s, (int, float)):
        raise CaptureManifestSchemaError(
            f"{_field(field)}expected a finite non-negative number, "
            f"got {type(offset_s).__name__}"
        )
    try:
        value = float(offset_s)
    except (OverflowError, ValueError) as exc:
        raise CaptureManifestSchemaError(
            f"{_field(field)}is not representable as a float: {offset_s!r}"
        ) from exc
    if not math.isfinite(value):
        raise CaptureManifestSchemaError(
            f"{_field(field)}must be finite, got {value!r}"
        )
    if value < 0.0:
        raise CaptureManifestSchemaError(
            f"{_field(field)}must be non-negative, got {value!r}"
        )
    return value


def serialize_offset_to_utc(capture_epoch: object, offset_s: object) -> str:
    """Serialize one relative offset as canonical RFC 3339 UTC (EVID-04)."""
    epoch_utc = validate_capture_epoch_utc(capture_epoch)
    offset = _validate_offset(offset_s)
    try:
        moment = epoch_utc + timedelta(seconds=offset)
    except OverflowError as exc:
        raise CaptureManifestSchemaError(
            f"relative_offset_s: offset {offset!r} overflows the capture epoch"
        ) from exc
    formatted = _format_utc(moment)
    if formatted.startswith("1970-01-01T"):
        raise EpochZeroFallbackError(
            f"serialized timestamp {formatted!r} fell back to the Unix epoch"
        )
    return formatted


def _normalized_epoch_text(
    capture_epoch_utc: object, time_basis: TimeBasis
) -> str | None:
    if time_basis == "relative_only":
        if capture_epoch_utc is not None:
            raise CaptureManifestSchemaError(
                "capture_epoch_utc: must be None when time_basis is 'relative_only'"
            )
        return None
    return _format_utc(validate_capture_epoch_utc(capture_epoch_utc))


def serialize_capture_offsets(
    offsets_s: Sequence[object],
    *,
    time_basis: object,
    capture_epoch_utc: object = None,
) -> CaptureTimelineRecordV1:
    """Serialize a capture timeline without ever fabricating a 1970 timestamp."""
    from .schema import CaptureTimelineRecordV1

    basis = validate_time_basis(time_basis)
    if isinstance(offsets_s, (str, bytes)) or not isinstance(offsets_s, Sequence):
        raise CaptureManifestSchemaError(
            "offsets_s: expected a sequence of relative offsets"
        )
    offsets = tuple(_validate_offset(offset) for offset in offsets_s)
    epoch_text = _normalized_epoch_text(capture_epoch_utc, basis)
    if basis == "relative_only":
        return CaptureTimelineRecordV1(
            time_basis=basis,
            capture_epoch_utc=None,
            relative_offsets_s=offsets,
            timestamps_utc=None,
        )
    if epoch_text is None:  # pragma: no cover - guarded by _normalized_epoch_text
        raise MissingCaptureEpochError("capture_epoch_utc: epoch is required")
    timestamps = tuple(
        serialize_offset_to_utc(epoch_text, offset) for offset in offsets
    )
    return CaptureTimelineRecordV1(
        time_basis=basis,
        capture_epoch_utc=epoch_text,
        relative_offsets_s=offsets,
        timestamps_utc=timestamps,
    )


def ingest_capture_bytes(
    payload: object,
    *,
    artifact_relpath: object,
    time_basis: object,
    capture_epoch_utc: object = None,
) -> CaptureArtifactEvidenceV1:
    """Hash a non-empty in-memory capture into a validated evidence record."""
    from .schema import CaptureArtifactEvidenceV1

    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise CaptureManifestSchemaError(
            f"payload: expected bytes, got {type(payload).__name__}"
        )
    data = bytes(payload)
    if not data:
        raise EmptyCaptureError("payload: capture is 0 bytes and cannot be evidence")
    relpath = validate_waiver_path(artifact_relpath, field="artifact_relpath")
    basis = validate_time_basis(time_basis)
    epoch_text = _normalized_epoch_text(capture_epoch_utc, basis)
    digest = hashlib.sha256(data).hexdigest()
    validate_sha256_digest(digest)
    return CaptureArtifactEvidenceV1(
        artifact_relpath=relpath,
        size_bytes=len(data),
        sha256=digest,
        time_basis=basis,
        capture_epoch_utc=epoch_text,
    )


def ingest_capture_file(
    path: Path | str,
    *,
    repo_root: Path | str,
    time_basis: object,
    capture_epoch_utc: object = None,
) -> CaptureArtifactEvidenceV1:
    """Hash a non-empty capture file, insisting it lives inside ``repo_root``."""
    artifact = Path(path)
    if not artifact.is_file():
        raise CaptureManifestSchemaError(
            f"{artifact}: capture artifact is missing or not a file"
        )
    if artifact.stat().st_size <= 0:
        raise EmptyCaptureError(f"{artifact}: capture artifact is 0 bytes")
    try:
        relpath = artifact.resolve().relative_to(Path(repo_root).resolve()).as_posix()
    except ValueError as exc:
        raise MachineLocalWaiverPathError(
            f"{artifact}: capture artifact is outside {Path(repo_root).resolve()}"
        ) from exc
    return ingest_capture_bytes(
        artifact.read_bytes(),
        artifact_relpath=relpath,
        time_basis=time_basis,
        capture_epoch_utc=capture_epoch_utc,
    )


def validate_evidence_manifest(
    manifest: EvidenceManifestV1,
    *,
    repo_root: Path | str,
    verify_files: bool = False,
) -> None:
    """Re-check every artifact and waiver entry, optionally against the worktree."""
    root = Path(repo_root).resolve()
    for index, artifact in enumerate(manifest.artifacts):
        prefix = f"artifacts[{index}]"
        validate_non_empty_size(artifact.size_bytes, field=f"{prefix}.size_bytes")
        validate_sha256_digest(artifact.sha256, field=f"{prefix}.sha256")
        relpath = validate_waiver_path(
            artifact.artifact_relpath, field=f"{prefix}.artifact_relpath"
        )
        target = (root / relpath).resolve()
        if not target.is_relative_to(root):
            raise MachineLocalWaiverPathError(
                f"{prefix}.artifact_relpath: resolves outside {root}"
            )
        if verify_files and not target.is_file():
            raise EmptyCaptureError(
                f"{prefix}.artifact_relpath: declared artifact {relpath!r} "
                "is missing on disk or is not a regular file"
            )
        if verify_files:
            actual = target.stat().st_size
            if actual <= 0 or actual != artifact.size_bytes:
                raise EmptyCaptureError(
                    f"{prefix}.artifact_relpath: on-disk size {actual} "
                    f"does not match declared {artifact.size_bytes}"
                )
    for index, waiver in enumerate(manifest.waivers):
        prefix = f"waivers[{index}]"
        relpath = validate_waiver_path(
            waiver.target_path, field=f"{prefix}.target_path"
        )
        if not (root / relpath).resolve().is_relative_to(root):
            raise MachineLocalWaiverPathError(
                f"{prefix}.target_path: resolves outside {root}"
            )


def _reject_json_constant(token: str) -> Any:
    raise CaptureManifestSchemaError(
        f"manifest: non-finite JSON constant {token!r} is not allowed"
    )


def load_evidence_manifest(path: Path | str) -> EvidenceManifestV1:
    """Parse one committed manifest strictly (no NaN/Infinity, no extra fields)."""
    from .schema import EvidenceManifestV1

    manifest_path = Path(path)
    try:
        text = manifest_path.read_text(encoding="utf-8")
        payload = json.loads(text, parse_constant=_reject_json_constant)
    except (OSError, json.JSONDecodeError) as exc:
        raise CaptureManifestSchemaError(
            f"{manifest_path}: unreadable or malformed manifest: {exc}"
        ) from exc
    return EvidenceManifestV1.from_dict(payload)


def validate_capture_evidence_tree(
    repo_root: Path | str,
    *,
    manifest_dir: str = _CAPTURE_EVIDENCE_DIR,
) -> list[str]:
    """Fail-closed scan of committed capture evidence manifests.

    Returns one message per invalid manifest; an empty list means every
    manifest parsed, matched its invariants and matched the on-disk artifacts.
    """
    root = Path(repo_root)
    base = root / manifest_dir
    if not base.is_dir():
        return []
    failures: list[str] = []
    for manifest_path in sorted(base.rglob("*.json")):
        try:
            rel = manifest_path.relative_to(root).as_posix()
        except ValueError:  # pragma: no cover - rglob stays under root
            rel = manifest_path.as_posix()
        try:
            manifest = load_evidence_manifest(manifest_path)
            validate_evidence_manifest(manifest, repo_root=root, verify_files=True)
        except CaptureEvidenceIntegrityError as exc:
            failures.append(f"{rel}: {type(exc).__name__}: {exc}")
    return failures


def validate_waiver_registry(path: Path | str) -> list[str]:
    """Fail-closed check of every path stored in a committed waiver registry.

    Returns one message per machine-local or unanchored path; an empty list
    means every declared ``path`` is a canonical repository-relative POSIX path.
    """
    registry_path = Path(path)
    if not registry_path.is_file():
        return []
    try:
        text = registry_path.read_text(encoding="utf-8")
        payload = json.loads(text, parse_constant=_reject_json_constant)
    except (OSError, json.JSONDecodeError) as exc:
        raise CaptureManifestSchemaError(
            f"{registry_path}: unreadable or malformed waiver registry: {exc}"
        ) from exc
    if not isinstance(payload, Mapping):
        raise CaptureManifestSchemaError(f"{registry_path}: expected a JSON object")
    entries = payload.get("waivers", [])
    if not isinstance(entries, list):
        raise CaptureManifestSchemaError(
            f"{registry_path}.waivers: expected a JSON array"
        )
    failures: list[str] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise CaptureManifestSchemaError(
                f"{registry_path}.waivers[{index}]: expected a JSON object"
            )
        if "path" not in entry:
            # A path-less entry is only the declared blanket form: it must
            # name the rule it waives. Anything else is malformed, not scoped.
            rule = entry.get("rule")
            if not isinstance(rule, str) or not rule.strip():
                raise CaptureManifestSchemaError(
                    f"{registry_path}.waivers[{index}]: entry declares neither "
                    "a 'path' nor a blanket 'rule' waiver scope"
                )
            continue
        target = entry.get("path")
        if not isinstance(target, str):
            raise CaptureManifestSchemaError(
                f"{registry_path}.waivers[{index}].path: expected a string "
                f"repository-relative path, got {target!r}"
            )
        location = f"{registry_path.name}.waivers[{index}].path"
        try:
            validate_waiver_path(target, field=location)
        except MachineLocalWaiverPathError as exc:
            failures.append(f"{location}: {type(exc).__name__}: {exc}")
    return failures
