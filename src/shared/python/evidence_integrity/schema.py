"""Frozen capture evidence schema records (Top-25 Part C #24).

Strict ``capture_evidence_v1`` dataclasses.  Every ``__post_init__`` invokes
the Design-by-Contract guards in :mod:`.validators`, so an invalid record
cannot be constructed, let alone serialized.

Audit references: th_5bd525af6bbb, panel_ref th_c36e4573bb7a.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import re
from typing import Any, Literal

from .errors import CaptureManifestSchemaError
from .validators import (
    _format_utc,
    _normalized_epoch_text,
    validate_capture_epoch_utc,
    validate_non_empty_size,
    validate_sha256_digest,
    validate_time_basis,
    validate_waiver_path,
)

__all__ = [
    "SCHEMA_VERSION",
    "CaptureArtifactEvidenceV1",
    "CaptureTimelineRecordV1",
    "EvidenceManifestV1",
    "EvidenceWaiverEntryV1",
    "TimeBasis",
]

SCHEMA_VERSION = "capture_evidence_v1"

TimeBasis = Literal["utc_anchored", "relative_only"]

_WAIVER_ID_RE = re.compile(r"[A-Z0-9_-]{3,64}")

_ARTIFACT_FIELDS = frozenset(
    {
        "schema_version",
        "artifact_relpath",
        "size_bytes",
        "sha256",
        "time_basis",
        "capture_epoch_utc",
    }
)
_ARTIFACT_REQUIRED = frozenset(
    {"artifact_relpath", "size_bytes", "sha256", "time_basis"}
)
_WAIVER_FIELDS = frozenset({"waiver_id", "target_path", "reason", "tracking_issue"})
_MANIFEST_FIELDS = frozenset({"schema_version", "artifacts", "waivers"})


def _require_mapping(value: object, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise CaptureManifestSchemaError(
            f"{field}: expected a JSON object, got {type(value).__name__}"
        )
    return value


def _reject_unknown_fields(
    data: Mapping[str, Any], allowed: frozenset[str], field: str
) -> None:
    unknown = sorted(str(key) for key in data if key not in allowed)
    if unknown:
        raise CaptureManifestSchemaError(
            f"{field}: unknown fields: {', '.join(unknown)}"
        )


def _require_fields(
    data: Mapping[str, Any], required: frozenset[str], field: str
) -> None:
    missing = sorted(required - set(data))
    if missing:
        raise CaptureManifestSchemaError(
            f"{field}: missing required fields: {', '.join(missing)}"
        )


@dataclass(frozen=True)
class CaptureArtifactEvidenceV1:
    """One committed capture artifact and its digest (EVID-01/02/03/04)."""

    artifact_relpath: str
    size_bytes: int
    sha256: str
    time_basis: TimeBasis
    capture_epoch_utc: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise CaptureManifestSchemaError(
                f"schema_version: expected {SCHEMA_VERSION!r}, "
                f"got {self.schema_version!r}"
            )
        validate_non_empty_size(self.size_bytes)
        validate_sha256_digest(self.sha256)
        validate_waiver_path(self.artifact_relpath, field="artifact_relpath")
        basis = validate_time_basis(self.time_basis)
        object.__setattr__(self, "time_basis", basis)
        object.__setattr__(
            self,
            "capture_epoch_utc",
            _normalized_epoch_text(self.capture_epoch_utc, basis),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return this artifact record as a JSON-ready mapping."""
        return {
            "schema_version": self.schema_version,
            "artifact_relpath": self.artifact_relpath,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "time_basis": self.time_basis,
            "capture_epoch_utc": self.capture_epoch_utc,
        }


@dataclass(frozen=True)
class EvidenceWaiverEntryV1:
    """One scoped, tracked waiver entry (EVID-03)."""

    waiver_id: str
    target_path: str
    reason: str
    tracking_issue: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.waiver_id, str)
            or _WAIVER_ID_RE.fullmatch(self.waiver_id) is None
        ):
            raise CaptureManifestSchemaError(
                f"waiver_id: expected slug [A-Z0-9_-]{{3,64}}, got {self.waiver_id!r}"
            )
        validate_waiver_path(self.target_path)
        if not isinstance(self.reason, str) or len(self.reason.strip()) < 12:
            raise CaptureManifestSchemaError(
                "reason: expected at least 12 non-space characters of justification"
            )
        if not isinstance(self.tracking_issue, str) or not self.tracking_issue.strip():
            raise CaptureManifestSchemaError(
                "tracking_issue: expected a non-empty issue or panel reference"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return this waiver entry as a JSON-ready mapping."""
        return {
            "waiver_id": self.waiver_id,
            "target_path": self.target_path,
            "reason": self.reason,
            "tracking_issue": self.tracking_issue,
        }


@dataclass(frozen=True)
class CaptureTimelineRecordV1:
    """Relative offsets, with UTC timestamps only when a real epoch exists."""

    time_basis: TimeBasis
    capture_epoch_utc: str | None
    relative_offsets_s: tuple[float, ...]
    timestamps_utc: tuple[str, ...] | None

    def __post_init__(self) -> None:
        basis = validate_time_basis(self.time_basis)
        offsets = tuple(self.relative_offsets_s)
        object.__setattr__(self, "time_basis", basis)
        object.__setattr__(self, "relative_offsets_s", offsets)
        if basis == "relative_only":
            if self.capture_epoch_utc is not None or self.timestamps_utc is not None:
                raise CaptureManifestSchemaError(
                    "timeline: relative_only records must carry no UTC epoch "
                    "and no UTC timestamps"
                )
            return
        if self.capture_epoch_utc is None or self.timestamps_utc is None:
            raise CaptureManifestSchemaError(
                "timeline: utc_anchored records require a capture epoch "
                "and UTC timestamps"
            )
        epoch_utc = validate_capture_epoch_utc(self.capture_epoch_utc)
        object.__setattr__(self, "capture_epoch_utc", _format_utc(epoch_utc))
        timestamps = tuple(self.timestamps_utc)
        if len(timestamps) != len(offsets):
            raise CaptureManifestSchemaError(
                "timeline: timestamps_utc length must match relative_offsets_s"
            )
        object.__setattr__(self, "timestamps_utc", timestamps)

    def to_dict(self) -> dict[str, Any]:
        """Return this timeline record as a JSON-ready mapping."""
        return {
            "time_basis": self.time_basis,
            "capture_epoch_utc": self.capture_epoch_utc,
            "relative_offsets_s": list(self.relative_offsets_s),
            "timestamps_utc": (
                None if self.timestamps_utc is None else list(self.timestamps_utc)
            ),
        }


def _artifact_from_mapping(index: int, value: object) -> CaptureArtifactEvidenceV1:
    field = f"manifest.artifacts[{index}]"
    data = _require_mapping(value, field)
    _reject_unknown_fields(data, _ARTIFACT_FIELDS, field)
    _require_fields(data, _ARTIFACT_REQUIRED, field)
    return CaptureArtifactEvidenceV1(
        artifact_relpath=data["artifact_relpath"],
        size_bytes=data["size_bytes"],
        sha256=data["sha256"],
        time_basis=data["time_basis"],
        capture_epoch_utc=data.get("capture_epoch_utc"),
        schema_version=data.get("schema_version", SCHEMA_VERSION),
    )


def _waiver_from_mapping(index: int, value: object) -> EvidenceWaiverEntryV1:
    field = f"manifest.waivers[{index}]"
    data = _require_mapping(value, field)
    _reject_unknown_fields(data, _WAIVER_FIELDS, field)
    _require_fields(data, _WAIVER_FIELDS, field)
    return EvidenceWaiverEntryV1(
        waiver_id=data["waiver_id"],
        target_path=data["target_path"],
        reason=data["reason"],
        tracking_issue=data["tracking_issue"],
    )


@dataclass(frozen=True)
class EvidenceManifestV1:
    """The committed capture evidence manifest (``capture_evidence_v1``)."""

    artifacts: tuple[CaptureArtifactEvidenceV1, ...] = ()
    waivers: tuple[EvidenceWaiverEntryV1, ...] = ()
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise CaptureManifestSchemaError(
                f"schema_version: expected {SCHEMA_VERSION!r}, "
                f"got {self.schema_version!r}"
            )
        artifacts = tuple(self.artifacts)
        waivers = tuple(self.waivers)
        for index, artifact in enumerate(artifacts):
            if not isinstance(artifact, CaptureArtifactEvidenceV1):
                raise CaptureManifestSchemaError(
                    f"artifacts[{index}]: expected CaptureArtifactEvidenceV1, "
                    f"got {type(artifact).__name__}"
                )
        for index, waiver in enumerate(waivers):
            if not isinstance(waiver, EvidenceWaiverEntryV1):
                raise CaptureManifestSchemaError(
                    f"waivers[{index}]: expected EvidenceWaiverEntryV1, "
                    f"got {type(waiver).__name__}"
                )
        object.__setattr__(self, "artifacts", artifacts)
        object.__setattr__(self, "waivers", waivers)

    @classmethod
    def from_dict(cls, payload: object) -> EvidenceManifestV1:
        """Parse and validate a manifest mapping into a frozen record."""
        data = _require_mapping(payload, "manifest")
        _reject_unknown_fields(data, _MANIFEST_FIELDS, "manifest")
        if data.get("schema_version") != SCHEMA_VERSION:
            raise CaptureManifestSchemaError(
                "manifest.schema_version: expected "
                f"{SCHEMA_VERSION!r}, got {data.get('schema_version')!r}"
            )
        raw_artifacts = data.get("artifacts", [])
        raw_waivers = data.get("waivers", [])
        if not isinstance(raw_artifacts, list):
            raise CaptureManifestSchemaError(
                "manifest.artifacts: expected a JSON array"
            )
        if not isinstance(raw_waivers, list):
            raise CaptureManifestSchemaError("manifest.waivers: expected a JSON array")
        return cls(
            artifacts=tuple(
                _artifact_from_mapping(index, entry)
                for index, entry in enumerate(raw_artifacts)
            ),
            waivers=tuple(
                _waiver_from_mapping(index, entry)
                for index, entry in enumerate(raw_waivers)
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return this manifest as a JSON-ready mapping."""
        return {
            "schema_version": self.schema_version,
            "artifacts": [artifact.to_dict() for artifact in self.artifacts],
            "waivers": [waiver.to_dict() for waiver in self.waivers],
        }
