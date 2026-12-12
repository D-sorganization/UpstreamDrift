"""Capture evidence integrity guards (Top-25 Part C #24).

Fail-closed validation of committed capture evidence: 0-byte captures,
empty-file SHA-256 digests, machine-local waiver paths and epoch-zero UTC
fallbacks.  Audit references: th_5bd525af6bbb, panel_ref th_c36e4573bb7a.
"""

from __future__ import annotations

from .errors import (
    CaptureEvidenceIntegrityError,
    CaptureManifestSchemaError,
    EmptyCaptureError,
    EmptyFileDigestError,
    EpochZeroFallbackError,
    MachineLocalWaiverPathError,
    MissingCaptureEpochError,
)
from .schema import (
    SCHEMA_VERSION,
    CaptureArtifactEvidenceV1,
    CaptureTimelineRecordV1,
    EvidenceManifestV1,
    EvidenceWaiverEntryV1,
    TimeBasis,
)
from .validators import (
    EMPTY_FILE_SHA256,
    EMPTY_FILE_SHA256_PREFIX,
    MIN_CAPTURE_EPOCH_UTC,
    TIME_BASES,
    ingest_capture_bytes,
    ingest_capture_file,
    load_evidence_manifest,
    serialize_capture_offsets,
    serialize_offset_to_utc,
    validate_capture_epoch_utc,
    validate_capture_evidence_tree,
    validate_evidence_manifest,
    validate_non_empty_size,
    validate_sha256_digest,
    validate_time_basis,
    validate_waiver_path,
    validate_waiver_registry,
)

__all__ = [
    "EMPTY_FILE_SHA256",
    "EMPTY_FILE_SHA256_PREFIX",
    "MIN_CAPTURE_EPOCH_UTC",
    "SCHEMA_VERSION",
    "TIME_BASES",
    "CaptureArtifactEvidenceV1",
    "CaptureEvidenceIntegrityError",
    "CaptureManifestSchemaError",
    "CaptureTimelineRecordV1",
    "EmptyCaptureError",
    "EmptyFileDigestError",
    "EpochZeroFallbackError",
    "EvidenceManifestV1",
    "EvidenceWaiverEntryV1",
    "MachineLocalWaiverPathError",
    "MissingCaptureEpochError",
    "TimeBasis",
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
