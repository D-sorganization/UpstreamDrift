"""Failing-first TDD suite for UpstreamDrift Top-25 Part C #24.

Capture evidence integrity: 0-byte captures, empty-file SHA-256 digests,
machine-local waiver paths and epoch-zero UTC fallbacks.

Audit references: th_5bd525af6bbb, panel_ref th_c36e4573bb7a.
Runs strictly offline using synthetic micro-fixtures only.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.shared.python.evidence_integrity.errors import (
    CaptureEvidenceIntegrityError,
    CaptureManifestSchemaError,
    EmptyCaptureError,
    EmptyFileDigestError,
    EpochZeroFallbackError,
    MachineLocalWaiverPathError,
    MissingCaptureEpochError,
)
from src.shared.python.evidence_integrity.schema import (
    CaptureArtifactEvidenceV1,
    EvidenceManifestV1,
    EvidenceWaiverEntryV1,
)
from src.shared.python.evidence_integrity.validators import (
    EMPTY_FILE_SHA256,
    EMPTY_FILE_SHA256_PREFIX,
    ingest_capture_bytes,
    ingest_capture_file,
    serialize_capture_offsets,
    serialize_offset_to_utc,
    validate_capture_evidence_tree,
    validate_evidence_manifest,
    validate_sha256_digest,
    validate_waiver_path,
    validate_waiver_registry,
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Class 0: Strict manifest schema (EVID-00)
# ---------------------------------------------------------------------------


def test_c24_t00_manifest_schema_forbids_unknown_fields() -> None:
    with pytest.raises(CaptureManifestSchemaError):
        EvidenceManifestV1.from_dict(
            {
                "schema_version": "capture_evidence_v1",
                "artifacts": [],
                "waivers": [],
                "extra": 1,
            }
        )


def test_c24_t00_manifest_schema_rejects_non_finite_numeric_slot() -> None:
    with pytest.raises(CaptureManifestSchemaError):
        EvidenceManifestV1.from_dict(
            {
                "schema_version": "capture_evidence_v1",
                "artifacts": [
                    {
                        "artifact_relpath": "evidence/captures/a.bin",
                        "size_bytes": float("nan"),
                        "sha256": hashlib.sha256(b"x").hexdigest(),
                        "time_basis": "relative_only",
                        "capture_epoch_utc": None,
                    }
                ],
                "waivers": [],
            }
        )


# ---------------------------------------------------------------------------
# Class 1: 0-Byte Capture Rejection (EVID-01)
# ---------------------------------------------------------------------------


def test_c24_t01_rejects_zero_byte_in_memory_capture() -> None:
    with pytest.raises(EmptyCaptureError):
        ingest_capture_bytes(
            b"",
            artifact_relpath="evidence/captures/empty_clip.mp4",
            time_basis="relative_only",
            capture_epoch_utc=None,
        )


def test_c24_t01_rejects_zero_byte_on_disk_file(tmp_path: Path) -> None:
    empty_file = tmp_path / "evidence" / "captures" / "zero_video.mp4"
    empty_file.parent.mkdir(parents=True, exist_ok=True)
    empty_file.write_bytes(b"")

    with pytest.raises(EmptyCaptureError):
        ingest_capture_file(
            empty_file,
            repo_root=tmp_path,
            time_basis="relative_only",
            capture_epoch_utc=None,
        )


@pytest.mark.parametrize("bad_size", [0, -1, -1024, False, True])
def test_c24_t01_rejects_zero_negative_or_bool_size_bytes(bad_size: object) -> None:
    valid_digest = hashlib.sha256(b"non-empty-capture-frame").hexdigest()
    with pytest.raises((EmptyCaptureError, CaptureManifestSchemaError)):
        CaptureArtifactEvidenceV1(
            artifact_relpath="evidence/captures/frame_001.bin",
            size_bytes=bad_size,  # type: ignore[arg-type]
            sha256=valid_digest,
            time_basis="relative_only",
            capture_epoch_utc=None,
        )


def test_c24_t01_manifest_verification_rejects_on_disk_size_mismatch(
    tmp_path: Path,
) -> None:
    payload = b"synthetic-mocap-bytes"
    artifact = tmp_path / "evidence" / "captures" / "clip_01.bin"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_bytes(b"")  # Truncated to 0 bytes on disk

    entry = CaptureArtifactEvidenceV1(
        artifact_relpath="evidence/captures/clip_01.bin",
        size_bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        time_basis="relative_only",
        capture_epoch_utc=None,
    )
    manifest = EvidenceManifestV1(artifacts=(entry,), waivers=())
    with pytest.raises(EmptyCaptureError):
        validate_evidence_manifest(manifest, repo_root=tmp_path, verify_files=True)


# ---------------------------------------------------------------------------
# Class 2: Empty-File SHA-256 Digest Rejection (EVID-02)
# ---------------------------------------------------------------------------


def test_c24_t02_empty_sha256_constant_matches_hashlib() -> None:
    assert hashlib.sha256(b"").hexdigest() == EMPTY_FILE_SHA256
    assert EMPTY_FILE_SHA256.startswith(EMPTY_FILE_SHA256_PREFIX)


@pytest.mark.parametrize(
    "bad_digest",
    [
        EMPTY_FILE_SHA256,
        EMPTY_FILE_SHA256.upper(),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "e3b0c442",
        "E3B0C442",
        "e3b0c44298fc",
    ],
)
def test_c24_t02_rejects_empty_file_sha256_full_and_prefix(bad_digest: str) -> None:
    with pytest.raises(EmptyFileDigestError):
        validate_sha256_digest(bad_digest, allow_prefix=True)


def test_c24_t02_manifest_rejects_empty_digest_even_with_nonzero_size() -> None:
    """Forged size_bytes > 0 paired with empty-file SHA-256 must still fail closed."""
    with pytest.raises(EmptyFileDigestError):
        CaptureArtifactEvidenceV1(
            artifact_relpath="evidence/captures/forged_size.bin",
            size_bytes=4096,
            sha256=EMPTY_FILE_SHA256,
            time_basis="relative_only",
            capture_epoch_utc=None,
        )


def test_c24_t02_accepts_valid_non_empty_capture_and_digest(tmp_path: Path) -> None:
    payload = b"valid-synthetic-capture-payload-v1"
    artifact = tmp_path / "evidence" / "captures" / "valid_clip.bin"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_bytes(payload)

    record = ingest_capture_file(
        artifact,
        repo_root=tmp_path,
        time_basis="utc_anchored",
        capture_epoch_utc="2026-05-01T14:30:00Z",
    )
    assert record.size_bytes == len(payload)
    assert record.sha256 == hashlib.sha256(payload).hexdigest()
    assert record.sha256 != EMPTY_FILE_SHA256


# ---------------------------------------------------------------------------
# Class 3: Machine-Local Waiver Path Rejection (EVID-03)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_path",
    [
        # Windows absolute, user-home, UNC, env tokens, backslashes
        r"C:\Users\dev_user\Documents\UpstreamDrift\capture.mp4",
        r"c:\users\dev_user\waiver.json",
        "D:/local_captures/swing_01.mp4",
        r"\\fileserver\biomechanics\raw\swing_01.c3d",
        r"%USERPROFILE%\captures\clip.mp4",
        r"%LOCALAPPDATA%\Temp\capture.bin",
        r"evidence\captures\backslash_path.json",
        # POSIX absolute, user-home, tilde, env tokens
        "/Users/dev_user/captures/swing_01.mp4",
        "/home/dev_user/datasets/clip.mp4",
        "/root/evidence/clip.mp4",
        "/tmp/scratch_capture.bin",
        "/Volumes/ExternalSSD/mocap/clip.mp4",
        "~/captures/swing_01.mp4",
        "~dev_user/captures/swing_01.mp4",
        "$HOME/captures/swing_01.mp4",
        "${HOME}/captures/swing_01.mp4",
        # Local & remote URI schemes
        "file:///C:/Users/dev_user/captures/clip.mp4",
        "file:///Users/dev_user/captures/clip.mp4",
        "FILE://localhost/home/dev_user/clip.mp4",
        "https://example.invalid/evidence/clip.mp4",
        "s3://restricted-bucket/clip.mp4",
        # Traversal, unanchored, empty, blanket globs
        "../outside_repo/clip.mp4",
        "evidence/captures/../../secret.json",
        "./evidence/captures/clip.mp4",
        "",
        "   ",
        "*",
        "**",
        "evidence/captures/*",
        "evidence/captures/null\x00byte.json",
    ],
)
def test_c24_t03_rejects_machine_local_and_unanchored_waiver_paths(
    bad_path: str,
) -> None:
    with pytest.raises(MachineLocalWaiverPathError):
        validate_waiver_path(bad_path)

    with pytest.raises(MachineLocalWaiverPathError):
        EvidenceWaiverEntryV1(
            waiver_id="WVR-001",
            target_path=bad_path,
            reason="Synthetic negative test for machine-local path rejection",
            tracking_issue="th_5bd525af6bbb",
        )


@pytest.mark.parametrize(
    "good_path",
    [
        "evidence/captures/session_01/summary.json",
        "tests/fixtures/motion_datasets/golden_swing_7iron_v1.json",
        "config/evidence/manifest_v1.json",
    ],
)
def test_c24_t03_accepts_canonical_repo_relative_posix_waiver_paths(
    good_path: str,
) -> None:
    assert validate_waiver_path(good_path) == good_path
    waiver = EvidenceWaiverEntryV1(
        waiver_id="WVR-100",
        target_path=good_path,
        reason="Scoped repo-relative synthetic fixture waiver",
        tracking_issue="th_c36e4573bb7a",
    )
    assert waiver.target_path == good_path


def test_c24_t03_waiver_registry_rejects_machine_local_paths(tmp_path: Path) -> None:
    registry = tmp_path / "waivers.json"
    registry.write_text(
        json.dumps({"waivers": [{"id": "w1", "path": r"C:\Users\dev\clip.mp4"}]}),
        encoding="utf-8",
    )
    failures = validate_waiver_registry(registry)
    assert failures
    assert "MachineLocalWaiverPathError" in failures[0]

    registry.write_text(
        json.dumps({"waivers": [{"id": "w2", "path": "evidence/captures/ok.bin"}]}),
        encoding="utf-8",
    )
    assert validate_waiver_registry(registry) == []


# ---------------------------------------------------------------------------
# Class 4: Explicit Capture Epoch & Relative-Offset UTC Serialization (EVID-04)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_epoch",
    [
        None,
        "",
        "   ",
        datetime(2026, 5, 1, 14, 30, 0),  # naive datetime (tzinfo=None)
        "2026-05-01T14:30:00",  # naive ISO-8601 string (no Z or +/-HH:MM)
        "not-a-timestamp",
    ],
)
def test_c24_t04_rejects_missing_or_naive_capture_epoch(bad_epoch: object) -> None:
    with pytest.raises(MissingCaptureEpochError):
        serialize_offset_to_utc(bad_epoch, 0.25)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "epoch_zero_like",
    [
        "1970-01-01T00:00:00Z",
        "1970-01-01T00:00:00+00:00",
        "1970-01-01T00:00:01.250000Z",
        datetime(1970, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
        datetime(1970, 1, 1, 5, 0, 0, tzinfo=timezone(timedelta(hours=5))),
        "1999-12-31T23:59:59Z",  # below MIN_CAPTURE_EPOCH_UTC
    ],
)
def test_c24_t04_rejects_epoch_zero_and_pre_floor_fallback_timestamps(
    epoch_zero_like: object,
) -> None:
    with pytest.raises(EpochZeroFallbackError):
        serialize_offset_to_utc(epoch_zero_like, 0.0)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_offset", [-0.001, float("nan"), float("inf"), float("-inf"), True, False]
)
def test_c24_t04_rejects_negative_non_finite_or_bool_offsets(
    bad_offset: object,
) -> None:
    with pytest.raises(CaptureManifestSchemaError):
        serialize_offset_to_utc("2026-05-01T14:30:00Z", bad_offset)  # type: ignore[arg-type]


def test_c24_t04_serializes_explicit_utc_and_offset_aware_epochs() -> None:
    # Explicit Z-suffixed UTC epoch
    ts_utc = serialize_offset_to_utc("2026-05-01T14:30:00Z", 1.25)
    assert ts_utc == "2026-05-01T14:30:01.250000Z"
    assert not ts_utc.startswith("1970-01-01T")

    # Timezone-aware non-UTC epoch (-05:00 -> +5h in UTC)
    tz_minus_5 = timezone(timedelta(hours=-5))
    local_epoch = datetime(2026, 5, 1, 9, 30, 0, tzinfo=tz_minus_5)
    ts_from_local = serialize_offset_to_utc(local_epoch, 0.5)
    assert ts_from_local == "2026-05-01T14:30:00.500000Z"


def test_c24_t05_relative_only_mode_never_emits_epoch_zero_utc() -> None:
    timeline = serialize_capture_offsets(
        offsets_s=[0.0, 0.0104166667, 0.5],
        time_basis="relative_only",
        capture_epoch_utc=None,
    )
    assert timeline.time_basis == "relative_only"
    assert timeline.capture_epoch_utc is None
    assert timeline.timestamps_utc is None
    assert timeline.relative_offsets_s == (0.0, 0.0104166667, 0.5)

    encoded = json.dumps(timeline.to_dict(), allow_nan=False, sort_keys=True)
    assert "1970-01-01" not in encoded


def test_c24_t05_utc_anchored_mode_requires_epoch_and_serializes_all_offsets() -> None:
    with pytest.raises(MissingCaptureEpochError):
        serialize_capture_offsets(
            offsets_s=[0.0, 0.5],
            time_basis="utc_anchored",
            capture_epoch_utc=None,
        )

    timeline = serialize_capture_offsets(
        offsets_s=[0.0, 0.5, 1.0],
        time_basis="utc_anchored",
        capture_epoch_utc="2026-05-01T14:30:00Z",
    )
    assert timeline.timestamps_utc == (
        "2026-05-01T14:30:00.000000Z",
        "2026-05-01T14:30:00.500000Z",
        "2026-05-01T14:30:01.000000Z",
    )


# ---------------------------------------------------------------------------
# Class 5: End-to-End Manifest Gate (All Four Invariants)
# ---------------------------------------------------------------------------


def test_c24_t06_end_to_end_manifest_passes_and_fails_closed(tmp_path: Path) -> None:
    payload = b"synthetic-evidence-stream-bytes"
    artifact_file = tmp_path / "evidence" / "captures" / "swing_01.bin"
    artifact_file.parent.mkdir(parents=True, exist_ok=True)
    artifact_file.write_bytes(payload)

    valid_entry = ingest_capture_file(
        artifact_file,
        repo_root=tmp_path,
        time_basis="utc_anchored",
        capture_epoch_utc="2026-05-01T14:30:00Z",
    )
    valid_waiver = EvidenceWaiverEntryV1(
        waiver_id="WVR-024",
        target_path="evidence/captures/swing_01.bin",
        reason="Scoped synthetic capture evidence integrity check",
        tracking_issue="th_c36e4573bb7a",
    )
    manifest = EvidenceManifestV1(artifacts=(valid_entry,), waivers=(valid_waiver,))

    # Nominal pass + strict JSON serialization
    validate_evidence_manifest(manifest, repo_root=tmp_path, verify_files=True)
    serialized = json.dumps(manifest.to_dict(), allow_nan=False, sort_keys=True)
    assert EMPTY_FILE_SHA256 not in serialized
    assert "1970-01-01" not in serialized

    # Verify base exception class catches any integrity failure
    assert issubclass(EmptyCaptureError, CaptureEvidenceIntegrityError)
    assert issubclass(EmptyFileDigestError, CaptureEvidenceIntegrityError)
    assert issubclass(MachineLocalWaiverPathError, CaptureEvidenceIntegrityError)
    assert issubclass(MissingCaptureEpochError, CaptureEvidenceIntegrityError)
    assert issubclass(EpochZeroFallbackError, CaptureEvidenceIntegrityError)


def test_c24_t06_capture_evidence_tree_fails_closed_via_cli_gate(
    tmp_path: Path,
) -> None:
    manifest_dir = tmp_path / "evidence" / "capture_evidence"
    manifest_dir.mkdir(parents=True)
    artifact = tmp_path / "evidence" / "captures" / "clip.bin"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_bytes(b"")

    bad_manifest = {
        "schema_version": "capture_evidence_v1",
        "artifacts": [
            {
                "artifact_relpath": "evidence/captures/clip.bin",
                "size_bytes": 12,
                "sha256": hashlib.sha256(b"twelve bytes").hexdigest(),
                "time_basis": "relative_only",
                "capture_epoch_utc": None,
            }
        ],
        "waivers": [],
    }
    bad_path = manifest_dir / "bad.json"
    bad_path.write_text(json.dumps(bad_manifest), encoding="utf-8")

    failures = validate_capture_evidence_tree(tmp_path)
    assert failures
    assert "EmptyCaptureError" in failures[0]

    bad_path.write_text("{not json", encoding="utf-8")
    malformed = validate_capture_evidence_tree(tmp_path)
    assert malformed
    assert "CaptureManifestSchemaError" in malformed[0]

    bad_path.unlink()
    payload = b"committed-capture-bytes"
    artifact.write_bytes(payload)
    good_manifest = {
        "schema_version": "capture_evidence_v1",
        "artifacts": [
            {
                "artifact_relpath": "evidence/captures/clip.bin",
                "size_bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "time_basis": "utc_anchored",
                "capture_epoch_utc": "2026-05-01T14:30:00Z",
            }
        ],
        "waivers": [],
    }
    (manifest_dir / "good.json").write_text(json.dumps(good_manifest), encoding="utf-8")
    assert validate_capture_evidence_tree(tmp_path) == []


def test_c24_t07_missing_on_disk_artifact_fails_verify_files(tmp_path: Path) -> None:
    entry = CaptureArtifactEvidenceV1(
        artifact_relpath="evidence/captures/missing.bin",
        size_bytes=12,
        sha256=hashlib.sha256(b"twelve bytes").hexdigest(),
        time_basis="relative_only",
        capture_epoch_utc=None,
    )
    manifest = EvidenceManifestV1(artifacts=(entry,), waivers=())
    with pytest.raises((EmptyCaptureError, CaptureManifestSchemaError)):
        validate_evidence_manifest(manifest, repo_root=tmp_path, verify_files=True)
    # Without file verification the manifest shape alone still passes.
    validate_evidence_manifest(manifest, repo_root=tmp_path, verify_files=False)


def test_c24_t07_huge_finite_offset_raises_typed_error() -> None:
    with pytest.raises(CaptureEvidenceIntegrityError):
        serialize_offset_to_utc("2026-05-01T14:30:00Z", 1e20)


@pytest.mark.parametrize(
    "entry_json",
    [{"id": "w1"}, {"id": "w1", "path": None}, {"id": "w1", "path": 123}],
)
def test_c24_t07_waiver_registry_missing_path_fails_closed(
    tmp_path: Path, entry_json: object
) -> None:
    registry = tmp_path / "waivers.json"
    registry.write_text(json.dumps({"waivers": [entry_json]}), encoding="utf-8")
    with pytest.raises(CaptureManifestSchemaError):
        validate_waiver_registry(registry)

    # Declared blanket form (rule-scoped, no path) is the committed schema.
    registry.write_text(
        json.dumps({"waivers": [{"id": "w1", "rule": "missing_taxonomy"}]}),
        encoding="utf-8",
    )
    assert validate_waiver_registry(registry) == []
