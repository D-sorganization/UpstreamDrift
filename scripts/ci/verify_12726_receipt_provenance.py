#!/usr/bin/env python3
"""Fail-closed provenance gate for UpstreamDrift#12726 private-capture receipts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
import hashlib
import hmac
import json
from pathlib import Path, PurePosixPath
import re
import sys
from typing import Final
import unicodedata

from src.shared.python.contracts import ContractViolationError, ensure

EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
# The video entries must cover src/shared/python/pose_estimation/video_files.py
# VIDEO_SUFFIXES, and the motion-capture entries must cover every input format of
# the motion pipeline (the source adapters' file_extensions, the orchestrator's
# _detect_format map and docs/motion_pipeline/formats.md) minus
# ALLOWED_DERIVED_EXTS. Unit tests pin both. Listed here rather than imported so
# this preflight does not load the pose-estimation or motion-pipeline packages.
FORBIDDEN_RAW_EXTS: Final[frozenset[str]] = frozenset(
    {
        ".c3d",
        ".rw3",
        ".trc",
        ".bvh",
        ".qtm",
        ".tsv",
        ".mvnx",
        ".fbx",
        ".sto",
        ".mot",
        ".mat",
        ".h5",
        ".hdf5",
        ".mp4",
        ".mov",
        ".avi",
        ".mkv",
        ".webm",
        ".m4v",
        ".xlsx",
        ".xls",
    }
)
# Motion-pipeline input suffixes a receipt may still reference: they carry derived
# keypoint tables (pose-estimator JSON, keypoint CSV), not raw captures.
ALLOWED_DERIVED_EXTS: Final[frozenset[str]] = frozenset({".json", ".csv"})
# Archives are refused outright: their contents cannot be audited for raw captures.
FORBIDDEN_ARCHIVE_EXTS: Final[frozenset[str]] = frozenset(
    {
        ".gz",
        ".zip",
        ".bz2",
        ".xz",
        ".7z",
        ".tar",
        ".tgz",
        ".tbz2",
        ".txz",
        ".tlz",
        ".rar",
        ".zst",
        ".lz4",
        ".lzma",
        ".z",
        ".cab",
        ".iso",
        ".dmg",
    }
)
# Any URI scheme (file:, http:, or a Windows drive letter like C:) is not a
# POSIX-relative reference, even with a single slash.
_URI_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:")
# A POSIX-relative ref carries no whitespace, control characters, query, fragment
# or colon; on NTFS ``name:stream`` (e.g. ``swing.c3d::$DATA``) opens a stream of
# the named file, so a colon anywhere could address a raw capture. A tilde is
# refused anywhere: an NTFS 8.3 short name (``SWING~1.HDF`` for ``swing.hdf5``)
# truncates the real suffix, so it could address a raw capture or archive.
_REF_FORBIDDEN_CHARS = re.compile(r"[\s\x00-\x1f\x7f?#:~]")
# Unicode format characters (zero-width space/joiner, BOM) are invisible and have
# no legitimate use in a ref; they only disguise the real suffix.
_FORMAT_CATEGORY: Final[str] = "Cf"
# The study protocol's earliest plausible capture date; anything older is bogus.
MIN_CAPTURE_EPOCH_UTC: Final[datetime] = datetime(2000, 1, 1, tzinfo=UTC)
_VERDICT_SCHEMA = "nsx97-provenance-gate-verdict/1"
_LOCAL_MARKERS = (
    "/users/",
    "/home/",
    "/tmp/",  # nosec B108 -- denylist literal; this path is never opened as a temp dir
    "file://",
    "%userprofile%",
    "$home",
    "..",
)
_Ids = tuple[str, ...]


class ReceiptProvenanceError(ContractViolationError):
    def __init__(self, message: str) -> None:
        super().__init__("receipt-provenance", message)


class ProvenanceHashError(ReceiptProvenanceError): ...


class SessionSplitIntegrityError(ReceiptProvenanceError): ...


class LeakageAuditError(ReceiptProvenanceError): ...


class NonCircularityError(ReceiptProvenanceError): ...


@dataclass(frozen=True, slots=True)
class ProvenanceGateVerdictV1:
    schema_version: str
    passed: bool
    artifact_count: int
    calibration_count: int
    evaluation_count: int
    receipt_sha256: str


def _map(value: object, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ReceiptProvenanceError(f"{field} must be a mapping")
    return value


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ReceiptProvenanceError(f"{field} must be a non-empty string")
    return value


def _tokens(value: object, field: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ReceiptProvenanceError(f"{field} must be a sequence")
    return tuple(_text(item, f"{field}[{i}]") for i, item in enumerate(value))


def _hex64(value: object, field: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ProvenanceHashError(f"{field} must be a lowercase 64-hex sha256")
    if value == EMPTY_SHA256:
        raise ProvenanceHashError(f"{field} must not be the empty-payload digest")
    return value


def _audit_subject(sid: str) -> None:
    if "@" in sid or re.fullmatch(r"^anon_[a-z0-9]{4,32}$", sid) is None:
        raise LeakageAuditError(f"subject_id {sid!r} is not anonymized")


def _audit_capture(artifacts: object, subjects: object) -> tuple[str, ...]:
    if isinstance(artifacts, (str, bytes)) or not isinstance(artifacts, Sequence):
        raise ReceiptProvenanceError("capture_artifacts must be a sequence")
    sequence = artifacts
    if not sequence:
        raise ReceiptProvenanceError("capture_artifacts must not be empty")
    session_ids: list[str] = []
    artifact_ids: list[str] = []
    artifact_hashes: list[str] = []
    artifact_subjects: list[str] = []
    for index, raw in enumerate(sequence):
        prefix = f"capture_artifacts[{index}]"
        artifact = _map(raw, prefix)
        for field in ("artifact_id", "session_id", "subject_id", "external_ref"):
            _text(artifact.get(field), f"{prefix}.{field}")
        artifact_ids.append(str(artifact["artifact_id"]))
        artifact_hashes.append(_hex64(artifact.get("sha256"), f"{prefix}.sha256"))
        size = artifact.get("size_bytes")
        if isinstance(size, bool) or type(size).__name__ == "bool_":
            raise ProvenanceHashError(f"{prefix}.size_bytes must not be boolean")
        if not isinstance(size, int) or size < 1:
            raise ProvenanceHashError(f"{prefix}.size_bytes must be an integer >= 1")
        ref = str(artifact["external_ref"])
        folded = ref.casefold()
        if any(mark in folded for mark in _LOCAL_MARKERS) or folded.startswith(
            ("/", "~")
        ):
            raise LeakageAuditError(f"external_ref {ref!r} is machine-local")
        if "\\" in ref or _URI_SCHEME.match(ref):
            raise LeakageAuditError(f"external_ref {ref!r} must be POSIX-relative")
        if _REF_FORBIDDEN_CHARS.search(ref) or any(
            unicodedata.category(ch) == _FORMAT_CATEGORY for ch in ref
        ):
            raise LeakageAuditError(
                f"external_ref {ref!r} must not contain whitespace, control or "
                "format characters, '?', '#', ':' or '~'"
            )
        suffixes = [s.casefold() for s in PurePosixPath(ref.rstrip(".")).suffixes]
        if any(s in FORBIDDEN_RAW_EXTS for s in suffixes):
            raise LeakageAuditError(f"external_ref {ref!r} commits a raw capture")
        if any(s in FORBIDDEN_ARCHIVE_EXTS for s in suffixes):
            raise LeakageAuditError(f"external_ref {ref!r} is an unauditable archive")
        subject_id = str(artifact["subject_id"])
        _audit_subject(subject_id)
        artifact_subjects.append(subject_id)
        session_ids.append(str(artifact["session_id"]))
    declared = _tokens(subjects, "subject_ids")
    if not declared:
        raise ReceiptProvenanceError("subject_ids must not be empty")
    if len(set(declared)) != len(declared):
        raise ReceiptProvenanceError("subject_ids must be unique")
    if set(declared) != set(artifact_subjects):
        raise ReceiptProvenanceError("subject_ids must match artifact subject_ids")
    if len(set(artifact_ids)) != len(artifact_ids):
        raise ReceiptProvenanceError("artifact_id must be unique across artifacts")
    if len(set(artifact_hashes)) != len(artifact_hashes):
        raise ProvenanceHashError("sha256 must be unique across artifacts")
    return tuple(session_ids)


def _audit_split(split: object, sessions: set[str]) -> tuple[_Ids, _Ids]:
    data = _map(split, "session_split")
    cal = _tokens(data.get("calibration_session_ids"), "calibration")
    ev = _tokens(data.get("evaluation_session_ids"), "evaluation")
    if not cal or not ev:
        raise SessionSplitIntegrityError("both session splits must be non-empty")
    cal_set, ev_set = set(cal), set(ev)
    if len(cal_set) != len(cal) or len(ev_set) != len(ev) or not cal_set.isdisjoint(ev):
        raise SessionSplitIntegrityError("splits must be unique and disjoint")
    if cal_set | ev_set != sessions:
        raise SessionSplitIntegrityError("splits must cover sessions (no orphans)")
    return cal, ev


def _audit_non_circular(payload: Mapping[str, object], cal: _Ids, ev: _Ids) -> None:
    if payload.get("data_origin") != "private_anonymous_capture":
        raise NonCircularityError("data_origin must be private_anonymous_capture")
    if payload.get("is_synthetic") is not False:
        raise NonCircularityError("is_synthetic must be False")
    gate = _map(payload.get("non_circularity"), "non_circularity")
    if gate.get("non_circular_fit") is not True:
        raise NonCircularityError("non_circular_fit must be True")
    fit = set(_tokens(gate.get("manifold_fit_session_ids"), "manifold_fit_session_ids"))
    if not fit:
        raise NonCircularityError("manifold_fit_session_ids must be non-empty")
    if not fit <= set(cal):
        raise NonCircularityError("manifold fit must be a calibration subset")
    if not fit.isdisjoint(ev):
        raise NonCircularityError("manifold fit must be disjoint from evaluation")
    text = str(payload.get("capture_epoch_utc", "")).strip()
    if text[-1:] in ("Z", "z"):
        text = text[:-1] + "+00:00"
    try:
        epoch = datetime.fromisoformat(text)
    except ValueError as exc:
        raise NonCircularityError(f"invalid capture_epoch_utc: {text!r}") from exc
    if epoch.tzinfo is None or epoch.utcoffset() != timedelta(0):
        raise NonCircularityError("capture_epoch_utc must be UTC")
    if epoch < MIN_CAPTURE_EPOCH_UTC:
        raise NonCircularityError("capture_epoch_utc must be >= 2000-01-01")
    if epoch > datetime.now(UTC):
        raise NonCircularityError("capture_epoch_utc must not be in the future")


def compute_receipt_sha256(payload: Mapping[str, object]) -> str:
    """Return the RFC-8259 canonical SHA-256 of a receipt (seal excluded)."""
    canonical = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    try:
        encoded = json.dumps(
            canonical, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise ProvenanceHashError(f"receipt is not canonical JSON: {exc}") from exc
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def verify_receipt_payload(payload: Mapping[str, object]) -> ProvenanceGateVerdictV1:
    """Verify a parsed receipt and return its verdict, or raise on any violation."""
    receipt = _map(payload, "receipt payload")
    if receipt.get("schema_version") != "nsx97-private-capture-receipt/1":
        raise ReceiptProvenanceError("schema_version mismatch")
    if receipt.get("issue_ref") != "UpstreamDrift#12726":
        raise ReceiptProvenanceError("issue_ref mismatch")
    receipt_sha256 = _hex64(receipt.get("receipt_sha256"), "receipt_sha256")
    session_ids = _audit_capture(
        receipt.get("capture_artifacts"), receipt.get("subject_ids")
    )
    cal, ev = _audit_split(receipt.get("session_split"), set(session_ids))
    _audit_non_circular(receipt, cal, ev)
    if not hmac.compare_digest(receipt_sha256, compute_receipt_sha256(receipt)):
        raise ProvenanceHashError("receipt_sha256 does not match canonical digest")
    counts = (len(session_ids), len(cal), len(ev))
    verdict = ProvenanceGateVerdictV1(_VERDICT_SCHEMA, True, *counts, receipt_sha256)
    ensure(min(counts[1], counts[2]) >= 1, "session splits must be non-empty")
    return verdict


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ReceiptProvenanceError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def verify_receipt_file(path: Path) -> ProvenanceGateVerdictV1:
    """Load a receipt JSON file and verify it; unreadable or invalid JSON raises."""
    if not isinstance(path, Path):
        raise ReceiptProvenanceError(f"path must be a Path, got {type(path).__name__}")
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys
        )
    except ReceiptProvenanceError:
        raise
    except (OSError, ValueError, RecursionError) as exc:
        # JSONDecodeError and UnicodeDecodeError are ValueError subclasses; an
        # oversized integer literal or a NUL in the path is a bare ValueError.
        raise ReceiptProvenanceError(f"cannot load receipt {path}: {exc}") from exc
    return verify_receipt_payload(_map(payload, "receipt JSON root"))


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI: exit 0 with a JSON verdict, or 2 on any violation."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        sys.stderr.write("usage: verify_12726_receipt_provenance.py <receipt.json>\n")
        return 2
    try:
        verdict = verify_receipt_file(Path(args[0]))
    except ContractViolationError as exc:
        sys.stderr.write(json.dumps({"error": str(exc)}, sort_keys=True) + "\n")
        return 2
    print(json.dumps(asdict(verdict), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
