#!/usr/bin/env python3
"""Fail-closed provenance gate for UpstreamDrift#12726 private-capture receipts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
import hashlib
import hmac
import json
from pathlib import Path, PurePosixPath
import re
import sys
from typing import Final

from src.shared.python.contracts import ContractViolationError, ensure

EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
FORBIDDEN_RAW_EXTS: Final[frozenset[str]] = frozenset(
    {".c3d", ".trc", ".mat", ".h5", ".hdf5", ".mp4", ".mov", ".avi", ".xlsx", ".xls"}
)
_VERDICT_SCHEMA = "nsx97-provenance-gate-verdict/1"
_LOCAL_MARKERS = (
    "/users/",
    "/home/",
    "/tmp/",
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
    if value == EMPTY_SHA256 or value.startswith(EMPTY_SHA256[:8]):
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
    for index, raw in enumerate(sequence):
        prefix = f"capture_artifacts[{index}]"
        artifact = _map(raw, prefix)
        for field in ("artifact_id", "session_id", "subject_id", "external_ref"):
            _text(artifact.get(field), f"{prefix}.{field}")
        _hex64(artifact.get("sha256"), f"{prefix}.sha256")
        size = artifact.get("size_bytes")
        if isinstance(size, bool) or type(size).__name__ == "bool_":
            raise ProvenanceHashError(f"{prefix}.size_bytes must not be boolean")
        if not isinstance(size, int) or size < 1:
            raise ProvenanceHashError(f"{prefix}.size_bytes must be an integer >= 1")
        ref = str(artifact["external_ref"])
        folded = ref.casefold()
        if any(mark in folded for mark in _LOCAL_MARKERS) or folded.startswith("/"):
            raise LeakageAuditError(f"external_ref {ref!r} is machine-local")
        if "\\" in ref or "://" in ref or (ref[1:2] == ":" and ref[:1].isalpha()):
            raise LeakageAuditError(f"external_ref {ref!r} must be POSIX-relative")
        if PurePosixPath(ref).suffix.casefold() in FORBIDDEN_RAW_EXTS:
            raise LeakageAuditError(f"external_ref {ref!r} commits a raw capture")
        _audit_subject(str(artifact["subject_id"]))
        session_ids.append(str(artifact["session_id"]))
    for subject_id in _tokens(subjects, "subject_ids"):
        _audit_subject(subject_id)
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
    if epoch.tzinfo is None or epoch < datetime(2000, 1, 1, tzinfo=UTC):
        raise NonCircularityError("capture_epoch_utc must be UTC and >= 2000-01-01")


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


def verify_receipt_file(path: Path) -> ProvenanceGateVerdictV1:
    """Load a receipt JSON file and verify it; unreadable or invalid JSON raises."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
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
