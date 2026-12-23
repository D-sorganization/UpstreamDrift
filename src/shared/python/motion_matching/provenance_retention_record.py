"""2026-10-11 swing provenance retention guard & 4-swing cohort record.

The cohort ledger is sealed only by
:func:`evaluate_2026_10_11_cohort_record`: its digest proves the payload is
byte-identical to what this module sealed and semantically self-consistent, not
that the recorded measurements were produced. A ledger built from
caller-chosen fields is therefore refused rather than merely left unsealed.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal

import numpy as np

from scripts.check_swing_provenance import (
    ProvenanceAssessment,
    RegenerationStatus,
    assess_provenance,
)
from src.shared.python.contracts import ContractViolationError

MM_TO_M: Final[float] = 1.0e-3
REPRO_TOL_CEILING_MM: Final[float] = 0.1
EMPTY_SHA256: Final[str] = (
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
)
CANONICAL_COMMIT_SHA: Final[str] = "ceffab6c07"
CANONICAL_2026_10_11_SWINGS_MM: Final[Mapping[str, float]] = MappingProxyType(
    {
        "mujoco_hip_zero_twist_driver": 73.6,
        "canonical_driver": 82.0,
        "hip_zero_twist_7iron": 82.8,
        "drake_own_fit_driver": 86.4,
    }
)
_SHA_RE: Final = re.compile(r"^[0-9a-f]{64}\Z")
_REL_RE: Final = re.compile(r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*\.json\Z")
_UTC_RE: Final = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})\Z"
)
_MAX_RECORD_BYTES: Final[int] = 1_048_576
_MAX_NORMALIZE_DEPTH: Final[int] = 64
_PRIV_RE: Final = re.compile(
    r"(?:[A-Za-z]:[/\\]|\\\\|/Users/|/home/|/tmp/|file://|\.\.)",
    re.IGNORECASE,
)
_RAW_RE: Final = re.compile(r"\.(?:mp4|mov|c3d|avi|mkv)(?:\b|$)", re.IGNORECASE)
_MIN_UTC: Final[datetime] = datetime(2000, 1, 1, tzinfo=timezone.utc)
_FUTURE_SKEW: Final[timedelta] = timedelta(days=1)
_BASELINE_REL_TOL: Final[float] = 1e-11
_SI_REL_TOL: Final[float] = 1e-12
_DELTA_REL_TOL: Final[float] = 1e-12
# Representation allowance shared with classify_regeneration: a true 0.1 mm
# difference stored in binary float (e.g. 86.3 vs 86.4) is 0.10000000000000853.
_REPRO_EPS_MM: Final[float] = 1e-9


class _SealAuthority:
    """Module-private construction authority held only by the evaluation path."""


_SEAL_AUTHORITY: Final[_SealAuthority] = _SealAuthority()

ProvenanceValidatorFn = Callable[[str, str], bool]


class ProvenanceRetentionError(ContractViolationError, ValueError):
    """Base contract violation for swing provenance retention."""

    def __init__(self, msg: str, val: object = None) -> None:
        super().__init__("retention-contract", msg, val)


class DeletionBlockedError(ProvenanceRetentionError):
    """Raised when run-input deletion is blocked by retention guards."""


class ToleranceWideningError(ProvenanceRetentionError):
    """Raised when reproduction tolerance exceeds the 0.1 mm ceiling."""


class ProvenanceDelegationError(ProvenanceRetentionError):
    """Raised when delegated provenance validation fails or errors."""


_Exc = type[ProvenanceRetentionError]


def _req(cond: bool, msg: str, exc: _Exc = ProvenanceRetentionError) -> None:
    if not cond:
        raise exc(msg)


def _nz(v: float) -> float:
    return 0.0 if v == 0.0 else v


def _rel_close(actual: float, expected: float, rel_tol: float, scale: float) -> bool:
    """Relative closeness scaled by ``scale`` (operand norm), never bare."""
    if scale == 0.0:
        return actual == expected
    return abs(actual - expected) <= rel_tol * scale


def _baseline_ok(recorded_mm: float, base_mm: float) -> bool:
    scale = max(abs(recorded_mm), abs(base_mm))
    return _rel_close(recorded_mm, base_mm, _BASELINE_REL_TOL, scale)


def _reproduced(brick_inputs_present: bool, d_mm: float | None, tol_mm: float) -> bool:
    """The reproduction rule, shared by evaluation and digest verification.

    Mirrors ``classify_regeneration``'s limit ``tol + 1e-9`` so the recorded
    86.3 vs 86.4 mm pair counts as reproduced without widening 0.1 mm.
    """
    return brick_inputs_present and d_mm is not None and d_mm <= tol_mm + _REPRO_EPS_MM


def _finite(
    raw: object,
    name: str,
    exc: _Exc,
    *,
    allow_zero: bool,
    range_msg: str,
) -> float:
    """Coerce a real number, rejecting bool/non-finite/overflow pre-coercion."""
    _req(not isinstance(raw, (bool, np.bool_)), f"{name}: bool", exc)
    if not isinstance(raw, (int, float, np.integer, np.floating)):
        raise exc(f"{name}: num")
    try:
        v = float(raw)
    except OverflowError as err:
        raise exc(f"{name}: overflows float64") from err
    in_range = v >= 0.0 if allow_zero else v > 0.0
    _req(math.isfinite(v) and in_range, f"{name}: {range_msg}", exc)
    return _nz(v)


def _pos(raw: object, name: str, exc: _Exc = ProvenanceRetentionError) -> float:
    return _finite(raw, name, exc, allow_zero=False, range_msg="<= 0 or non-finite")


def _txt(
    raw: object, name: str, exc: _Exc = ProvenanceRetentionError, *, rel: bool = False
) -> str:
    _req(isinstance(raw, str) and bool(raw.strip()), f"{name}: empty", exc)
    s = str(raw) if rel else str(raw).strip()
    _req(not _PRIV_RE.search(s) and not _RAW_RE.search(s), f"{name}: bad path", exc)
    _req(not rel or bool(_REL_RE.match(s)), f"{name}: relpath", exc)
    if rel:
        _req(
            all(
                seg not in ("", ".", "..") and not seg.startswith(".")
                for seg in s.split("/")
            ),
            f"{name}: relpath segment",
            exc,
        )
    return s


def _sha(raw: object, name: str, exc: _Exc = ProvenanceRetentionError) -> str:
    ok = isinstance(raw, str) and bool(_SHA_RE.match(raw)) and raw != EMPTY_SHA256
    _req(ok, f"{name}: invalid sha256", exc)
    return str(raw)


def _nonneg(raw: object, name: str, exc: _Exc = ProvenanceRetentionError) -> float:
    return _finite(raw, name, exc, allow_zero=True, range_msg="< 0 or non-finite")


def _utc(
    raw: object,
    name: str,
    exc: _Exc = ProvenanceRetentionError,
    *,
    now_utc: datetime | None = None,
) -> str:
    _req(isinstance(raw, str) and bool(raw.strip()), f"{name}: empty", exc)
    s = str(raw).strip()
    _req(bool(_UTC_RE.match(s)), f"{name}: RFC-3339", exc)
    try:
        dt = datetime.fromisoformat(s)
    except ValueError as err:
        raise exc(f"{name}: ISO-8601") from err
    _req(
        dt.tzinfo is not None and dt.utcoffset() == _MIN_UTC.utcoffset(),
        f"{name}: UTC",
        exc,
    )
    _req(dt >= _MIN_UTC, f"{name}: < 2000", exc)
    if now_utc is not None:
        _req(
            isinstance(now_utc, datetime)
            and now_utc.tzinfo is not None
            and now_utc.utcoffset() == _MIN_UTC.utcoffset(),
            f"{name}: now_utc must be aware UTC",
            exc,
        )
        reference = now_utc
    else:
        reference = datetime.now(timezone.utc)
    _req(
        dt <= reference + _FUTURE_SKEW,
        f"{name}: in the future",
        exc,
    )
    return s


def _utc_format_ok(raw: object) -> bool:
    """Wall-clock-free RFC-3339 UTC format check (for digest verification)."""
    if not isinstance(raw, str) or not _UTC_RE.match(raw):
        return False
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return False
    return (
        dt.tzinfo is not None
        and dt.utcoffset() == _MIN_UTC.utcoffset()
        and dt >= _MIN_UTC
    )


def _normalize(obj: object, depth: int = 0) -> object:
    if depth > _MAX_NORMALIZE_DEPTH:
        raise ProvenanceRetentionError(
            f"payload nesting depth > {_MAX_NORMALIZE_DEPTH}"
        )
    if isinstance(obj, float):
        return _nz(obj)
    if isinstance(obj, Mapping):
        return {k: _normalize(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize(v, depth + 1) for v in obj]
    return obj


def _reject_json_constant(value: str) -> object:
    raise ValueError(f"non-standard JSON constant: {value}")


def _strict_json_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"non-finite JSON number: {value}")
    return parsed


def _canon_sha(payload: Mapping[str, object]) -> str:
    try:
        normalized = _normalize(payload)
    except RecursionError as err:
        raise ProvenanceRetentionError(
            "payload too deeply nested to canonicalise"
        ) from err
    encoded = json.dumps(
        normalized, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class DeletionAuthorizationRequestV1:
    """Request payload for authorizing deletion of Brick run inputs."""

    swing_id: str
    run_input_relpath: str
    datastore_ingested: bool
    provenance_complete_verified: bool
    datastore_record_sha256: str
    provenance_receipt_sha256: str
    verified_at_utc: str

    def __post_init__(self) -> None:
        s = object.__setattr__
        s(self, "swing_id", _txt(self.swing_id, "swing_id"))
        s(
            self,
            "run_input_relpath",
            _txt(self.run_input_relpath, "relpath", rel=True),
        )
        _req(
            isinstance(self.datastore_ingested, bool),
            "datastore_ingested: bool",
        )
        _req(
            isinstance(self.provenance_complete_verified, bool),
            "provenance_complete_verified: bool",
        )
        s(
            self,
            "datastore_record_sha256",
            _sha(self.datastore_record_sha256, "datastore_record_sha256"),
        )
        s(
            self,
            "provenance_receipt_sha256",
            _sha(self.provenance_receipt_sha256, "provenance_receipt_sha256"),
        )
        _req(
            _utc_format_ok(self.verified_at_utc),
            "verified_at_utc: RFC-3339 UTC",
        )

    def to_dict(self) -> dict[str, object]:
        """Return a deep-copied dictionary representation of the request."""
        try:
            return asdict(self)
        except (TypeError, ValueError, RecursionError) as err:
            raise ProvenanceRetentionError(
                f"request payload not canonically serializable: {err}"
            ) from err


@dataclass(frozen=True, slots=True)
class DeletionPermitV1:
    """Signed permit authorizing deletion of verified run inputs."""

    swing_id: str
    deletion_permitted: Literal[True]
    permit_sha256: str

    def __post_init__(self) -> None:
        s = object.__setattr__
        s(self, "swing_id", _txt(self.swing_id, "swing_id"))
        _req(self.deletion_permitted is True, "deletion_permitted: must be True")
        s(self, "permit_sha256", _sha(self.permit_sha256, "permit_sha256"))


@dataclass(frozen=True, slots=True)
class SwingRegenerationEntryV1:
    """Candidate regeneration record for one swing in the 2026-10-11 cohort.

    ``recoverability`` is a declaration checked against the outcome derived from
    the numbers (reproduced -> recoverable, else unrecoverable); a contradicting
    value is refused by :func:`evaluate_2026_10_11_cohort_record`.
    """

    swing_id: str
    commit_sha: str
    recorded_fd_mm: float
    regenerated_fd_mm: float | None
    brick_inputs_present: bool
    claimed_status: Literal["reproduced", "not_reproduced"]
    recoverability: Literal["recoverable", "unrecoverable"]
    gap_reason: str | None
    artifact_relpath: str
    provenance_sha256: str

    def __post_init__(self) -> None:
        s = object.__setattr__
        s(self, "swing_id", _txt(self.swing_id, "swing_id"))
        s(self, "commit_sha", _txt(self.commit_sha, "commit_sha"))
        s(self, "recorded_fd_mm", _pos(self.recorded_fd_mm, "recorded_fd_mm"))
        reg = (
            None
            if self.regenerated_fd_mm is None
            else _pos(self.regenerated_fd_mm, "reg")
        )
        s(self, "regenerated_fd_mm", reg)
        _req(isinstance(self.brick_inputs_present, bool), "brick_inputs_present: bool")
        _req(self.claimed_status in ("reproduced", "not_reproduced"), "status")
        _req(self.recoverability in ("recoverable", "unrecoverable"), "recov")
        s(
            self,
            "gap_reason",
            None if self.gap_reason is None else _txt(self.gap_reason, "gap"),
        )
        s(self, "artifact_relpath", _txt(self.artifact_relpath, "relpath", rel=True))
        s(self, "provenance_sha256", _sha(self.provenance_sha256, "sha256"))


EntriesV1 = list[SwingRegenerationEntryV1] | tuple[SwingRegenerationEntryV1, ...]


@dataclass(frozen=True, slots=True)
class SwingCohortOutcomeV1:
    """Evaluated outcome for one swing in the 2026-10-11 cohort.

    ``brick_inputs_present`` is the third operand of the reproduction rule, so
    the sealed status stays re-derivable from the sealed payload: a re-sealed
    status flip that keeps the numbers cannot pass :func:`verify_ledger_digest`.
    The receipt provenance (commit, artifact path/digest, claimed status and
    gap reason) is sealed per outcome so two cohorts differing only in their
    artifacts cannot produce the same ledger digest.
    """

    swing_id: str
    recorded_fd_mm: float
    regenerated_fd_mm: float | None
    abs_fd_delta_mm: float | None
    abs_fd_delta_m: float | None
    brick_inputs_present: bool
    reproduction_status: Literal["reproduced", "not_reproduced"]
    recoverability: Literal["recoverable", "unrecoverable"]
    owner_refit_decision: Literal["not_required", "pending_owner_ruling"]
    commit_sha: str
    artifact_relpath: str
    provenance_sha256: str
    claimed_status: Literal["reproduced", "not_reproduced"]
    gap_reason: str | None

    def __post_init__(self) -> None:
        s = object.__setattr__
        s(self, "swing_id", _txt(self.swing_id, "swing_id"))
        s(self, "recorded_fd_mm", _pos(self.recorded_fd_mm, "recorded_fd_mm"))
        s(
            self,
            "regenerated_fd_mm",
            None
            if self.regenerated_fd_mm is None
            else _pos(self.regenerated_fd_mm, "regenerated_fd_mm"),
        )
        d_mm = (
            None
            if self.abs_fd_delta_mm is None
            else _nonneg(self.abs_fd_delta_mm, "abs_fd_delta_mm")
        )
        d_m = (
            None
            if self.abs_fd_delta_m is None
            else _nonneg(self.abs_fd_delta_m, "abs_fd_delta_m")
        )
        s(self, "abs_fd_delta_mm", d_mm)
        s(self, "abs_fd_delta_m", d_m)
        _req(isinstance(self.brick_inputs_present, bool), "brick_inputs_present: bool")
        _req(
            self.reproduction_status in ("reproduced", "not_reproduced"),
            "reproduction_status",
        )
        _req(
            self.recoverability in ("recoverable", "unrecoverable"),
            "recoverability",
        )
        _req(
            self.owner_refit_decision in ("not_required", "pending_owner_ruling"),
            "owner_refit_decision",
        )
        s(self, "commit_sha", _txt(self.commit_sha, "commit_sha"))
        s(self, "artifact_relpath", _txt(self.artifact_relpath, "relpath", rel=True))
        s(self, "provenance_sha256", _sha(self.provenance_sha256, "sha256"))
        _req(
            self.claimed_status in ("reproduced", "not_reproduced"),
            "claimed_status",
        )
        s(
            self,
            "gap_reason",
            None if self.gap_reason is None else _txt(self.gap_reason, "gap"),
        )
        if d_mm is not None and d_m is not None:
            expected_m = d_mm * MM_TO_M
            _req(
                _rel_close(
                    d_m, expected_m, _SI_REL_TOL, max(abs(d_m), abs(expected_m))
                ),
                "abs_fd_delta_m/mm SI parity",
            )


@dataclass(frozen=True, slots=True)
class CohortRetentionLedgerV1:
    """Tamper-evident ledger for the 2026-10-11 4-swing cohort.

    Only :func:`evaluate_2026_10_11_cohort_record` holds ``_seal_authority``: a
    ledger cannot be assembled from caller-chosen fields and sealed with the
    module's own canonicalisation. ``dataclasses.replace`` carries the
    authority so an existing ledger may be re-sealed -- the semantic
    re-derivation in :func:`verify_ledger_digest` is what refuses that.
    """

    schema_version: Literal["swing-provenance-retention-ledger/3"]
    commit_sha: str
    repro_tol_mm: float
    repro_tol_m: float
    outcomes: tuple[SwingCohortOutcomeV1, ...]
    reproduced_count: int
    unrecoverable_count: int
    owner_closure_gated: bool
    evaluated_at_utc: str
    ledger_sha256: str
    _seal_authority: object | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _req(
            self._seal_authority is _SEAL_AUTHORITY,
            "ledger must be sealed by evaluate_2026_10_11_cohort_record",
        )


def _ledger_payload(ledger: CohortRetentionLedgerV1) -> dict[str, object]:
    """Canonical digest view: recorded fields only, no construction evidence."""
    payload = asdict(ledger)
    payload.pop("ledger_sha256", None)
    payload.pop("_seal_authority", None)
    return payload


@dataclass(frozen=True, slots=True)
class ProvenanceReceiptAssessmentV1:
    """Bound receipt content: identity, commit, status and FD metrics (mm)."""

    swing_id: str
    commit: str | None
    status: str
    missing: tuple[str, ...]
    recorded_fd_mm: float | None
    regenerated_fd_mm: float | None


def _fd_metric(record: Mapping[str, object], slot: str) -> float | None:
    check = record.get("regeneration_check")
    if not isinstance(check, Mapping):
        return None
    metrics = check.get(slot)
    if not isinstance(metrics, Mapping):
        return None
    try:
        return _pos(metrics.get("fd"), "fd")
    except ProvenanceRetentionError:
        return None


def _load_receipt(
    relpath: str,
    expected_sha256: str,
    *,
    repo_root: Path | str | None = None,
) -> tuple[Mapping[str, object], ProvenanceAssessment, bool]:
    """Load and assess one receipt; returns (record, assessment, digest_ok)."""
    rel = _txt(relpath, "relpath", ProvenanceDelegationError, rel=True)
    _sha(expected_sha256, "expected_sha256", ProvenanceDelegationError)
    root = Path.cwd().resolve() if repo_root is None else Path(repo_root).resolve()
    try:
        resolved = (root / rel).resolve()
        _req(
            resolved.is_relative_to(root),
            "relpath escapes working tree",
            ProvenanceDelegationError,
        )
        with resolved.open("rb") as fh:
            raw = fh.read(_MAX_RECORD_BYTES + 1)
        _req(
            len(raw) <= _MAX_RECORD_BYTES,
            "record exceeds size cap",
            ProvenanceDelegationError,
        )
        record = json.loads(
            raw.decode("utf-8"),
            parse_constant=_reject_json_constant,
            parse_float=_strict_json_float,
        )
        res = assess_provenance(record)
    except (
        OSError,
        OverflowError,
        RuntimeError,
        UnicodeDecodeError,
        ValueError,
        TypeError,
        RecursionError,
    ) as err:
        raise ProvenanceDelegationError(f"delegated check failed: {err}") from err
    digest_ok = hmac.compare_digest(hashlib.sha256(raw).hexdigest(), expected_sha256)
    return record, res, digest_ok


def assess_default_provenance_receipt(
    relpath: str,
    expected_sha256: str,
    *,
    repo_root: Path | str | None = None,
) -> ProvenanceReceiptAssessmentV1:
    """Assess a receipt via the delegated checker, bound to its digest.

    Raises :class:`ProvenanceDelegationError` on unreadable/malformed records
    or a digest mismatch; otherwise returns the receipt's own swing id,
    commit, regeneration status and FD metrics.
    """
    record, res, digest_ok = _load_receipt(
        relpath, expected_sha256, repo_root=repo_root
    )
    _req(digest_ok, "receipt sha256 mismatch", ProvenanceDelegationError)
    commit = record.get("commit")
    return ProvenanceReceiptAssessmentV1(
        swing_id=str(res.swing_id),
        commit=commit if isinstance(commit, str) else None,
        status=str(res.status.value),
        missing=tuple(res.missing),
        recorded_fd_mm=_fd_metric(record, "recorded_metrics_mm"),
        regenerated_fd_mm=_fd_metric(record, "regenerated_metrics_mm"),
    )


def default_script_provenance_validator(
    relpath: str,
    expected_sha256: str,
    *,
    repo_root: Path | str | None = None,
) -> bool:
    """1-hop DRY adapter delegating to :mod:`scripts.check_swing_provenance`.

    ``repo_root`` anchors resolution (defaults to the process working tree
    for backwards compatibility); the resolved path must stay inside it.
    ``True`` only for a digest-matching, complete, ``REPRODUCED`` receipt:
    a not-reproduced or inputs-lost receipt never validates here.
    """
    _record, res, digest_ok = _load_receipt(
        relpath, expected_sha256, repo_root=repo_root
    )
    return bool(
        digest_ok and not res.missing and res.status is RegenerationStatus.REPRODUCED
    )


def _blk(cond: bool, msg: str) -> None:
    _req(cond, msg, DeletionBlockedError)


def authorize_run_input_deletion(
    request: DeletionAuthorizationRequestV1,
    *,
    provenance_validator: ProvenanceValidatorFn = default_script_provenance_validator,
    now_utc: datetime | None = None,
) -> DeletionPermitV1:
    """Block Brick run-input deletion unless datastore and receipt checks pass."""
    _blk(
        isinstance(request, DeletionAuthorizationRequestV1),
        "request must be DeletionAuthorizationRequestV1",
    )
    sid = _txt(request.swing_id, "swing_id", DeletionBlockedError)
    rel = _txt(request.run_input_relpath, "relpath", DeletionBlockedError, rel=True)
    _utc(
        request.verified_at_utc,
        "verified_at_utc",
        DeletionBlockedError,
        now_utc=now_utc,
    )
    _blk(request.datastore_ingested is True, "datastore_ingested")
    _blk(request.provenance_complete_verified is True, "provenance_verified")
    _sha(request.datastore_record_sha256, "ds_sha", DeletionBlockedError)
    rcpt = _sha(request.provenance_receipt_sha256, "rcpt_sha", DeletionBlockedError)
    if provenance_validator is default_script_provenance_validator:
        # Bind the permit to the receipt's own swing and reproduced status:
        # a complete-but-not-reproduced, inputs-lost or unrelated receipt
        # must never authorise deletion for this swing.
        try:
            receipt = assess_default_provenance_receipt(rel, rcpt)
        except Exception as err:
            raise DeletionBlockedError(f"validator raised: {err}") from err
        _blk(not receipt.missing, "receipt incomplete")
        _blk(receipt.status == "reproduced", "receipt not reproduced")
        _blk(receipt.swing_id == sid, "receipt swing_id mismatch")
    else:
        try:
            verdict = provenance_validator(rel, rcpt)
        except Exception as err:
            raise DeletionBlockedError(f"validator raised: {err}") from err
        _blk(verdict is True, "delegated validator did not return True")
    return DeletionPermitV1(sid, True, _canon_sha(request.to_dict()))


def _receipt_bound_regen(e: SwingRegenerationEntryV1) -> tuple[float | None, str]:
    """Bind a default-validator entry to its own receipt.

    The artifact is authoritative over the caller's restatement: swing id,
    commit and recorded FD must agree, and the returned regenerated FD/status
    are the artifact's, not the entry's.
    """
    receipt = assess_default_provenance_receipt(e.artifact_relpath, e.provenance_sha256)
    _req(
        not receipt.missing,
        f"receipt incomplete: {e.swing_id}",
        ProvenanceDelegationError,
    )
    _req(receipt.swing_id == e.swing_id, f"receipt swing_id mismatch: {e.swing_id}")
    _req(receipt.commit == e.commit_sha, f"receipt commit mismatch: {e.swing_id}")
    rec = receipt.recorded_fd_mm
    _req(
        rec is not None
        and _rel_close(
            rec,
            e.recorded_fd_mm,
            _BASELINE_REL_TOL,
            max(abs(rec), abs(e.recorded_fd_mm)),
        ),
        f"receipt recorded_fd_mm mismatch: {e.swing_id}",
    )
    return receipt.regenerated_fd_mm, receipt.status


def _delegated_regen(
    e: SwingRegenerationEntryV1, validator: ProvenanceValidatorFn
) -> float | None:
    """Fail-closed delegated validator call; returns the caller's regenerated FD."""
    try:
        verdict = validator(e.artifact_relpath, e.provenance_sha256)
    except ProvenanceDelegationError:
        raise
    except Exception as err:
        raise ProvenanceDelegationError(f"validator raised: {err}") from err
    _req(
        verdict is True,
        f"validator failed: {e.swing_id}",
        ProvenanceDelegationError,
    )
    return e.regenerated_fd_mm


def _check_receipt_status(
    receipt_status: str, repro: bool, reg: float | None, swing_id: str
) -> None:
    expected_status = (
        "reproduced"
        if repro
        else "not_reproduced"
        if reg is not None
        else "inputs_lost"
    )
    _req(receipt_status == expected_status, f"receipt status mismatch: {swing_id}")


def _outcome(
    e: SwingRegenerationEntryV1,
    reg: float | None,
    d_mm: float | None,
    d_m: float | None,
    repro: bool,
) -> SwingCohortOutcomeV1:
    if not repro:
        return SwingCohortOutcomeV1(
            e.swing_id,
            e.recorded_fd_mm,
            reg,
            d_mm,
            d_m,
            e.brick_inputs_present,
            "not_reproduced",
            "unrecoverable",
            "pending_owner_ruling",
            e.commit_sha,
            e.artifact_relpath,
            e.provenance_sha256,
            e.claimed_status,
            e.gap_reason,
        )
    if d_mm is None or d_m is None:
        raise ProvenanceRetentionError("missing delta")
    return SwingCohortOutcomeV1(
        e.swing_id,
        e.recorded_fd_mm,
        reg,
        d_mm,
        d_m,
        e.brick_inputs_present,
        "reproduced",
        "recoverable",
        "not_required",
        e.commit_sha,
        e.artifact_relpath,
        e.provenance_sha256,
        e.claimed_status,
        None,
    )


def _eval_entry(
    e: SwingRegenerationEntryV1, tol_mm: float, validator: ProvenanceValidatorFn
) -> SwingCohortOutcomeV1:
    receipt_status: str | None = None
    if validator is default_script_provenance_validator:
        reg, receipt_status = _receipt_bound_regen(e)
    else:
        reg = _delegated_regen(e, validator)
    base_mm = CANONICAL_2026_10_11_SWINGS_MM[e.swing_id]
    d_mm = None if reg is None else _nz(abs(reg - base_mm))
    d_m = None if d_mm is None else _nz(d_mm * MM_TO_M)
    repro = _reproduced(e.brick_inputs_present, d_mm, tol_mm)
    _req(not (e.claimed_status == "reproduced" and not repro), f"spoofed: {e.swing_id}")
    _req(
        not (e.claimed_status == "not_reproduced" and repro),
        f"underclaimed: {e.swing_id}",
    )
    _req(
        e.brick_inputs_present or reg is None,
        f"regenerated without brick inputs: {e.swing_id}",
    )
    if receipt_status is not None:
        _check_receipt_status(receipt_status, repro, reg, e.swing_id)
    derived = "recoverable" if repro else "unrecoverable"
    _req(e.recoverability == derived, f"recoverability contradicts: {e.swing_id}")
    _req(repro or bool(e.gap_reason), f"missing gap_reason: {e.swing_id}")
    _req(e.gap_reason is None or not repro, f"gap_reason on reproduced: {e.swing_id}")
    return _outcome(e, reg, d_mm, d_m, repro)


def evaluate_2026_10_11_cohort_record(
    entries: EntriesV1,
    *,
    evaluated_at_utc: str,
    repro_tol_mm: float = REPRO_TOL_CEILING_MM,
    provenance_validator: ProvenanceValidatorFn = default_script_provenance_validator,
    now_utc: datetime | None = None,
) -> CohortRetentionLedgerV1:
    """Evaluate the canonical 4-swing 2026-10-11 cohort and seal a ledger."""
    tol_mm = _pos(repro_tol_mm, "repro_tol_mm")
    _req(tol_mm <= REPRO_TOL_CEILING_MM, f"tol {tol_mm} > 0.1", ToleranceWideningError)
    tol_m = _nz(tol_mm * MM_TO_M)
    ts = _utc(evaluated_at_utc, "evaluated_at_utc", now_utc=now_utc)
    _req(
        isinstance(entries, (list, tuple))
        and all(isinstance(e, SwingRegenerationEntryV1) for e in entries),
        "entries must be a list or tuple of SwingRegenerationEntryV1",
    )
    ids = {e.swing_id for e in entries}
    _req(len(entries) == 4 and ids == set(CANONICAL_2026_10_11_SWINGS_MM), "bad IDs")
    for e in entries:
        _req(e.commit_sha == CANONICAL_COMMIT_SHA, "bad commit_sha")
        base_mm = CANONICAL_2026_10_11_SWINGS_MM[e.swing_id]
        _req(_baseline_ok(e.recorded_fd_mm, base_mm), "baseline")
    outcomes = tuple(_eval_entry(e, tol_mm, provenance_validator) for e in entries)
    repro_n = sum(1 for o in outcomes if o.reproduction_status == "reproduced")
    unrec_n = sum(1 for o in outcomes if o.recoverability == "unrecoverable")
    ledger = CohortRetentionLedgerV1(
        "swing-provenance-retention-ledger/3",
        CANONICAL_COMMIT_SHA,
        tol_mm,
        tol_m,
        outcomes,
        repro_n,
        unrec_n,
        unrec_n > 0,
        ts,
        "",
        _seal_authority=_SEAL_AUTHORITY,
    )
    return replace(ledger, ledger_sha256=_canon_sha(_ledger_payload(ledger)))


def _as_pos(value: object) -> float | None:
    try:
        return _pos(value, "value")
    except ProvenanceRetentionError:
        return None


def _as_nonneg(value: object) -> float | None:
    try:
        return _nonneg(value, "value")
    except ProvenanceRetentionError:
        return None


def _outcome_semantics_ok(outcome: SwingCohortOutcomeV1, tol_mm: float) -> bool:
    if not isinstance(outcome, SwingCohortOutcomeV1):
        return False
    if outcome.swing_id not in CANONICAL_2026_10_11_SWINGS_MM:
        return False
    base_mm = CANONICAL_2026_10_11_SWINGS_MM[outcome.swing_id]
    recorded = _as_pos(outcome.recorded_fd_mm)
    if recorded is None or not _baseline_ok(recorded, base_mm):
        return False
    regenerated = (
        None
        if outcome.regenerated_fd_mm is None
        else _as_pos(outcome.regenerated_fd_mm)
    )
    if outcome.regenerated_fd_mm is not None and regenerated is None:
        return False
    d_mm = (
        None if outcome.abs_fd_delta_mm is None else _as_nonneg(outcome.abs_fd_delta_mm)
    )
    d_m = None if outcome.abs_fd_delta_m is None else _as_nonneg(outcome.abs_fd_delta_m)
    if (outcome.abs_fd_delta_mm is None) != (outcome.abs_fd_delta_m is None):
        return False
    if outcome.abs_fd_delta_mm is not None and d_mm is None:
        return False
    if outcome.abs_fd_delta_m is not None and d_m is None:
        return False
    if (regenerated is None) != (d_mm is None):
        return False
    if d_mm is not None and d_m is not None:
        expected_m = d_mm * MM_TO_M
        if not _rel_close(d_m, expected_m, _SI_REL_TOL, max(abs(d_m), abs(expected_m))):
            return False
        if regenerated is None:
            return False
        recomputed_mm = abs(regenerated - base_mm)
        operand_scale = max(abs(base_mm), abs(regenerated), abs(d_mm))
        if not _rel_close(d_mm, recomputed_mm, _DELTA_REL_TOL, operand_scale):
            return False
    if getattr(outcome, "commit_sha", None) != CANONICAL_COMMIT_SHA:
        return False
    try:
        _sha(outcome.provenance_sha256, "sha256")
        _txt(outcome.artifact_relpath, "relpath", rel=True)
    except ProvenanceRetentionError:
        return False
    if not outcome.artifact_relpath.endswith(f"/{outcome.swing_id}.json"):
        return False
    if outcome.claimed_status not in ("reproduced", "not_reproduced"):
        return False
    if (outcome.claimed_status == "reproduced") != (
        outcome.reproduction_status == "reproduced"
    ):
        return False
    if outcome.reproduction_status == "reproduced":
        if outcome.gap_reason is not None:
            return False
    elif not (isinstance(outcome.gap_reason, str) and outcome.gap_reason.strip()):
        return False
    if not isinstance(outcome.brick_inputs_present, bool):
        return False
    if not outcome.brick_inputs_present and (
        regenerated is not None or d_mm is not None or d_m is not None
    ):
        return False
    if (outcome.reproduction_status == "reproduced") != _reproduced(
        outcome.brick_inputs_present, d_mm, tol_mm
    ):
        return False
    if outcome.reproduction_status == "reproduced":
        return (
            outcome.recoverability == "recoverable"
            and outcome.owner_refit_decision == "not_required"
            and d_mm is not None
            and d_mm <= tol_mm + _REPRO_EPS_MM
        )
    if outcome.reproduction_status == "not_reproduced":
        return (
            outcome.recoverability == "unrecoverable"
            and outcome.owner_refit_decision == "pending_owner_ruling"
        )
    return False


def _ledger_semantics_ok(ledger: CohortRetentionLedgerV1) -> bool:
    if ledger.schema_version != "swing-provenance-retention-ledger/3":
        return False
    if ledger.commit_sha != CANONICAL_COMMIT_SHA:
        return False
    tol_mm = _as_pos(ledger.repro_tol_mm)
    tol_m = _as_pos(ledger.repro_tol_m)
    if tol_mm is None or tol_m is None or tol_mm > REPRO_TOL_CEILING_MM:
        return False
    expected_tol_m = tol_mm * MM_TO_M
    if not _rel_close(
        tol_m, expected_tol_m, _SI_REL_TOL, max(abs(tol_m), abs(expected_tol_m))
    ):
        return False
    if not _utc_format_ok(ledger.evaluated_at_utc):
        return False
    if not isinstance(ledger.outcomes, tuple) or len(ledger.outcomes) != 4:
        return False
    if {
        o.swing_id for o in ledger.outcomes if isinstance(o, SwingCohortOutcomeV1)
    } != set(CANONICAL_2026_10_11_SWINGS_MM):
        return False
    if not all(_outcome_semantics_ok(o, tol_mm) for o in ledger.outcomes):
        return False
    repro_n = sum(1 for o in ledger.outcomes if o.reproduction_status == "reproduced")
    unrec_n = sum(1 for o in ledger.outcomes if o.recoverability == "unrecoverable")
    if type(ledger.reproduced_count) is not int or ledger.reproduced_count != repro_n:
        return False
    if (
        type(ledger.unrecoverable_count) is not int
        or ledger.unrecoverable_count != unrec_n
    ):
        return False
    if repro_n + unrec_n != len(ledger.outcomes):
        return False
    return type(ledger.owner_closure_gated) is bool and ledger.owner_closure_gated == (
        unrec_n > 0
    )


def verify_ledger_digest(ledger: CohortRetentionLedgerV1) -> bool:
    """Verify the tamper-evident SHA-256 digest of a cohort retention ledger.

    A matching digest is necessary but not sufficient: the ledger must also
    re-pass every semantic/SI invariant (schema, canonical commit, tolerance
    ceiling and SI parity, count conservation, owner gating, and per-outcome
    status/recoverability consistency), otherwise ``False`` is returned.
    Malformed types and non-serializable payloads raise instead.

    The digest proves integrity, not provenance: it shows the payload is
    byte-identical to what this module sealed, not that the recorded
    measurements were produced -- that authority is the delegated provenance
    receipts. Only :func:`evaluate_2026_10_11_cohort_record` may seal a ledger,
    so a self-consistent ledger assembled from caller-chosen fields is refused
    here; an instance manufactured by bypassing ``__init__``, or by deliberately
    importing the module-private seal authority, is out of contract.
    """
    _req(
        isinstance(ledger, CohortRetentionLedgerV1),
        "ledger must be CohortRetentionLedgerV1",
    )
    _req(
        getattr(ledger, "_seal_authority", None) is _SEAL_AUTHORITY,
        "ledger must be sealed by evaluate_2026_10_11_cohort_record",
    )
    sealed = _sha(getattr(ledger, "ledger_sha256", None), "ledger_sha256")
    try:
        digest = _canon_sha(_ledger_payload(ledger))
    except (AttributeError, TypeError, ValueError, RecursionError) as err:
        raise ProvenanceRetentionError(
            f"ledger payload not canonically serializable: {err}"
        ) from err
    if not hmac.compare_digest(digest, sealed):
        return False
    try:
        return _ledger_semantics_ok(ledger)
    except (AttributeError, KeyError, TypeError, ValueError):
        return False
