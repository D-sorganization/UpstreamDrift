"""2026-10-11 swing provenance retention guard & 4-swing cohort record."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal

import numpy as np

from scripts.check_swing_provenance import assess_provenance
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
_PRIV_RE: Final = re.compile(
    r"(?:[A-Za-z]:[/\\]|\\\\|/Users/|/home/|/tmp/|file://|\.\.)",
    re.IGNORECASE,
)
_RAW_RE: Final = re.compile(r"\.(?:mp4|mov|c3d|avi|mkv)(?:\b|$)", re.IGNORECASE)
_MIN_UTC: Final[datetime] = datetime(2000, 1, 1, tzinfo=timezone.utc)
_FUTURE_SKEW: Final[timedelta] = timedelta(days=1)
_BASELINE_TOL_MM: Final[float] = 1e-9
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


def _pos(raw: object, name: str, exc: _Exc = ProvenanceRetentionError) -> float:
    _req(not isinstance(raw, (bool, np.bool_)), f"{name}: bool", exc)
    if not isinstance(raw, (int, float, np.integer, np.floating)):
        raise exc(f"{name}: num")
    try:
        v = float(raw)
    except OverflowError as err:
        raise exc(f"{name}: overflows float64") from err
    _req(math.isfinite(v) and v > 0.0, f"{name}: <= 0 or non-finite", exc)
    return _nz(v)


def _txt(
    raw: object, name: str, exc: _Exc = ProvenanceRetentionError, *, rel: bool = False
) -> str:
    _req(isinstance(raw, str) and bool(raw.strip()), f"{name}: empty", exc)
    s = str(raw) if rel else str(raw).strip()
    _req(not _PRIV_RE.search(s) and not _RAW_RE.search(s), f"{name}: bad path", exc)
    _req(not rel or bool(_REL_RE.match(s)), f"{name}: relpath", exc)
    return s


def _sha(raw: object, name: str, exc: _Exc = ProvenanceRetentionError) -> str:
    ok = isinstance(raw, str) and bool(_SHA_RE.match(raw)) and raw != EMPTY_SHA256
    _req(ok, f"{name}: invalid sha256", exc)
    return str(raw)


def _utc(raw: object, name: str, exc: _Exc = ProvenanceRetentionError) -> str:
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
    _req(
        dt <= datetime.now(timezone.utc) + _FUTURE_SKEW,
        f"{name}: in the future",
        exc,
    )
    return s


def _canon_sha(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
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
    """Evaluated outcome for one swing in the 2026-10-11 cohort."""

    swing_id: str
    recorded_fd_mm: float
    regenerated_fd_mm: float | None
    abs_fd_delta_mm: float | None
    abs_fd_delta_m: float | None
    reproduction_status: Literal["reproduced", "not_reproduced"]
    recoverability: Literal["recoverable", "unrecoverable"]
    owner_refit_decision: Literal["not_required", "pending_owner_ruling"]


@dataclass(frozen=True, slots=True)
class CohortRetentionLedgerV1:
    """Tamper-evident ledger for the 2026-10-11 4-swing cohort."""

    schema_version: Literal["swing-provenance-retention-ledger/1"]
    commit_sha: str
    repro_tol_mm: float
    repro_tol_m: float
    outcomes: tuple[SwingCohortOutcomeV1, ...]
    reproduced_count: int
    unrecoverable_count: int
    owner_closure_gated: bool
    evaluated_at_utc: str
    ledger_sha256: str


def default_script_provenance_validator(relpath: str, expected_sha256: str) -> bool:
    """1-hop DRY adapter delegating to :mod:`scripts.check_swing_provenance`."""
    _txt(relpath, "relpath", ProvenanceDelegationError, rel=True)
    _sha(expected_sha256, "expected_sha256", ProvenanceDelegationError)
    try:
        resolved = Path(relpath).resolve()
        _req(
            resolved.is_relative_to(Path.cwd().resolve()),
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
        res = assess_provenance(json.loads(raw.decode("utf-8")))
    except (
        OSError,
        RuntimeError,
        UnicodeDecodeError,
        ValueError,
        TypeError,
        RecursionError,
    ) as err:
        raise ProvenanceDelegationError(f"delegated check failed: {err}") from err
    digest_ok = hmac.compare_digest(hashlib.sha256(raw).hexdigest(), expected_sha256)
    return digest_ok and not res.missing


def _blk(cond: bool, msg: str) -> None:
    _req(cond, msg, DeletionBlockedError)


def authorize_run_input_deletion(
    request: DeletionAuthorizationRequestV1,
    *,
    provenance_validator: ProvenanceValidatorFn = default_script_provenance_validator,
) -> DeletionPermitV1:
    """Block Brick run-input deletion unless datastore and receipt checks pass."""
    _blk(
        isinstance(request, DeletionAuthorizationRequestV1),
        "request must be DeletionAuthorizationRequestV1",
    )
    sid = _txt(request.swing_id, "swing_id", DeletionBlockedError)
    rel = _txt(request.run_input_relpath, "relpath", DeletionBlockedError, rel=True)
    _utc(request.verified_at_utc, "verified_at_utc", DeletionBlockedError)
    _blk(request.datastore_ingested is True, "datastore_ingested")
    _blk(request.provenance_complete_verified is True, "provenance_verified")
    _sha(request.datastore_record_sha256, "ds_sha", DeletionBlockedError)
    rcpt = _sha(request.provenance_receipt_sha256, "rcpt_sha", DeletionBlockedError)
    try:
        verdict = provenance_validator(rel, rcpt)
    except Exception as err:
        raise DeletionBlockedError(f"validator raised: {err}") from err
    _blk(verdict is True, "delegated validator did not return True")
    return DeletionPermitV1(sid, True, _canon_sha(request.to_dict()))


def _eval_entry(
    e: SwingRegenerationEntryV1, tol_mm: float, validator: ProvenanceValidatorFn
) -> SwingCohortOutcomeV1:
    try:
        verdict = validator(e.artifact_relpath, e.provenance_sha256)
    except ProvenanceDelegationError:
        raise
    except Exception as err:
        raise ProvenanceDelegationError(f"validator raised: {err}") from err
    _req(verdict is True, f"validator failed: {e.swing_id}", ProvenanceDelegationError)
    reg = e.regenerated_fd_mm
    d_mm = None if reg is None else _nz(abs(reg - e.recorded_fd_mm))
    d_m = None if d_mm is None else _nz(d_mm * MM_TO_M)
    repro = e.brick_inputs_present and d_mm is not None and d_mm <= tol_mm
    _req(not (e.claimed_status == "reproduced" and not repro), f"spoofed: {e.swing_id}")
    _req(
        not (e.claimed_status == "not_reproduced" and repro),
        f"underclaimed: {e.swing_id}",
    )
    derived = "recoverable" if repro else "unrecoverable"
    _req(e.recoverability == derived, f"recoverability contradicts: {e.swing_id}")
    if not repro:
        _req(bool(e.gap_reason), f"missing gap_reason: {e.swing_id}")
        return SwingCohortOutcomeV1(
            e.swing_id,
            e.recorded_fd_mm,
            reg,
            d_mm,
            d_m,
            "not_reproduced",
            "unrecoverable",
            "pending_owner_ruling",
        )
    if d_mm is None or d_m is None:
        raise ProvenanceRetentionError("missing delta")
    return SwingCohortOutcomeV1(
        e.swing_id,
        e.recorded_fd_mm,
        reg,
        d_mm,
        d_m,
        "reproduced",
        "recoverable",
        "not_required",
    )


def evaluate_2026_10_11_cohort_record(
    entries: EntriesV1,
    *,
    evaluated_at_utc: str,
    repro_tol_mm: float = REPRO_TOL_CEILING_MM,
    provenance_validator: ProvenanceValidatorFn = default_script_provenance_validator,
) -> CohortRetentionLedgerV1:
    """Evaluate the canonical 4-swing 2026-10-11 cohort and seal a ledger."""
    tol_mm = _pos(repro_tol_mm, "repro_tol_mm")
    _req(tol_mm <= REPRO_TOL_CEILING_MM, f"tol {tol_mm} > 0.1", ToleranceWideningError)
    tol_m, ts = _nz(tol_mm * MM_TO_M), _utc(evaluated_at_utc, "evaluated_at_utc")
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
        _req(abs(e.recorded_fd_mm - base_mm) <= _BASELINE_TOL_MM, "baseline")
    outcomes = tuple(_eval_entry(e, tol_mm, provenance_validator) for e in entries)
    repro_n = sum(1 for o in outcomes if o.reproduction_status == "reproduced")
    unrec_n = sum(1 for o in outcomes if o.recoverability == "unrecoverable")
    ledger = CohortRetentionLedgerV1(
        "swing-provenance-retention-ledger/1",
        CANONICAL_COMMIT_SHA,
        tol_mm,
        tol_m,
        outcomes,
        repro_n,
        unrec_n,
        unrec_n > 0,
        ts,
        "",
    )
    payload = asdict(ledger)
    payload.pop("ledger_sha256", None)
    return replace(ledger, ledger_sha256=_canon_sha(payload))


def verify_ledger_digest(ledger: CohortRetentionLedgerV1) -> bool:
    """Verify the tamper-evident SHA-256 digest of a cohort retention ledger."""
    _req(
        isinstance(ledger, CohortRetentionLedgerV1),
        "ledger must be CohortRetentionLedgerV1",
    )
    sealed = _sha(ledger.ledger_sha256, "ledger_sha256")
    try:
        payload = asdict(ledger)
        payload.pop("ledger_sha256", None)
        digest = _canon_sha(payload)
    except (TypeError, ValueError, RecursionError) as err:
        raise ProvenanceRetentionError(
            f"ledger payload not canonically serializable: {err}"
        ) from err
    return hmac.compare_digest(digest, sealed)
