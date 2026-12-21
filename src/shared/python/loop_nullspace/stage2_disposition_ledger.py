"""N0 disposition ledger for the Stage-2 null-space epic (#14917, slice 2928).

Each record dispositions one named contract from the #14917 filing against
the evidence ladder in that issue (allegation -> source contract ->
red/negative reproducer -> exact-SHA tested fix -> qualified runtime
receipt -> independent scientific acceptance).  Source presence is never
promoted to ``VERIFIED`` by the ledger itself: :func:`verify_disposition`
recomputes every verdict from the evidence inventory supplied by the
caller, so a forged ``VERIFIED`` claim -- missing evidence, or a closure
residual beyond the *relative* tolerance -- is downgraded with reasons
instead of honoured.  Pure stdlib; no engine imports.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Set as AbstractSet
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

DEFAULT_RTOL = 1e-9


class DispositionLedgerError(Exception):
    """Base contract error for the disposition ledger."""


class LedgerTypeError(DispositionLedgerError, TypeError):
    """Container/scalar type mismatch or bool passed as numeric input."""


class LedgerValueError(DispositionLedgerError, ValueError):
    """Blank string, non-finite/overflow, out-of-domain, or duplicate input."""


class ClaimedStatus(Enum):
    """Disposition claimed by a ledger record (or recomputed by the verifier)."""

    VERIFIED = "VERIFIED"
    SOURCE_PRESENT_UNVERIFIED = "SOURCE_PRESENT_UNVERIFIED"
    GAP = "GAP"


def _require_finite_non_bool(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LedgerTypeError(
            f"{name} must be a real number, got {type(value).__name__}"
        )
    try:
        number = float(value)
    except OverflowError as exc:
        raise LedgerValueError(f"{name} must be finite, got overflow") from exc
    if not math.isfinite(number):
        raise LedgerValueError(f"{name} must be finite, got {number}")
    return 0.0 if number == 0.0 else number


def _require_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise LedgerTypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise LedgerValueError(f"{name} must be non-empty")
    return value


def _require_str_tuple(
    value: object, name: str, *, unique: bool = False
) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(value, tuple):
        raise LedgerTypeError(f"{name} must be a tuple of str")
    for item in value:
        _require_non_empty_str(item, f"{name} entry")
    if unique and len(set(value)) != len(value):
        raise LedgerValueError(f"{name} must not contain duplicates")
    return value


def _require_str_set(value: object, name: str) -> AbstractSet[str]:
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(
        value, AbstractSet
    ):
        raise LedgerTypeError(
            f"{name} must be a set of str, got {type(value).__name__}"
        )
    try:
        for item in value:
            _require_non_empty_str(item, f"{name} entry")
    except RecursionError as exc:
        raise LedgerValueError(f"{name} must not be recursive") from exc
    return value


@dataclass(frozen=True, slots=True)
class DispositionRecord:
    """One claim about a named contract, with its closure residual.

    ``closure_residual`` is compared against ``rtol * closure_scale`` (never
    a fixed absolute gate), so the check scales with the physical magnitude
    of the quantity it certifies.

    Raises:
        TypeError: If a field has the wrong type (including ``bool`` where a
            number is expected, or a bare ``str`` where evidence refs are
            expected).
        ValueError: If a string is empty, a number is non-finite, the
            residual is negative, or the scale is not positive.
    """

    claim_id: str
    contract_path: str
    claimed_status: ClaimedStatus
    evidence_refs: tuple[str, ...]
    residual_gap: str
    closure_residual: float
    closure_scale: float

    def __post_init__(self) -> None:
        _require_non_empty_str(self.claim_id, "claim_id")
        _require_non_empty_str(self.contract_path, "contract_path")
        if not isinstance(self.claimed_status, ClaimedStatus):
            raise LedgerTypeError(
                "claimed_status must be a ClaimedStatus, "
                f"got {type(self.claimed_status).__name__}"
            )
        _require_str_tuple(self.evidence_refs, "evidence_refs")
        if not isinstance(self.residual_gap, str):
            raise LedgerTypeError(
                f"residual_gap must be a str, got {type(self.residual_gap).__name__}"
            )
        residual = _require_finite_non_bool(self.closure_residual, "closure_residual")
        if residual < 0.0:
            raise LedgerValueError(f"closure_residual must be >= 0, got {residual}")
        scale = _require_finite_non_bool(self.closure_scale, "closure_scale")
        if scale <= 0.0:
            raise LedgerValueError(f"closure_scale must be > 0, got {scale}")
        object.__setattr__(self, "closure_residual", residual)
        object.__setattr__(self, "closure_scale", scale)


@dataclass(frozen=True, slots=True)
class VerifiedDisposition:
    """Verdict recomputed by :func:`verify_disposition` for one record."""

    claim_id: str
    verdict: ClaimedStatus
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_non_empty_str(self.claim_id, "claim_id")
        if not isinstance(self.verdict, ClaimedStatus):
            raise LedgerTypeError(
                f"verdict must be a ClaimedStatus, got {type(self.verdict).__name__}"
            )
        _require_str_tuple(self.reasons, "reasons", unique=True)
        if self.verdict is ClaimedStatus.VERIFIED and self.reasons:
            raise LedgerValueError("VERIFIED verdict must have no reasons")


@dataclass(frozen=True, slots=True)
class LedgerReport:
    """Recomputed verdicts for a whole ledger, plus forged-claim ids."""

    verdicts: tuple[VerifiedDisposition, ...]
    counts: Mapping[ClaimedStatus, int]
    forged_claim_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if isinstance(self.verdicts, str) or not isinstance(self.verdicts, tuple):
            raise LedgerTypeError("verdicts must be a tuple of VerifiedDisposition")
        for verdict in self.verdicts:
            if not isinstance(verdict, VerifiedDisposition):
                raise LedgerTypeError(
                    "verdicts must be VerifiedDisposition, "
                    f"got {type(verdict).__name__}"
                )
        claim_ids = [v.claim_id for v in self.verdicts]
        if len(set(claim_ids)) != len(claim_ids):
            raise LedgerValueError("verdicts must not contain duplicate claim_id")
        if isinstance(self.counts, (str, bytes, bytearray)) or not isinstance(
            self.counts, Mapping
        ):
            raise LedgerTypeError(
                f"counts must be a Mapping, got {type(self.counts).__name__}"
            )
        for key in self.counts:
            if not isinstance(key, ClaimedStatus):
                raise LedgerTypeError(
                    f"counts keys must be ClaimedStatus, got {type(key).__name__}"
                )
        if set(self.counts) != set(ClaimedStatus):
            raise LedgerValueError("counts must have exactly one key per ClaimedStatus")
        copied: dict[ClaimedStatus, int] = {}
        for status in ClaimedStatus:
            value = self.counts[status]
            if isinstance(value, bool) or not isinstance(value, int):
                raise LedgerTypeError(
                    f"counts[{status.name}] must be an int, got {type(value).__name__}"
                )
            if value < 0:
                raise LedgerValueError(
                    f"counts[{status.name}] must be >= 0, got {value}"
                )
            copied[status] = value
        tally: dict[ClaimedStatus, int] = dict.fromkeys(ClaimedStatus, 0)
        for verdict in self.verdicts:
            tally[verdict.verdict] += 1
        if copied != tally:
            raise LedgerValueError("counts must match verdict tallies")
        _require_str_tuple(self.forged_claim_ids, "forged_claim_ids", unique=True)
        by_id = {v.claim_id: v for v in self.verdicts}
        for forged_id in self.forged_claim_ids:
            found = by_id.get(forged_id)
            if found is None:
                raise LedgerValueError(
                    f"forged_claim_ids contains unknown id {forged_id!r}"
                )
            if found.verdict is ClaimedStatus.VERIFIED:
                raise LedgerValueError(f"forged_claim_ids id {forged_id!r} is VERIFIED")
        object.__setattr__(self, "counts", MappingProxyType(copied))


def _validate_rtol(rtol: object) -> float:
    value = _require_finite_non_bool(rtol, "rtol")
    if not 0.0 < value < 1.0:
        raise LedgerValueError(f"rtol must be in (0, 1), got {value}")
    return value


def _verify_disposition_checked(
    record: DispositionRecord,
    available_evidence: AbstractSet[str],
    available_contracts: AbstractSet[str],
    tolerance: float,
) -> VerifiedDisposition:
    if record.contract_path not in available_contracts:
        return VerifiedDisposition(
            record.claim_id, ClaimedStatus.GAP, ("contract_missing",)
        )
    if record.claimed_status is not ClaimedStatus.VERIFIED:
        return VerifiedDisposition(record.claim_id, record.claimed_status, ())
    reasons: list[str] = []
    if not record.evidence_refs or any(
        ref not in available_evidence for ref in record.evidence_refs
    ):
        reasons.append("evidence_missing")
    if record.closure_residual > tolerance * record.closure_scale:
        reasons.append("residual_exceeds_rtol")
    if reasons:
        return VerifiedDisposition(
            record.claim_id,
            ClaimedStatus.SOURCE_PRESENT_UNVERIFIED,
            tuple(reasons),
        )
    return VerifiedDisposition(record.claim_id, ClaimedStatus.VERIFIED, ())


def verify_disposition(
    record: DispositionRecord,
    *,
    available_evidence: AbstractSet[str],
    available_contracts: AbstractSet[str],
    rtol: float = DEFAULT_RTOL,
) -> VerifiedDisposition:
    """Recompute one record's verdict from the caller's evidence inventory.

    A ``VERIFIED`` claim survives only when the contract is present, every
    cited evidence ref is present, and the closure residual satisfies
    ``closure_residual <= rtol * closure_scale``.  Any shortfall downgrades
    it to ``SOURCE_PRESENT_UNVERIFIED`` (or ``GAP`` when the contract itself
    is absent) with the failing reasons named.  Non-VERIFIED claims are
    never upgraded.

    Raises:
        TypeError: If ``record`` is not a :class:`DispositionRecord` or
            ``rtol`` is not a real number.
        ValueError: If ``rtol`` is non-finite or outside ``(0, 1)``.
    """
    if not isinstance(record, DispositionRecord):
        raise LedgerTypeError(
            f"record must be a DispositionRecord, got {type(record).__name__}"
        )
    evidence = _require_str_set(available_evidence, "available_evidence")
    contracts = _require_str_set(available_contracts, "available_contracts")
    tolerance = _validate_rtol(rtol)
    return _verify_disposition_checked(record, evidence, contracts, tolerance)


def verify_ledger(
    records: Iterable[DispositionRecord],
    *,
    available_evidence: AbstractSet[str],
    available_contracts: AbstractSet[str],
    rtol: float = DEFAULT_RTOL,
) -> LedgerReport:
    """Recompute every verdict in ``records`` and flag forged VERIFIED claims.

    A claim is forged when it asserts ``VERIFIED`` but the recomputed verdict
    is anything else.
    """
    evidence = _require_str_set(available_evidence, "available_evidence")
    contracts = _require_str_set(available_contracts, "available_contracts")
    tolerance = _validate_rtol(rtol)
    if isinstance(records, (str, bytes, bytearray, Mapping)) or not isinstance(
        records, Iterable
    ):
        raise LedgerTypeError(
            f"records must be an iterable of DispositionRecord, got {type(records).__name__}"
        )
    try:
        records_tuple = tuple(records)
    except RecursionError as exc:
        raise LedgerValueError("records must not be recursive") from exc
    seen: set[str] = set()
    for rec in records_tuple:
        if not isinstance(rec, DispositionRecord):
            raise LedgerTypeError(
                f"records entries must be DispositionRecord, got {type(rec).__name__}"
            )
        if rec.claim_id in seen:
            raise LedgerValueError(f"duplicate claim_id: {rec.claim_id}")
        seen.add(rec.claim_id)
    verdicts = tuple(
        _verify_disposition_checked(rec, evidence, contracts, tolerance)
        for rec in records_tuple
    )
    counts: dict[ClaimedStatus, int] = dict.fromkeys(ClaimedStatus, 0)
    for verdict in verdicts:
        counts[verdict.verdict] += 1
    forged = tuple(
        record.claim_id
        for record, verdict in zip(records_tuple, verdicts, strict=True)
        if record.claimed_status is ClaimedStatus.VERIFIED
        and verdict.verdict is not ClaimedStatus.VERIFIED
    )
    return LedgerReport(verdicts=verdicts, counts=counts, forged_claim_ids=forged)


def default_stage2_ledger() -> tuple[DispositionRecord, ...]:
    """Ledger for the contracts named in the #14917 filing at filing time.

    Every entry is honestly ``SOURCE_PRESENT_UNVERIFIED``: the filing records
    source presence at its pinned SHA, not runtime qualification, and each
    ``residual_gap`` names the proof still owed under the evidence ladder.
    """
    unverified = ClaimedStatus.SOURCE_PRESENT_UNVERIFIED
    return (
        DispositionRecord(
            claim_id="N1-TANGENT-K",
            contract_path="src/shared/python/loop_nullspace/tangent_linearization.py",
            claimed_status=unverified,
            evidence_refs=(),
            residual_gap="spatial/free-flyer k>1 runtime qualification not yet run",
            closure_residual=0.0,
            closure_scale=1.0,
        ),
        DispositionRecord(
            claim_id="N1-VARIANCE-EVENT",
            contract_path="src/shared/python/loop_nullspace/variance_propagation.py",
            claimed_status=unverified,
            evidence_refs=(),
            residual_gap="consumer-chain wiring from event_outcome_rows not yet verified",
            closure_residual=0.0,
            closure_scale=1.0,
        ),
        DispositionRecord(
            claim_id="N2-MUSCLE-HULL",
            contract_path="src/shared/python/loop_nullspace/muscle_fiber.py",
            claimed_status=unverified,
            evidence_refs=(),
            residual_gap="one LP optimum is not a certificate of all fixed coordinates",
            closure_residual=0.0,
            closure_scale=1.0,
        ),
        DispositionRecord(
            claim_id="N2-CV-NAN",
            contract_path="src/shared/python/perturbation/statistics.py",
            claimed_status=unverified,
            evidence_refs=(),
            residual_gap="signed-angle domain behaviour still under review",
            closure_residual=0.0,
            closure_scale=1.0,
        ),
        DispositionRecord(
            claim_id="N2-CROSS-ENGINE-CV",
            contract_path="src/shared/python/analysis/cross_engine.py",
            claimed_status=unverified,
            evidence_refs=(),
            residual_gap="robustness propagation not re-qualified at current SHA",
            closure_residual=0.0,
            closure_scale=1.0,
        ),
        DispositionRecord(
            claim_id="N4-ALLOCATOR-SHIM",
            contract_path="src/shared/python/loop_nullspace/allocation.py",
            claimed_status=unverified,
            evidence_refs=(),
            residual_gap="public allocator compatibility shims must be preserved, not deleted",
            closure_residual=0.0,
            closure_scale=1.0,
        ),
    )
