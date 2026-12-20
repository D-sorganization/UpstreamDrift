"""N0 disposition-ledger tests for Stage-2 epic #14917 (slice 2928).

The ledger must never promote source presence to verified evidence: the
verifier recomputes every verdict from the evidence inventory, so a forged
VERIFIED claim (missing evidence, or a closure residual beyond the relative
tolerance) is downgraded rather than honoured.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Set as AbstractSet
from types import MappingProxyType

import pytest

from src.shared.python.loop_nullspace.stage2_disposition_ledger import (
    ClaimedStatus,
    DispositionLedgerError,
    DispositionRecord,
    LedgerReport,
    LedgerTypeError,
    LedgerValueError,
    VerifiedDisposition,
    default_stage2_ledger,
    verify_disposition,
    verify_ledger,
)

pytestmark = pytest.mark.unit

CONTRACT = "src/shared/python/loop_nullspace/tangent_linearization.py"
EVIDENCE = "tests/loop_nullspace/test_tangent_linearization.py"


def _record(**overrides: object) -> DispositionRecord:
    kwargs: dict[str, object] = {
        "claim_id": "N1-TANGENT-K",
        "contract_path": CONTRACT,
        "claimed_status": ClaimedStatus.VERIFIED,
        "evidence_refs": (EVIDENCE,),
        "residual_gap": "",
        "closure_residual": 1e-12,
        "closure_scale": 1.0,
    }
    kwargs.update(overrides)
    return DispositionRecord(**kwargs)  # type: ignore[arg-type]


def test_verified_record_passes_when_evidence_and_residual_check_out() -> None:
    verdict = verify_disposition(
        _record(), available_evidence={EVIDENCE}, available_contracts={CONTRACT}
    )
    assert verdict.verdict is ClaimedStatus.VERIFIED
    assert verdict.reasons == ()


def test_forged_verified_claim_without_evidence_is_downgraded() -> None:
    verdict = verify_disposition(
        _record(evidence_refs=()),
        available_evidence=set(),
        available_contracts={CONTRACT},
    )
    assert verdict.verdict is ClaimedStatus.SOURCE_PRESENT_UNVERIFIED
    assert "evidence_missing" in verdict.reasons


def test_forged_verified_claim_with_unknown_evidence_is_downgraded() -> None:
    verdict = verify_disposition(
        _record(),
        available_evidence={"tests/somewhere_else.py"},
        available_contracts={CONTRACT},
    )
    assert verdict.verdict is ClaimedStatus.SOURCE_PRESENT_UNVERIFIED
    assert verdict.reasons == ("evidence_missing",)


def test_residual_beyond_relative_tolerance_is_downgraded() -> None:
    # Absolute residual 2e-6 would pass a fixed 1e-5 gate but exceeds
    # rtol * scale = 1e-9 * 1e3 = 1e-6, so relative tolerance must bite.
    verdict = verify_disposition(
        _record(closure_residual=2e-6, closure_scale=1e3),
        available_evidence={EVIDENCE},
        available_contracts={CONTRACT},
    )
    assert verdict.verdict is ClaimedStatus.SOURCE_PRESENT_UNVERIFIED
    assert "residual_exceeds_rtol" in verdict.reasons


def test_residual_within_relative_tolerance_passes() -> None:
    verdict = verify_disposition(
        _record(closure_residual=5e-7, closure_scale=1e3),
        available_evidence={EVIDENCE},
        available_contracts={CONTRACT},
    )
    assert verdict.verdict is ClaimedStatus.VERIFIED


def test_missing_contract_is_a_gap_not_verified() -> None:
    verdict = verify_disposition(
        _record(), available_evidence={EVIDENCE}, available_contracts=set()
    )
    assert verdict.verdict is ClaimedStatus.GAP
    assert "contract_missing" in verdict.reasons


def test_unverified_claim_is_never_upgraded_by_verifier() -> None:
    verdict = verify_disposition(
        _record(claimed_status=ClaimedStatus.SOURCE_PRESENT_UNVERIFIED),
        available_evidence={EVIDENCE},
        available_contracts={CONTRACT},
    )
    assert verdict.verdict is ClaimedStatus.SOURCE_PRESENT_UNVERIFIED
    assert verdict.reasons == ()


def test_ledger_report_flags_forged_claims() -> None:
    forged = _record(evidence_refs=())
    honest = _record(claim_id="N1-VARIANCE-EVENT")
    report = verify_ledger(
        (forged, honest),
        available_evidence={EVIDENCE},
        available_contracts={CONTRACT},
    )
    assert report.forged_claim_ids == ("N1-TANGENT-K",)
    assert report.counts[ClaimedStatus.VERIFIED] == 1
    assert report.counts[ClaimedStatus.SOURCE_PRESENT_UNVERIFIED] == 1


def test_default_ledger_covers_named_contracts_without_claiming_verified() -> None:
    ledger = default_stage2_ledger()
    ids = {record.claim_id for record in ledger}
    assert ids == {
        "N1-TANGENT-K",
        "N1-VARIANCE-EVENT",
        "N2-MUSCLE-HULL",
        "N2-CV-NAN",
        "N2-CROSS-ENGINE-CV",
        "N4-ALLOCATOR-SHIM",
    }
    # Source presence alone is not runtime proof (evidence ladder, #14917).
    assert all(
        record.claimed_status is ClaimedStatus.SOURCE_PRESENT_UNVERIFIED
        for record in ledger
    )
    assert all(record.residual_gap for record in ledger)


@pytest.mark.parametrize(
    "overrides",
    [
        {"claim_id": ""},
        {"claim_id": 7},
        {"contract_path": ""},
        {"claimed_status": "VERIFIED"},
        {"evidence_refs": "tests/x.py"},
        {"evidence_refs": ("",)},
        {"evidence_refs": (1,)},
        {"residual_gap": None},
        {"closure_residual": float("nan")},
        {"closure_residual": float("inf")},
        {"closure_residual": -1.0},
        {"closure_residual": True},
        {"closure_residual": "1e-12"},
        {"closure_scale": 0.0},
        {"closure_scale": -1.0},
        {"closure_scale": float("nan")},
        {"closure_scale": False},
    ],
)
def test_record_rejects_invalid_inputs(overrides: dict[str, object]) -> None:
    with pytest.raises((ValueError, TypeError)):
        _record(**overrides)


@pytest.mark.parametrize(
    "bad_rtol", [0.0, -1e-9, 1.0, float("nan"), float("inf"), True, "1e-9"]
)
def test_verifier_rejects_invalid_rtol(bad_rtol: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        verify_disposition(
            _record(),
            available_evidence={EVIDENCE},
            available_contracts={CONTRACT},
            rtol=bad_rtol,  # type: ignore[arg-type]
        )


class _RecursiveSet(AbstractSet[str]):
    def __contains__(self, x: object) -> bool:
        return False

    def __iter__(self) -> Iterator[str]:
        yield from self

    def __len__(self) -> int:
        return 1


def test_p0_2_exact_str_substring_repro_fails_closed() -> None:
    rec = DispositionRecord("C1", "py", ClaimedStatus.VERIFIED, ("a",), "", 0.0, 1.0)
    with pytest.raises(LedgerTypeError):
        verify_disposition(
            rec,
            available_evidence="tests/alpha.py",  # type: ignore[arg-type]
            available_contracts="src/foo.py",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "bad_inv",
    [
        CONTRACT,
        b"src/foo.py",
        bytearray(b"a"),
        {CONTRACT: 1},
        [CONTRACT],
        (CONTRACT,),
        None,
        7,
    ],
)
def test_p0_2_rejects_non_set_inventories_including_early_return_paths(
    bad_inv: object,
) -> None:
    gap_rec = _record(claimed_status=ClaimedStatus.GAP)
    with pytest.raises(LedgerTypeError):
        verify_disposition(
            gap_rec,
            available_evidence=bad_inv,  # type: ignore[arg-type]
            available_contracts={CONTRACT},
        )
    with pytest.raises(LedgerTypeError):
        verify_disposition(
            _record(),
            available_evidence={EVIDENCE},
            available_contracts=bad_inv,  # type: ignore[arg-type]
        )
    with pytest.raises(LedgerTypeError):
        verify_ledger(
            (gap_rec,),
            available_evidence=bad_inv,  # type: ignore[arg-type]
            available_contracts={CONTRACT},
        )


def test_p0_2_rejects_bad_set_members_and_recursive_containers() -> None:
    with pytest.raises(LedgerTypeError):
        verify_disposition(
            _record(),
            available_evidence={123},  # type: ignore[arg-type]
            available_contracts={CONTRACT},
        )
    with pytest.raises(LedgerValueError):
        verify_disposition(
            _record(), available_evidence={"   "}, available_contracts={CONTRACT}
        )
    with pytest.raises(LedgerValueError):
        verify_disposition(
            _record(),
            available_evidence=_RecursiveSet(),
            available_contracts={CONTRACT},
        )


def test_p1_1_ledger_report_counts_is_immutable_mapping_proxy() -> None:
    report = verify_ledger(
        (_record(),), available_evidence={EVIDENCE}, available_contracts={CONTRACT}
    )
    assert isinstance(report.counts, MappingProxyType)
    with pytest.raises(TypeError):
        report.counts[ClaimedStatus.VERIFIED] = 999  # type: ignore[index]
    raw_counts = {
        ClaimedStatus.VERIFIED: 1,
        ClaimedStatus.SOURCE_PRESENT_UNVERIFIED: 0,
        ClaimedStatus.GAP: 0,
    }
    direct = LedgerReport(
        verdicts=report.verdicts, counts=raw_counts, forged_claim_ids=()
    )
    raw_counts[ClaimedStatus.VERIFIED] = 77
    assert direct.counts[ClaimedStatus.VERIFIED] == 1


def test_p1_2_verify_ledger_handles_generators_and_rejects_duplicate_claim_ids() -> (
    None
):
    gen = (
        r for r in (_record(claim_id="C-1"), _record(claim_id="C-2", evidence_refs=()))
    )
    report = verify_ledger(
        gen, available_evidence={EVIDENCE}, available_contracts={CONTRACT}
    )
    assert report.forged_claim_ids == ("C-2",)
    assert report.counts[ClaimedStatus.VERIFIED] == 1
    with pytest.raises(LedgerValueError, match="duplicate"):
        verify_ledger(
            (_record(claim_id="DUP"), _record(claim_id="DUP")),
            available_evidence={EVIDENCE},
            available_contracts={CONTRACT},
        )
    for bad_records in ("not-records", {CONTRACT: _record()}):
        with pytest.raises(LedgerTypeError):
            verify_ledger(
                bad_records,  # type: ignore[arg-type]
                available_evidence={EVIDENCE},
                available_contracts={CONTRACT},
            )


def test_p1_3_dto_post_init_invariants() -> None:
    with pytest.raises(LedgerValueError):
        VerifiedDisposition("", ClaimedStatus.GAP, ("contract_missing",))
    with pytest.raises(LedgerValueError):
        VerifiedDisposition("   ", ClaimedStatus.GAP, ("contract_missing",))
    with pytest.raises(LedgerTypeError):
        VerifiedDisposition("C-1", "VERIFIED", ())  # type: ignore[arg-type]
    with pytest.raises(LedgerTypeError):
        VerifiedDisposition("C-1", ClaimedStatus.GAP, "contract_missing")  # type: ignore[arg-type]
    with pytest.raises(LedgerValueError):
        VerifiedDisposition("C-1", ClaimedStatus.VERIFIED, ("evidence_missing",))
    with pytest.raises(LedgerValueError):
        VerifiedDisposition("C-1", ClaimedStatus.GAP, ("dup", "dup"))
    ok_v = VerifiedDisposition("C-1", ClaimedStatus.VERIFIED, ())
    zero_counts = dict.fromkeys(ClaimedStatus, 0)
    with pytest.raises(LedgerValueError):
        LedgerReport(verdicts=(ok_v,), counts=zero_counts, forged_claim_ids=())
    with pytest.raises(LedgerValueError):
        LedgerReport(
            verdicts=(ok_v,),
            counts={**zero_counts, ClaimedStatus.GAP: 1},
            forged_claim_ids=(),
        )
    with pytest.raises(LedgerTypeError):
        LedgerReport(
            verdicts=(ok_v,),
            counts={**zero_counts, ClaimedStatus.VERIFIED: True},
            forged_claim_ids=(),
        )
    with pytest.raises(LedgerValueError):
        LedgerReport(
            verdicts=(ok_v,),
            counts={**zero_counts, ClaimedStatus.VERIFIED: 1},
            forged_claim_ids=("C-1",),
        )


@pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
def test_p1_4_rejects_empty_and_whitespace_strings(blank: str) -> None:
    with pytest.raises(LedgerValueError):
        _record(claim_id=blank)
    with pytest.raises(LedgerValueError):
        _record(contract_path=blank)
    with pytest.raises(LedgerValueError):
        _record(evidence_refs=(blank,))


@pytest.mark.parametrize(
    "bad_num",
    [10**400, -(10**400), float("nan"), float("inf"), float("-inf")],
)
def test_p1_4_non_finite_and_overflow_raise_ledger_value_error(
    bad_num: float | int,
) -> None:
    with pytest.raises(LedgerValueError):
        _record(closure_residual=bad_num)
    with pytest.raises(LedgerValueError):
        _record(closure_scale=bad_num)
    with pytest.raises(LedgerValueError):
        verify_disposition(
            _record(),
            available_evidence={EVIDENCE},
            available_contracts={CONTRACT},
            rtol=bad_num,
        )


def test_numeric_boundaries_bool_vs_int_and_canonical_floats() -> None:
    rec = _record(closure_residual=-0.0, closure_scale=2)
    assert math.copysign(1.0, rec.closure_residual) == 1.0
    assert type(rec.closure_scale) is float
    assert (
        verify_disposition(
            _record(closure_residual=1e-9, closure_scale=1.0),
            available_evidence={EVIDENCE},
            available_contracts={CONTRACT},
            rtol=1e-9,
        ).verdict
        is ClaimedStatus.VERIFIED
    )
    for bad_type in (True, False, 1 + 0j, "0.0", None):
        with pytest.raises(LedgerTypeError):
            _record(closure_residual=bad_type)
        with pytest.raises(LedgerTypeError):
            verify_disposition(
                _record(),
                available_evidence={EVIDENCE},
                available_contracts={CONTRACT},
                rtol=bad_type,  # type: ignore[arg-type]
            )
    for bad_rtol in (0.0, 1.0, -1e-9, 1.5):
        with pytest.raises(LedgerValueError):
            verify_disposition(
                _record(),
                available_evidence={EVIDENCE},
                available_contracts={CONTRACT},
                rtol=bad_rtol,
            )
    assert issubclass(LedgerTypeError, (DispositionLedgerError, TypeError))
    assert issubclass(LedgerValueError, (DispositionLedgerError, ValueError))
