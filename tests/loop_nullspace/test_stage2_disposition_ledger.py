"""N0 disposition-ledger tests for Stage-2 epic #14917 (slice 2928).

The ledger must never promote source presence to verified evidence: the
verifier recomputes every verdict from the evidence inventory, so a forged
VERIFIED claim (missing evidence, or a closure residual beyond the relative
tolerance) is downgraded rather than honoured.
"""

from __future__ import annotations

import pytest

from src.shared.python.loop_nullspace.stage2_disposition_ledger import (
    ClaimedStatus,
    DispositionRecord,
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
