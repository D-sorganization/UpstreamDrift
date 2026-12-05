"""The WP-4 gate must re-derive WP-2's verdict, not accept it on assertion.

The #16031 review's blocker was that this is "not a WP-2 qualification gate":
no module import ties it to the ledger, and a hand-typed ``"resolved"`` was
enough to qualify. #16031 head ``ce276edd84`` made the status required and
numeric telemetry typed, but an inconsistent ``"resolved"`` still passed, and
statuses the ledger can never emit ("unresolved", "banana") were accepted as
ordinary gate violations instead of caller errors. This pins the fix: the
status vocabulary is WP-2's, and a ``"resolved"`` claim is re-checked against
the same telemetry pair WP-2 derives it from (mirrors at head 980379181d).
"""

from __future__ import annotations

import pytest

from src.shared.python.biomechanics.cf_cp_perturbation import (
    KAPPA_CV_PRODUCERS,
    WP2_CLOSURE_RELATIVE_RESIDUAL,
    WP2_WORK_FLOOR_J,
    WP2_WORK_STATUSES,
    QualificationBounds,
    QualificationInput,
    evaluate_wp2_qualification_gate,
)
from tests.unit.biomechanics.cf_cp_report import report_for_kappa_h
from src.shared.python.biomechanics.cf_cp_uncertainty_ledger import (
    ObservableUncertaintySummary,
)

#: The gate refuses a ``kappa_cv`` whose WP-2 producer does not resolve, and
#: #16029 is unmerged here, so the qualified path runs with that producer
#: stood in (``conftest.kappa_producer_on_branch``).
pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("kappa_producer_on_branch")]


#: The WP-2 ``kappa_h`` record the 0.10 ratio recomputes from (std / mean),
#: because the gate no longer credits a ratio typed beside the producer name.
_KAPPA_H = ObservableUncertaintySummary(1.0, 0.10, 0.8, 1.2, 50)


def _consistent(
    residual: float = 2.0,
    denom: float = 120.0,
    kappa_cv_source: str = KAPPA_CV_PRODUCERS[0],
) -> QualificationInput:
    """Telemetry pair that genuinely satisfies WP-2's closure contract.

    The kappa reading names a registered producer and carries the
    ``kappa_h`` summary it recomputes from; a prose or blank attribution, or a
    bare ratio, is no qualification evidence.
    """
    return QualificationInput(
        residual,
        0.05,
        0.10,
        denom,
        "resolved",
        kappa_cv_source=kappa_cv_source,
        kappa_h_summary=report_for_kappa_h(_KAPPA_H),
    )


def test_wp2_contract_constants_mirror_the_ledger() -> None:
    """The vocabulary and budgets are WP-2's, pinned to its branch head."""
    assert WP2_WORK_STATUSES == (
        "resolved",
        "below_resolution_floor",
        "closure_violation",
    )
    assert pytest.approx(0.02) == WP2_CLOSURE_RELATIVE_RESIDUAL
    assert pytest.approx(1.0) == WP2_WORK_FLOOR_J


@pytest.mark.parametrize("alien", ["banana", "OK", "unresolved", "RESOLVED", 7])
def test_alien_ledger_status_is_a_construction_error(alien: object) -> None:
    """A status WP-2 can never emit is a caller bug, not a gate violation."""
    with pytest.raises(ValueError, match="work_ledger_status"):
        QualificationInput(2.0, 0.05, 0.10, 120.0, alien)  # type: ignore[arg-type]


def test_resolved_claim_contradicting_its_telemetry_is_blocked() -> None:
    """The review's core path: hand-typed 'resolved' over a non-closed ledger."""
    # 9 J on 120 J is 7.5 % relative — inside the 15 J absolute bound,
    # outside WP-2's 2 % registered closure budget.
    gate = evaluate_wp2_qualification_gate(
        _consistent(9.0, 120.0), QualificationBounds()
    )
    assert gate.passed is False
    assert any("contradicts" in item for item in gate.violations)
    assert not any("power_balance_residual_j (" in item for item in gate.violations)


def test_resolved_below_the_work_floor_is_contradictory() -> None:
    """WP-2 can only say 'resolved' at or above the registered floor."""
    # Default bounds: the 0.1 J floor this test used to pass is now refused at
    # construction, since a denominator floor a caller may drop to 0.1 J is
    # precisely the loosening #16031 review named. The assertion below does not
    # need that bypass — it only needs the closure contract to fire.
    gate = evaluate_wp2_qualification_gate(_consistent(0.0, 0.5), QualificationBounds())
    assert gate.passed is False
    assert any("contradicts" in item for item in gate.violations)


def test_consistent_resolved_qualifies() -> None:
    """A ledger pair that really closes still passes — no new veto invented."""
    gate = evaluate_wp2_qualification_gate(_consistent(), QualificationBounds())
    assert gate.passed is True
    assert gate.violations == ()


def test_non_resolved_statuses_block_without_pretending_to_be_consistent() -> None:
    """closure_violation / below_resolution_floor stay non-qualifying."""
    for status in ("closure_violation", "below_resolution_floor"):
        gate = evaluate_wp2_qualification_gate(
            QualificationInput(2.0, 0.05, 0.10, 120.0, status), QualificationBounds()
        )
        assert gate.passed is False
        assert any("work_ledger_status" in item for item in gate.violations)


def test_applied_bounds_publish_the_contract_that_judged() -> None:
    """The re-derived closure check is visible in the exported verdict."""
    gate = evaluate_wp2_qualification_gate(_consistent(9.0, 120.0))
    payload = gate.to_dict()
    assert payload["applied_bounds"]["closure_relative_residual"] == pytest.approx(
        WP2_CLOSURE_RELATIVE_RESIDUAL
    )
    assert payload["applied_bounds"]["work_floor_j"] == pytest.approx(WP2_WORK_FLOOR_J)


def test_a_named_producer_qualifies_the_consistent_case_once_it_resolves() -> None:
    """A registered producer that resolves credits the reading.

    The absent case is refused outright; see
    ``test_cf_cp_gate_review_findings_16014``.
    """
    gate = evaluate_wp2_qualification_gate(_consistent(), QualificationBounds())
    assert gate.passed is True
    assert gate.to_dict()["evaluated_inputs"]["kappa_cv_producer_importable"] is True


def test_a_blank_or_prose_attribution_blocks_the_consistent_case() -> None:
    for claim in ("", "   ", "WP-2 said so"):
        gate = evaluate_wp2_qualification_gate(
            _consistent(kappa_cv_source=claim), QualificationBounds()
        )
        assert gate.passed is False
        assert any("kappa_cv" in item for item in gate.violations), claim
