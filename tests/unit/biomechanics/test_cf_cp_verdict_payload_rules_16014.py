"""A WP-4 verdict must re-derive the gate's rules, not only its thresholds (#16014).

``QualificationGateResult.__post_init__`` exists to stop a hand-built payload
certifying a qualification the evaluator could never produce. Measured on
``4063ac0f457`` it re-derives three of the gate's rules and silently drops two:

* the WP-2 closure pair. ``evaluate_wp2_qualification_gate`` refuses
  ``residual 14.0`` on ``denominator 120.0`` — a 0.117 relative residual against
  the 0.02 budget it publishes beside the verdict — yet the same telemetry
  published from a ``passed=True`` payload attests cleanly, because
  ``_pass_claim_matches_its_payload`` re-reads the ``"resolved"`` *label* and
  never re-derives the pair that produces it. The docstring's claim that the
  rule was "pushed one object downstream" holds only for the string.
* non-negativity. The gate records ``attrition_rate is negative: -1.0`` as a
  violation; a verdict publishes the same reading as a qualified pass, since
  ``-1.0 > 0.15`` is false.
* the provenance it already promises. Only ``bounds_source["record"]`` is
  checked, so a verdict may omit ``budget`` and ``kappa_cv_definition``
  entirely, or set them to ``cf_cp_inference`` (a sibling budget in the same
  record, with different numbers) and "Cohen's kappa agreement between raters"
  — the exact referent ``KAPPA_CV_DEFINITION`` documents as ruled out. The
  payload then exports ``sweep_executed: true`` while misstating what judged it.

The gate is used as the oracle below rather than a hand-written expectation:
each row asserts what the real evaluator decides and then requires the verdict
to decide the same thing about identical telemetry, so the control cannot be
looser than the gate without going red, or tighter than the gate without the
accepted-boundary rows going red.
"""

from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from src.shared.python.biomechanics.cf_cp_perturbation import (
    CF_CP_BUDGET,
    KAPPA_CV_DEFINITION,
    KAPPA_CV_PRODUCERS,
    MODEL_SCENARIO_PROVENANCE,
    WP2_CLOSURE_RELATIVE_RESIDUAL,
    H2PerturbationSweepReport,
    QualificationBounds,
    QualificationGateResult,
    QualificationInput,
    evaluate_wp2_qualification_gate,
    export_model_scenario_dict,
    run_gated_h2_radius_lock_sweep,
)
from tests.unit.biomechanics.cf_cp_report import report_for_kappa_h
from src.shared.python.biomechanics.cf_cp_uncertainty_ledger import (
    ObservableUncertaintySummary,
)

#: The gate refuses a ``kappa_cv`` whose WP-2 producer does not resolve, and
#: #16029 is unmerged here, so the qualified path runs with that producer
#: stood in (``conftest.kappa_producer_on_branch``).
pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("kappa_producer_on_branch")]

_KAPPA_SOURCE = KAPPA_CV_PRODUCERS[0]
#: The WP-2 ``kappa_h`` record the 0.10 ratio recomputes from (std / mean),
#: because the gate no longer credits a ratio typed beside the producer name.
_KAPPA_H = ObservableUncertaintySummary(1.0, 0.10, 0.8, 1.2, 50)
#: Telemetry that genuinely qualifies under the recorded budget.
_BASE_TELEMETRY: dict[str, object] = {
    "power_balance_residual_j": 2.0,
    "attrition_rate": 0.05,
    "kappa_cv": 0.10,
    "work_denominator_j": 120.0,
    "work_ledger_status": "resolved",
    "kappa_cv_source": _KAPPA_SOURCE,
    "kappa_h_summary": report_for_kappa_h(_KAPPA_H),
}
_QUALIFYING = QualificationInput(**_BASE_TELEMETRY)  # type: ignore[arg-type]


def _gate_for(**overrides: object) -> QualificationGateResult:
    """Run the real evaluator on telemetry with the named fields replaced."""
    payload = dict(_BASE_TELEMETRY)
    payload.update(overrides)
    return evaluate_wp2_qualification_gate(
        QualificationInput(**payload),  # type: ignore[arg-type]
        QualificationBounds(),
    )


def _rebuild(
    gate: QualificationGateResult, **overrides: object
) -> QualificationGateResult:
    """Reconstruct a gate payload by hand, with the named fields replaced."""
    payload = asdict(gate)
    payload.update(overrides)
    return QualificationGateResult(**payload)  # type: ignore[arg-type]


def _certified_as_qualified(gate: QualificationGateResult) -> QualificationGateResult:
    """Hand-build the same payload as a pass, keeping its own telemetry."""
    return _rebuild(gate, passed=True, gate_status="qualified", violations=())


# ---------------------------------------------------------------------------
# The closure pair the gate derives "resolved" from
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("residual", "denominator", "qualifies"),
    [
        (2.0, 120.0, True),  # 0.0167 relative
        (2.4, 120.0, True),  # exactly the 0.02 budget
        (0.0, 10.0, True),  # zero residual on the recorded denominator floor
        (14.0, 120.0, False),  # 0.117 relative, every ceiling still inside
        (2.0, 20.0, False),  # 0.10 relative, denominator above the floor
    ],
)
def test_the_verdict_re_derives_the_closure_pair_the_gate_applied(
    residual: float, denominator: float, qualifies: bool
) -> None:
    """A pass may not certify a ``resolved`` status its own numbers disprove.

    The 14 J / 120 J row is the measured fail-open: it breaches the closure
    contract and nothing else, so under the head's rules the verdict accepted a
    relative residual nearly six times the budget it publishes beside it.
    """
    gate = _gate_for(power_balance_residual_j=residual, work_denominator_j=denominator)
    closure_only = [v for v in gate.violations if "closure contract" in v]
    assert gate.passed is qualifies
    if qualifies:
        assert not closure_only
        assert _certified_as_qualified(gate).passed is True
    else:
        assert len(closure_only) == 1, gate.violations
        with pytest.raises(ValueError, match="work_ledger_status"):
            _certified_as_qualified(gate)


def test_a_qualified_report_cannot_export_a_status_the_gate_refused() -> None:
    """The artefact that carries the lie is the export, not the object.

    Rows from a genuine sweep are paired with a verdict hand-certified over
    telemetry the evaluator blocks, so ``sweep_executed`` would ship true on a
    qualification the same payload cannot support.
    """
    rows = run_gated_h2_radius_lock_sweep(_QUALIFYING, QualificationBounds()).samples
    assert len(rows) == 9
    with pytest.raises(ValueError, match="closure contract"):
        spoofed = _certified_as_qualified(_gate_for(power_balance_residual_j=14.0))
        export_model_scenario_dict(
            H2PerturbationSweepReport(MODEL_SCENARIO_PROVENANCE, spoofed, rows)
        )


# ---------------------------------------------------------------------------
# Non-negativity of the governed readings
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("field", "reading"),
    [
        ("power_balance_residual_j", -0.5),
        ("attrition_rate", -1.0),
        ("kappa_cv", -1.0),
    ],
)
def test_the_verdict_re_derives_the_sign_rule_the_gate_applied(
    field: str, reading: float
) -> None:
    """A ceiling is two-sided: the gate refuses a negative reading, so must this.

    Each row is the minimal legal neighbour of a passing payload — inside every
    ceiling, and for the residual row inside the closure pair too — so only the
    sign rule can refuse it. Measured at the head, all three constructed.
    """
    gate = _gate_for(**{field: reading})
    assert gate.passed is False
    assert [v for v in gate.violations if "is negative" in v], gate.violations
    with pytest.raises(ValueError, match=field):
        _certified_as_qualified(gate)


# ---------------------------------------------------------------------------
# The provenance the verdict publishes about itself
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("key", "spoofed"),
    [
        (
            "budget",
            "cf_cp_inference",
        ),  # a real sibling budget in the same record, other numbers
        (
            "kappa_cv_definition",
            "Cohen's kappa agreement between raters",
        ),  # the referent KAPPA_CV_DEFINITION rules out
    ],
)
def test_a_verdict_cannot_misstate_the_provenance_it_publishes(
    key: str, spoofed: str
) -> None:
    """Naming a contract that never judged the payload is a provenance lie.

    The ceilings themselves stay the registered ``cf_cp_qualification`` ones, so
    no threshold check fires; only the attribution is wrong, which is exactly
    why an audit reading the export cannot spot it.
    """
    provenance = dict(_gate_for().bounds_source)
    provenance[key] = spoofed
    with pytest.raises(ValueError, match=key):
        _rebuild(_gate_for(), bounds_source=provenance)


@pytest.mark.parametrize("omitted", ["budget", "kappa_cv_definition"])
def test_a_verdict_cannot_omit_the_provenance_it_claims_to_carry(omitted: str) -> None:
    """Presence of ``record`` alone was the rule, so the other two are optional."""
    provenance = dict(_gate_for().bounds_source)
    del provenance[omitted]
    with pytest.raises(ValueError, match=omitted):
        _rebuild(_gate_for(), bounds_source=provenance)


def test_a_blocked_verdict_is_held_to_the_same_provenance() -> None:
    """A refusal misattributes just as loudly, and is exported the same way."""
    blocked = _gate_for(work_ledger_status="closure_violation")
    assert blocked.passed is False
    provenance = dict(blocked.bounds_source)
    provenance["budget"] = "cf_cp_inference"
    with pytest.raises(ValueError, match="budget"):
        _rebuild(blocked, bounds_source=provenance)


# ---------------------------------------------------------------------------
# Accepted boundary: the control must not veto the real producer
# ---------------------------------------------------------------------------
def test_the_evaluators_own_verdict_still_round_trips_and_exports() -> None:
    """Nothing a genuine qualified run publishes changes behaviour."""
    gate = _gate_for()
    assert gate.passed is True
    rebuilt = _certified_as_qualified(gate)
    assert rebuilt.bounds_source["budget"] == CF_CP_BUDGET
    assert rebuilt.bounds_source["kappa_cv_definition"] == KAPPA_CV_DEFINITION
    assert rebuilt.applied_bounds["closure_relative_residual"] == pytest.approx(
        WP2_CLOSURE_RELATIVE_RESIDUAL
    )


def test_the_full_sweep_still_produces_nine_attestable_rows() -> None:
    """The public path is untouched and serialises under ``allow_nan=False``."""
    report = run_gated_h2_radius_lock_sweep(_QUALIFYING, QualificationBounds())
    payload = export_model_scenario_dict(report)
    assert payload["sweep_executed"] is True
    assert len(payload["samples"]) == 9
    assert json.dumps(payload, allow_nan=False)


def test_a_blocked_verdict_keeps_publishing_the_telemetry_it_rejected() -> None:
    """Directional pass-consistency survives: refusals still publish breaches."""
    blocked = _gate_for(kappa_cv=5.0, work_ledger_status="closure_violation")
    assert blocked.passed is False
    rebuilt = QualificationGateResult(**asdict(blocked))  # type: ignore[arg-type]
    assert rebuilt.evaluated_inputs["kappa_cv"] == pytest.approx(5.0)
    assert rebuilt.violations == blocked.violations
