"""A WP-4 verdict must attest to the record it names, not just mention it (#16014).

Head ``f6875f472f`` requires every ``QualificationGateResult`` to carry
non-empty ``applied_bounds`` and a ``bounds_source["record"]`` naming
``parity_tolerances.yaml``. Driving the shipped class showed that control
checks the *presence* of provenance and never its *content*, so four routes to
a qualification that consulted nothing survived:

* a verdict publishing the review's own bought thresholds
  (``QualificationBounds(1e18, 1.0, 1e18, 1e-9)``, which the record refuses)
  is accepted as long as it also names the record it never read;
* ``{"whatever": 1.0}`` satisfies "name the thresholds", so three of the four
  governed numbers can be omitted entirely;
* ``passed=True`` can be published beside telemetry that breaches the very
  bounds travelling with it, or beside a ``closure_violation`` status;
* a report wrapping a qualified gate with no rows exports
  ``sweep_executed: true, samples: []`` — a sweep that ran and produced nothing.

Every case below is measured on ``f6875f472f`` by constructing the exported
object. The last section is the accepted-boundary half: tightening, real
evaluation and genuinely blocked verdicts must keep working, or the new
invariant is a veto on the sweep rather than a control on the payload.
"""

from __future__ import annotations

from dataclasses import asdict

import pytest

from src.config.parity_tolerances_loader import ParityToleranceError
from src.shared.python.biomechanics.cf_cp_perturbation import (
    KAPPA_CV_PRODUCERS,
    MODEL_SCENARIO_PROVENANCE,
    WP2_CLOSURE_RELATIVE_RESIDUAL,
    WP2_WORK_FLOOR_J,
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
_QUALIFYING = QualificationInput(
    2.0,
    0.05,
    0.10,
    120.0,
    "resolved",
    _KAPPA_SOURCE,
    kappa_h_summary=report_for_kappa_h(_KAPPA_H),
)


def _qualified_verdict() -> QualificationGateResult:
    return evaluate_wp2_qualification_gate(_QUALIFYING, QualificationBounds())


def _blocked_verdict() -> QualificationGateResult:
    return evaluate_wp2_qualification_gate(
        QualificationInput(999.0, 0.9, 5.0, 0.5, "closure_violation", _KAPPA_SOURCE),
        QualificationBounds(),
    )


def _publishing_bounds(**overrides: object) -> dict[str, object]:
    published = dict(_qualified_verdict().applied_bounds)
    published.update(overrides)
    return published


def _publishing_inputs(**overrides: object) -> dict[str, object]:
    published = dict(_qualified_verdict().evaluated_inputs)
    published.update(overrides)
    return published


def _verdict(**overrides: object) -> QualificationGateResult:
    """Rebuild a real qualified verdict with the named fields replaced."""
    payload = asdict(_qualified_verdict())
    payload.update(overrides)
    return QualificationGateResult(**payload)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# The thresholds a verdict publishes have to be the ones the record allows
# ---------------------------------------------------------------------------
def test_a_verdict_naming_one_unrelated_key_is_not_a_contract() -> None:
    """Non-empty is not the invariant; the governed thresholds are.

    Measured at ``f6875f472f``: ``applied_bounds={"whatever": 1.0}`` plus the
    record name passed ``__post_init__``, so a verdict could satisfy "name the
    thresholds that judged it" by naming one that judges nothing and omitting
    all four that do.
    """
    with pytest.raises(ValueError, match="max_power_residual_j"):
        _verdict(applied_bounds={"whatever": 1.0})


@pytest.mark.parametrize("omitted", ["max_kappa_cv", "min_work_denominator_j"])
def test_a_verdict_omitting_a_governed_threshold_is_refused(omitted: str) -> None:
    """Every criterion that decided the verdict has to appear in the payload."""
    with pytest.raises(ValueError, match=omitted):
        _verdict(applied_bounds=_publishing_bounds(**{omitted: None}))


@pytest.mark.parametrize(
    ("bound", "refusal"),
    [
        ("max_power_residual_j", "power_residual_j"),
        # 1e18 sits outside the physical range of a rate, so QualificationBounds
        # refuses it as an invalid bound before the record comparison runs.
        # Refused either way; naming the two paths keeps this from asserting a
        # message that cannot occur.
        ("max_attrition_rate", "Invalid qualification bounds"),
        ("max_kappa_cv", "kappa_cv"),
    ],
)
def test_a_verdict_publishing_a_loosened_ceiling_is_refused(
    bound: str, refusal: str
) -> None:
    """Naming the record is not reading it.

    The review bought ``QualificationBounds(1e18, 1.0, 1e18, 1e-9)`` and got a
    qualification, which #16049 closed on the bounds object. The verdict still
    carried those same numbers unchecked: measured at ``f6875f472f`` a payload
    with ``max_kappa_cv: 1e18`` and ``bounds_source["record"] ==
    "parity_tolerances.yaml"`` exports as qualified. The record is the authority
    for the exported numbers too, or the exported provenance is decorative.
    """
    with pytest.raises(ValueError, match=refusal):
        _verdict(applied_bounds=_publishing_bounds(**{bound: 1e18}))


def test_a_verdict_publishing_a_dropped_floor_is_refused() -> None:
    """The denominator floor loosens downward, the direction the schema hides."""
    with pytest.raises(ParityToleranceError, match="work_denominator_floor_j"):
        _verdict(applied_bounds=_publishing_bounds(min_work_denominator_j=1e-9))


def test_a_verdict_fabricating_the_wp2_closure_contract_is_refused() -> None:
    """The two mirrored WP-2 numbers are constants, not caller opinions.

    A verdict publishing ``closure_relative_residual: 1e9`` claims the WP-2
    closure contract is infinitely wide; nothing compared the published value
    with ``WP2_CLOSURE_RELATIVE_RESIDUAL`` that the gate actually applied.
    """
    with pytest.raises(ValueError, match="closure_relative_residual"):
        _verdict(applied_bounds=_publishing_bounds(closure_relative_residual=1e9))
    with pytest.raises(ValueError, match="work_floor_j"):
        _verdict(applied_bounds=_publishing_bounds(work_floor_j=0.0))


# ---------------------------------------------------------------------------
# A pass claim has to agree with the telemetry travelling beside it
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("field", "bound", "breach"),
    [
        ("power_balance_residual_j", "max_power_residual_j", 999.0),
        ("attrition_rate", "max_attrition_rate", 0.9),
        ("kappa_cv", "max_kappa_cv", 5.0),
    ],
)
def test_a_qualified_verdict_cannot_breach_its_own_ceiling(
    field: str, bound: str, breach: float
) -> None:
    """The payload contradicts itself, and the reader cannot tell which half to believe.

    Measured at ``f6875f472f``: a verdict with the recorded ``max_kappa_cv``
    0.25 published beside ``kappa_cv`` 5.0 and ``passed=True`` constructed and
    exported. WP-2's own verdict is re-derived rather than accepted on assertion
    (``test_cf_cp_wp2_contract_gate_16014``); the same rule belongs one object
    downstream, where the qualification is actually read.
    """
    with pytest.raises(ValueError, match=field):
        _verdict(evaluated_inputs=_publishing_inputs(**{field: breach}))


def test_a_qualified_verdict_cannot_breach_its_own_floor() -> None:
    with pytest.raises(ValueError, match="work_denominator_j"):
        _verdict(evaluated_inputs=_publishing_inputs(work_denominator_j=0.5))


def test_a_qualified_verdict_cannot_publish_a_non_resolved_ledger_status() -> None:
    """ "resolved" is the only status a qualification may carry, in the payload too."""
    with pytest.raises(ValueError, match="work_ledger_status"):
        _verdict(
            evaluated_inputs=_publishing_inputs(work_ledger_status="closure_violation")
        )


def test_a_qualified_verdict_cannot_credit_an_unregistered_producer() -> None:
    """The registry binds the attribution the verdict publishes, not only the claim the gate read."""
    with pytest.raises(ValueError, match="kappa_cv_source"):
        _verdict(evaluated_inputs=_publishing_inputs(kappa_cv_source="Cohen's kappa"))


def test_a_qualified_verdict_cannot_publish_telemetry_that_is_not_a_number() -> None:
    """A pass claim resting on a telemetry field the payload never supplied is unfounded."""
    for missing in (None, "2.0", True):
        with pytest.raises(ValueError, match="kappa_cv"):
            _verdict(evaluated_inputs=_publishing_inputs(kappa_cv=missing))


def test_a_qualified_verdict_cannot_certify_its_own_producer_availability() -> None:
    """The availability flag is measured by the import system at the payload as well.

    ``evaluate_wp2_qualification_gate`` deliberately reads
    ``kappa_cv_producer_importable`` through ``find_spec`` so a claim cannot
    vouch for itself; that held only while the verdict was the evaluator's. A
    hand-built one could publish ``False`` while the producer resolves (or
    ``True`` while it does not) and misreport where the reading came from.
    """
    with pytest.raises(ValueError, match="kappa_cv_producer_importable"):
        _verdict(
            evaluated_inputs=_publishing_inputs(kappa_cv_producer_importable=False)
        )


# ---------------------------------------------------------------------------
# A report may not claim a sweep that produced nothing
# ---------------------------------------------------------------------------
def test_a_qualified_report_must_carry_the_rows_it_claims() -> None:
    """``sweep_executed`` is derived from the pass flag, so the rows have to exist.

    Measured at ``f6875f472f``:
    ``export_model_scenario_dict(H2PerturbationSweepReport("model_scenario",
    qualified_gate, ()))`` returned ``sweep_executed: True`` with
    ``samples: []``. The blocked direction is already refused, and a verdict on
    its own is exported through ``QualificationGateResult.to_dict()``, which
    carries the same provenance tags, so nothing legitimate needs the empty form.
    """
    with pytest.raises(ValueError, match="samples"):
        H2PerturbationSweepReport(MODEL_SCENARIO_PROVENANCE, _qualified_verdict(), ())


# ---------------------------------------------------------------------------
# Accepted-boundary halves: the control must not veto the real producer
# ---------------------------------------------------------------------------
def test_the_evaluator_still_publishes_an_attestable_verdict() -> None:
    """Nothing a real gate run produces changes behaviour."""
    verdict = _qualified_verdict()
    rebuilt = QualificationGateResult(**asdict(verdict))
    assert rebuilt.passed is True
    assert rebuilt.applied_bounds["max_power_residual_j"] == pytest.approx(15.0)
    assert rebuilt.bounds_source["record"] == "parity_tolerances.yaml"


def test_a_tighter_threshold_still_attests() -> None:
    """The record caps permissiveness; tightening one ceiling is legal and stays so."""
    tight = evaluate_wp2_qualification_gate(
        _QUALIFYING, QualificationBounds(5.0, 0.05, 0.10, 50.0)
    )
    assert tight.passed is True
    rebuilt = QualificationGateResult(**asdict(tight))
    assert rebuilt.applied_bounds["max_power_residual_j"] == pytest.approx(5.0)


def test_a_blocked_verdict_keeps_publishing_the_telemetry_it_rejected() -> None:
    """A refusal must still name what breached, or the gate reports nothing.

    The pass-consistency rule is directional on purpose: blocked verdicts exist
    to publish telemetry that breaches their bounds.
    """
    blocked = _blocked_verdict()
    assert blocked.passed is False
    rebuilt = QualificationGateResult(**asdict(blocked))
    assert rebuilt.evaluated_inputs["kappa_cv"] == pytest.approx(5.0)
    assert rebuilt.evaluated_inputs["work_ledger_status"] == "closure_violation"
    assert rebuilt.violations == blocked.violations


def test_the_sweep_and_its_export_survive_the_new_invariants() -> None:
    """The public path is untouched: nine rows, qualified, serialisable."""
    report = run_gated_h2_radius_lock_sweep(_QUALIFYING, QualificationBounds())
    payload = export_model_scenario_dict(report)
    assert payload["sweep_executed"] is True
    assert len(payload["samples"]) == 9
    assert payload["gate"]["applied_bounds"]["work_floor_j"] == pytest.approx(
        WP2_WORK_FLOOR_J
    )
    assert payload["gate"]["applied_bounds"]["closure_relative_residual"] == (
        pytest.approx(WP2_CLOSURE_RELATIVE_RESIDUAL)
    )
    json_safe = __import__("json").dumps(payload, allow_nan=False)
    assert '"observational_claim": false' in json_safe
