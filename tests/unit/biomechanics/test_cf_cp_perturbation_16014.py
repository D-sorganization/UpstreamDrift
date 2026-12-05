"""Unit tests for gated H2 radius-lock matched-phase perturbation sweep (#16014)."""

from __future__ import annotations

import importlib.util
import json
import math

import pytest

from src.config.parity_tolerances_loader import ParityToleranceError
from src.shared.python.biomechanics.cf_cp_perturbation import (
    KAPPA_CV_DEFINITION,
    KAPPA_CV_PRODUCERS,
    MODEL_SCENARIO_PROVENANCE,
    H2PerturbationSweepReport,
    H2PhaseSweepSample,
    PhaseLockCondition,
    QualificationBounds,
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

#: The gate credits a reading only when it names a registered producer, so the
#: stand-in declares the one #16029 will supply instead of describing it in
#: prose; the payload then states that no such module resolves on this branch.
#: The value itself is still the fixture's own arithmetic.
_KAPPA_SOURCE = KAPPA_CV_PRODUCERS[0]


#: The WP-2 ``kappa_h`` record the 0.10 ratio recomputes from (std / mean),
#: because the gate no longer credits a ratio typed beside the producer name.
_KAPPA_H = ObservableUncertaintySummary(1.0, 0.10, 0.8, 1.2, 50)


def _qualified_input() -> QualificationInput:
    """Return a baseline qualification input that passes default WP-2 bounds.

    2.0 J on 120 J closes inside WP-2's registered 2 % budget, so "resolved"
    is a consistent claim; 4.5 on 120 was a 3.75 % fork the contract re-check
    now (correctly) blocks. The kappa reading is attributed, because an
    unattributed ratio is no qualification evidence.
    """
    return QualificationInput(
        2.0,
        0.05,
        0.10,
        120.0,
        "resolved",
        kappa_cv_source=_KAPPA_SOURCE,
        kappa_h_summary=report_for_kappa_h(_KAPPA_H),
    )


def test_qualification_gate_passes_valid_inputs() -> None:
    """Verify WP-2 qualification gate passes when all criteria satisfy bounds."""
    result = evaluate_wp2_qualification_gate(_qualified_input(), QualificationBounds())
    assert result.passed is True
    assert result.gate_status == "qualified"
    assert result.violations == ()


@pytest.mark.parametrize(
    ("overrides", "expected_fragment"),
    [
        ({"power_balance_residual_j": float("nan")}, "power_balance_residual_j"),
        ({"attrition_rate": float("inf")}, "attrition_rate"),
        ({"kappa_cv": float("-inf")}, "kappa_cv"),
        ({"work_denominator_j": float("nan")}, "work_denominator_j"),
        ({"power_balance_residual_j": 25.0}, "power_balance_residual_j"),
        ({"attrition_rate": 0.30}, "attrition_rate"),
        ({"kappa_cv": 0.50}, "kappa_cv"),
        ({"work_denominator_j": 5.0}, "work_denominator_j"),
        ({"work_ledger_status": "closure_violation"}, "work_ledger_status"),
        ({"power_balance_residual_j": -1.0}, "power_balance_residual_j"),
        ({"attrition_rate": -0.01}, "attrition_rate"),
        ({"kappa_cv": -0.05}, "kappa_cv"),
    ],
)
def test_qualification_gate_fails_closed(
    overrides: dict[str, object], expected_fragment: str
) -> None:
    """Verify WP-2 gate fails closed on non-finite, out-of-bounds, or unresolved inputs."""
    base = _qualified_input()
    payload = {
        "power_balance_residual_j": base.power_balance_residual_j,
        "attrition_rate": base.attrition_rate,
        "kappa_cv": base.kappa_cv,
        "work_denominator_j": base.work_denominator_j,
        "work_ledger_status": base.work_ledger_status,
        "kappa_cv_source": base.kappa_cv_source,
        **overrides,
    }
    result = evaluate_wp2_qualification_gate(
        QualificationInput(**payload),  # type: ignore[arg-type]
        QualificationBounds(),
    )
    assert result.passed is False
    assert result.gate_status == "blocked_unqualified"
    assert any(expected_fragment in item for item in result.violations)


def test_blocked_sweep_never_runs_and_returns_empty_samples() -> None:
    """Verify failed WP-2 gate blocks sweep execution and emits no samples."""
    blocked = QualificationInput(99.0, 0.05, 0.10, 100.0, "closure_violation")
    report = run_gated_h2_radius_lock_sweep(
        blocked, phases=("early_downswing", "mid_downswing"), lock_strengths=(0.5, 1.0)
    )
    assert report.provenance_tag == MODEL_SCENARIO_PROVENANCE
    assert report.gate.passed is False
    assert report.gate.gate_status == "blocked_unqualified"
    assert report.samples == ()


def test_qualified_sweep_produces_deterministic_monotonic_samples() -> None:
    """Verify qualified H2 radius-lock sweep runs deterministically across phases."""
    phases = ("early_downswing", "mid_downswing", "late_release")
    strengths = (0.0, 0.5, 1.0)
    report_a = run_gated_h2_radius_lock_sweep(
        _qualified_input(), phases=phases, lock_strengths=strengths
    )
    report_b = run_gated_h2_radius_lock_sweep(
        _qualified_input(), phases=phases, lock_strengths=strengths
    )
    assert report_a == report_b
    assert report_a.provenance_tag == MODEL_SCENARIO_PROVENANCE
    assert report_a.gate.passed is True
    assert len(report_a.samples) == 9

    for phase in phases:
        rows = [s for s in report_a.samples if s.phase_name == phase]
        assert rows[0].lock_strength == 0.0
        assert math.isclose(rows[0].speed_delta_mps, 0.0, abs_tol=1e-12)
        assert math.isclose(rows[0].release_angle_delta_deg, 0.0, abs_tol=1e-12)
        assert math.isclose(rows[0].curvature_delta_inv_m, 0.0, abs_tol=1e-12)
        assert rows[2].curvature_delta_inv_m > rows[1].curvature_delta_inv_m
        assert abs(rows[2].speed_delta_mps) > abs(rows[1].speed_delta_mps)


def test_custom_phase_conditions_and_export_provenance() -> None:
    """Verify custom PhaseLockCondition overrides and strict scenario export tags."""
    custom = {
        "mid_downswing": PhaseLockCondition(
            phase_name="mid_downswing",
            lock_strength=1.0,
            baseline_clubhead_speed_mps=45.0,
            baseline_radius_m=0.90,
            contraction_ratio=0.10,
        )
    }
    report = run_gated_h2_radius_lock_sweep(
        _qualified_input(),
        phases=("mid_downswing",),
        lock_strengths=(0.5,),
        phase_conditions=custom,
    )
    sample = report.samples[0]
    assert isinstance(sample, H2PhaseSweepSample)
    assert sample.baseline_clubhead_speed_mps == 45.0
    assert math.isclose(
        sample.speed_delta_mps,
        sample.perturbed_clubhead_speed_mps - sample.baseline_clubhead_speed_mps,
        abs_tol=1e-12,
    )
    exported = export_model_scenario_dict(report)
    assert exported["provenance_tag"] == "model_scenario"
    assert exported["observational_claim"] is False
    assert exported["sweep_executed"] is True
    assert report.to_dict()["provenance_tag"] == "model_scenario"


def test_invariants_reject_invalid_provenance_or_lock_bounds() -> None:
    """Verify dataclasses reject invalid provenance tags, lock bounds, or unblocked samples."""
    passed_gate = evaluate_wp2_qualification_gate(
        _qualified_input(), QualificationBounds()
    )
    failed_input = QualificationInput(
        999.0, 0.9, 5.0, 0.5, "below_resolution_floor", kappa_cv_source=_KAPPA_SOURCE
    )
    failed_gate = evaluate_wp2_qualification_gate(failed_input, QualificationBounds())
    sample = H2PhaseSweepSample(
        "late_release",
        0.5,
        44.0,
        41.8,
        -2.2,
        -4.5,
        1.0 / 0.62 - 1.0 / 0.65,
        0.65,
        0.62,
    )

    with pytest.raises(ValueError, match="provenance_tag"):
        H2PerturbationSweepReport("observational", passed_gate, (sample,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="blocked"):
        H2PerturbationSweepReport(MODEL_SCENARIO_PROVENANCE, failed_gate, (sample,))
    with pytest.raises(ValueError, match="lock_strength"):
        PhaseLockCondition(phase_name="early_downswing", lock_strength=1.2)


@pytest.mark.parametrize("bad", ["4.5", None, True, [4.5], {"value": 4.5}])
def test_qualification_input_refuses_non_numeric_telemetry(bad: object) -> None:
    """Residual telemetry is typed at the boundary, not coerced inside the gate.

    Finiteness is deliberately left to the gate, which reports it as a named
    violation instead of raising, so only non-numeric values fail here.
    """
    with pytest.raises(ValueError, match="power_balance_residual_j"):
        QualificationInput(bad, 0.05, 0.10, 120.0, "resolved")  # type: ignore[arg-type]


def test_work_ledger_status_must_be_reported() -> None:
    """An omitted WP-2 verdict is not a qualification, so it has no default."""
    with pytest.raises(TypeError):
        QualificationInput(4.5, 0.05, 0.10, 120.0)
    for blank in ("", "   ", None, 7):
        with pytest.raises(ValueError, match="work_ledger_status"):
            QualificationInput(4.5, 0.05, 0.10, 120.0, blank)  # type: ignore[arg-type]


def test_below_resolution_floor_is_not_a_qualification() -> None:
    """The ledger's non-verdict status blocks rather than passing quietly."""
    gate = evaluate_wp2_qualification_gate(
        QualificationInput(4.5, 0.05, 0.10, 120.0, "below_resolution_floor"),
        QualificationBounds(),
    )
    assert gate.passed is False
    assert any("work_ledger_status" in item for item in gate.violations)


def test_gate_publishes_the_bounds_and_telemetry_it_applied() -> None:
    """Threshold shopping is closed: the record is published, not the bypass.

    This test used to build ``QualificationBounds(1e18, 1.0, 1e18, 1e-9)`` to
    show widened bounds travelled with the verdict. #16031 review found exactly
    that pair bought a qualification, so those numbers are now read from
    ``parity_tolerances.yaml`` and the object cannot be constructed; the audit
    trail it proved is still pinned here on a legal tightening, plus the refusal.
    """
    tight = QualificationBounds(5.0, 0.05, 0.10, 50.0)
    bought = evaluate_wp2_qualification_gate(_qualified_input(), tight)
    strict = evaluate_wp2_qualification_gate(_qualified_input(), QualificationBounds())
    assert bought.passed and strict.passed
    assert bought.applied_bounds["max_power_residual_j"] == 5.0
    assert strict.applied_bounds["max_power_residual_j"] == 15.0
    # This wrapped a qualified gate in an empty report to reach the exporter,
    # which is the shape that claimed a sweep ran and produced nothing. Driving
    # the sweep under the same tightened bounds exports the same gate and says
    # something true.
    exported = export_model_scenario_dict(
        run_gated_h2_radius_lock_sweep(_qualified_input(), tight)
    )
    assert exported["gate"]["applied_bounds"]["max_kappa_cv"] == 0.10
    assert exported["gate"]["evaluated_inputs"]["work_ledger_status"] == "resolved"
    assert exported["gate"]["evaluated_inputs"]["kappa_cv"] == 0.10
    assert exported["gate"]["bounds_source"]["record"] == "parity_tolerances.yaml"
    with pytest.raises(ParityToleranceError):
        QualificationBounds(1e18, 1.0, 1e18, 1e-9)


def test_sample_payload_carries_the_provenance_the_docstring_promises() -> None:
    """Every exported payload is model-scenario tagged, samples included."""
    sample = H2PhaseSweepSample(
        "late_release",
        0.5,
        44.0,
        41.8,
        -2.2,
        -4.5,
        1.0 / 0.62 - 1.0 / 0.65,
        0.65,
        0.62,
    )
    payload = sample.to_dict()
    assert payload["provenance_tag"] == "model_scenario"
    assert payload["observational_claim"] is False
    assert payload["phase_name"] == "late_release"


def test_gate_payload_carries_the_provenance_the_docstring_promises() -> None:
    """A verdict exported on its own is tagged too, not only the sweep around it.

    ``QualificationGateResult`` is in ``__all__`` and
    ``evaluate_wp2_qualification_gate`` returns it directly, so a caller that
    serialised a qualification without building a report emitted an
    unattributed verdict while the module docstring claimed every exported
    payload carried the tags. The claim is now true instead of aspirational.
    """
    gate = evaluate_wp2_qualification_gate(_qualified_input(), QualificationBounds())
    payload = gate.to_dict()
    assert payload["provenance_tag"] == MODEL_SCENARIO_PROVENANCE
    assert payload["observational_claim"] is False
    json.dumps(payload, allow_nan=False)

    exported = export_model_scenario_dict(
        run_gated_h2_radius_lock_sweep(_qualified_input(), QualificationBounds())
    )
    assert exported["gate"]["provenance_tag"] == MODEL_SCENARIO_PROVENANCE
    json.dumps(exported, allow_nan=False)


def test_kappa_cv_bound_names_one_referent() -> None:
    """The governed number says which kappa it binds, or it means nothing.

    The wave carries three unrelated kappas (WP-1 curvature ``kappa_h``, WP-2
    ``kappa_h: ObservableUncertaintySummary``, WP-3 Cohen's kappa), so a bound
    called ``kappa_cv`` is only governable if its producer and formula are
    stated where the comparison happens.
    """
    assert "kappa_h" in KAPPA_CV_DEFINITION
    assert "cf_cp_uncertainty_ledger" in KAPPA_CV_DEFINITION
    assert "not Cohen" in KAPPA_CV_DEFINITION


def test_an_unattributed_kappa_reading_does_not_qualify() -> None:
    """Typing a ratio inside the ceiling is not a WP-2 uncertainty reading.

    Nothing in the wave produces ``kappa_cv`` until #16029 lands, so the
    criterion must block rather than credit a number the caller invented —
    the residue of the review blocker that the gate judged telemetry it could
    not have seen.
    """
    unattributed = QualificationInput(2.0, 0.05, 0.10, 120.0, "resolved")
    gate = evaluate_wp2_qualification_gate(unattributed, QualificationBounds())
    assert gate.passed is False
    assert gate.gate_status == "blocked_unqualified"
    assert any(
        "kappa_cv" in item and "unattributed" in item for item in gate.violations
    )


def test_kappa_attribution_travels_with_the_verdict() -> None:
    """A reader can tell an attributed WP-2 reading from a bare ratio."""
    gate = evaluate_wp2_qualification_gate(_qualified_input(), QualificationBounds())
    assert gate.passed is True
    payload = gate.to_dict()
    assert payload["evaluated_inputs"]["kappa_cv_source"] == _KAPPA_SOURCE
    assert payload["bounds_source"]["kappa_cv_definition"] == KAPPA_CV_DEFINITION


@pytest.mark.parametrize("bad", [7, None, True, ["wp2"]])
def test_kappa_cv_source_must_be_text(bad: object) -> None:
    """The attribution is a name, not a slot for any object."""
    with pytest.raises(ValueError, match="kappa_cv_source"):
        QualificationInput(
            2.0,
            0.05,
            0.10,
            120.0,
            "resolved",
            kappa_cv_source=bad,  # type: ignore[arg-type]
        )


def test_sweep_axes_are_validated_before_the_gate() -> None:
    """A blocked gate must not silently tolerate axes a qualified run rejects."""
    blocked = QualificationInput(99.0, 0.05, 0.10, 100.0, "below_resolution_floor")
    with pytest.raises(ValueError, match="Unsupported phase"):
        run_gated_h2_radius_lock_sweep(
            blocked, phases=("backswing",), lock_strengths=(0.5,)
        )
    with pytest.raises(ValueError, match="non-empty"):
        run_gated_h2_radius_lock_sweep(blocked, phases=(), lock_strengths=(0.5,))
    with pytest.raises(ValueError, match="lock_strength"):
        run_gated_h2_radius_lock_sweep(
            blocked, phases=("mid_downswing",), lock_strengths=(1.4,)
        )


@pytest.mark.parametrize(
    "claim",
    [
        "trust me",
        "Cohen's kappa from WP-3",
        "test stand-in: WP-2 kappa_h summary (std 0.2 / mean 2.0)",
        "cf_cp_uncertainty_ledger (std 0.2 / mean 2.0)",
    ],
)
def test_a_kappa_attribution_must_name_a_registered_producer(claim: str) -> None:
    """Prose is not provenance; the origin has to come from the registry.

    Requiring only "non-blank" left the control decorative: any sentence at all
    credited the reading, including WP-3's Cohen's kappa — the referent the
    module docstring says silently judges a different quantity.
    """
    gate = evaluate_wp2_qualification_gate(
        QualificationInput(2.0, 0.05, 0.10, 120.0, "resolved", kappa_cv_source=claim),
        QualificationBounds(),
    )
    assert gate.passed is False
    assert any("registered producer" in item for item in gate.violations)


def test_kappa_producer_availability_is_measured_not_declared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The disclosure comes from the import system, so a caller cannot fake it."""
    # Same ``monkeypatch`` as the module's stand-in fixture: measure the real
    # branch rather than the conftest producer.
    monkeypatch.undo()
    resolves = (
        importlib.util.find_spec(
            f"src.shared.python.biomechanics.{KAPPA_CV_PRODUCERS[0]}"
        )
        is not None
    )
    off_branch = evaluate_wp2_qualification_gate(
        _qualified_input(), QualificationBounds()
    ).to_dict()
    assert off_branch["evaluated_inputs"]["kappa_cv_source"] == _KAPPA_SOURCE
    assert off_branch["evaluated_inputs"]["kappa_cv_producer_importable"] is resolves
    # What #16029 merging will look like: the claim at the call site is
    # unchanged, only the measured availability moves.
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: True if name.endswith(KAPPA_CV_PRODUCERS[0]) else None,
    )
    on_branch = evaluate_wp2_qualification_gate(
        _qualified_input(), QualificationBounds()
    ).to_dict()
    assert on_branch["evaluated_inputs"]["kappa_cv_producer_importable"] is True


def test_extreme_speed_exponent_is_a_contract_error_not_an_overflow() -> None:
    """A finite exponent must fail this module's contract, not leak OverflowError.

    ``PhaseLockCondition`` only requires the exponent to be finite while the
    sweep raises the (sub-one) radius ratio to it, so a large negative exponent
    overflows. Every other rejected input raises ValueError; this was the one
    path where raw arithmetic escaped the public sweep.
    """
    condition = PhaseLockCondition("mid_downswing", 1.0, 35.0, 0.82, 0.08, -9000.0, 5.5)
    with pytest.raises(ValueError, match="speed_exponent"):
        run_gated_h2_radius_lock_sweep(
            _qualified_input(),
            phases=("mid_downswing",),
            lock_strengths=(1.0,),
            phase_conditions={"mid_downswing": condition},
        )


@pytest.mark.parametrize(
    "claim",
    [
        f"  {_KAPPA_SOURCE}  ",
        f"{_KAPPA_SOURCE}\n",
        f"\t{_KAPPA_SOURCE}",
    ],
)
def test_a_credited_attribution_is_published_in_its_matched_form(
    claim: str,
) -> None:
    """The verdict must name the producer the gate actually matched.

    The gate compares ``kappa_cv_source.strip()``, so padding credits the
    reading; publishing the raw field then writes a name that
    ``KAPPA_CV_PRODUCERS`` rejects. A post-#16029 audit that selects qualified
    verdicts on that field would drop exactly the rows the registry was added
    to vouch for, which reopens the misattribution this control closes.
    """
    gate = evaluate_wp2_qualification_gate(
        QualificationInput(
            2.0,
            0.05,
            0.10,
            120.0,
            "resolved",
            kappa_cv_source=claim,
            kappa_h_summary=report_for_kappa_h(_KAPPA_H),
        ),
        QualificationBounds(),
    )
    published = gate.to_dict()["evaluated_inputs"]["kappa_cv_source"]
    assert gate.passed is True
    assert published == _KAPPA_SOURCE
    assert published in KAPPA_CV_PRODUCERS


# ---------------------------------------------------------------------------
# The derived modelled radius travels with the row it produced
# ---------------------------------------------------------------------------
def test_a_sample_publishes_the_radius_its_curvature_delta_came_from() -> None:
    """Every exported row states the geometry it was derived from."""
    report = run_gated_h2_radius_lock_sweep(_qualified_input())
    assert report.samples
    for payload in (sample.to_dict() for sample in report.samples):
        assert payload["baseline_radius_m"] > 0.0
        assert payload["modelled_locked_radius_m"] > 0.0
        assert payload["modelled_locked_radius_m"] <= payload["baseline_radius_m"]


def test_the_published_curvature_delta_recomputes_from_the_published_radii() -> None:
    """A reader can re-derive the delta without this module's private constants."""
    report = run_gated_h2_radius_lock_sweep(_qualified_input())
    for payload in (sample.to_dict() for sample in report.samples):
        recomputed = (
            1.0 / payload["modelled_locked_radius_m"]
            - 1.0 / payload["baseline_radius_m"]
        )
        assert float(payload["curvature_delta_inv_m"]) == pytest.approx(
            recomputed, rel=1e-12, abs=1e-12
        )


def test_the_locked_radius_shrinks_as_lock_strength_rises() -> None:
    """Radius is the one lever the three metrics share, so it must be ordered."""
    by_phase: dict[str, list[float]] = {}
    for sample in run_gated_h2_radius_lock_sweep(_qualified_input()).samples:
        radii = by_phase.setdefault(sample.phase_name, [])
        radii.append(float(sample.to_dict()["modelled_locked_radius_m"]))
    assert len(by_phase) == 3
    for radii in by_phase.values():
        assert radii == sorted(radii, reverse=True)
        assert radii[0] > radii[-1]


def test_a_curvature_delta_that_disagrees_with_its_radii_is_refused() -> None:
    """1/0.62 - 1/0.65 is 0.0744, so the 0.08 typed beside these radii is a lie."""
    with pytest.raises(ValueError, match="curvature_delta_inv_m"):
        H2PhaseSweepSample(
            "late_release", 0.5, 44.0, 41.8, -2.2, -4.5, 0.08, 0.65, 0.62
        )


@pytest.mark.parametrize("bad_radius", [0.0, -0.65, float("nan"), float("inf")])
def test_a_published_locked_radius_must_be_finite_and_positive(
    bad_radius: float,
) -> None:
    with pytest.raises(ValueError, match="radius"):
        H2PhaseSweepSample(
            "late_release",
            0.5,
            44.0,
            41.8,
            -2.2,
            -4.5,
            1.0 / 0.62 - 1.0 / 0.65,
            0.65,
            bad_radius,
        )


@pytest.mark.parametrize("bad_radius", [0.0, -0.65, float("nan"), float("inf")])
def test_a_published_baseline_radius_must_be_finite_and_positive(
    bad_radius: float,
) -> None:
    with pytest.raises(ValueError, match="radius"):
        H2PhaseSweepSample(
            "late_release",
            0.5,
            44.0,
            41.8,
            -2.2,
            -4.5,
            1.0 / 0.65 - 1.0 / 0.62,
            bad_radius,
            0.62,
        )
