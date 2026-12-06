"""The WP-4 gate binds ``kappa_cv`` to a WP-2 ``kappa_h`` summary (#16014).

Once ``cf_cp_uncertainty_ledger`` (#16029) landed on ``main`` the producer
importability check stopped deciding anything: naming the producer and typing
``kappa_cv=0.01`` qualified the gate and emitted all nine sweep rows. That is
the 2026-11-29 review's finding 1 ("a sweep can be reported as qualified
without WP-2 ever having run") back in force. The ratio must now recompute from
the ledger's own ``ObservableUncertaintySummary`` for ``kappa_h``; anything
missing or contradicting it fails closed.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from src.shared.python.biomechanics.cf_cp_perturbation import (
    KAPPA_CV_PRODUCERS,
    QualificationGateResult,
    QualificationInput,
    evaluate_wp2_qualification_gate,
    run_gated_h2_radius_lock_sweep,
)
from tests.unit.biomechanics.cf_cp_report import report_for_kappa_h
from src.shared.python.biomechanics.cf_cp_uncertainty_ledger import (
    ObservableUncertaintySummary,
    UncertaintyNoiseConfig,
    propagate_observable_uncertainty,
)

pytestmark = pytest.mark.unit

_SOURCE = KAPPA_CV_PRODUCERS[0]
#: std / mean == 0.10 exactly, inside the registered ceiling.
_KAPPA_H = ObservableUncertaintySummary(1.0, 0.10, 0.8, 1.2, 50)


def _input(**overrides: object) -> QualificationInput:
    """A closing WP-2 reading: 2 J on 120 J, attributed kappa."""
    base: dict[str, object] = {
        "power_balance_residual_j": 2.0,
        "attrition_rate": 0.05,
        "kappa_cv": 0.10,
        "work_denominator_j": 120.0,
        "work_ledger_status": "resolved",
        "kappa_cv_source": _SOURCE,
        "kappa_h_summary": report_for_kappa_h(_KAPPA_H),
    }
    base.update(overrides)
    return QualificationInput(**base)  # type: ignore[arg-type]


def test_a_typed_ratio_naming_the_producer_is_blocked() -> None:
    """The measured fail-open: a name plus a typed number no longer qualifies."""
    report = run_gated_h2_radius_lock_sweep(_input(kappa_cv=0.01, kappa_h_summary=None))
    assert report.gate.passed is False
    assert report.samples == ()
    assert any("kappa_h summary" in v for v in report.gate.violations)


def test_a_ratio_that_disagrees_with_its_summary_is_blocked() -> None:
    """The summary is re-derived, so a lower typed ratio cannot ride on it."""
    gate = evaluate_wp2_qualification_gate(_input(kappa_cv=0.01))
    assert gate.passed is False
    assert any("disagrees" in v for v in gate.violations)


def test_a_summary_with_no_positive_mean_has_no_cv() -> None:
    """std / mean is undefined at a zero mean, so nothing can be credited."""
    gate = evaluate_wp2_qualification_gate(
        _input(
            kappa_h_summary=report_for_kappa_h(
                ObservableUncertaintySummary(0.0, 0.1, -0.2, 0.2, 50)
            )
        )
    )
    assert gate.passed is False
    assert any("positive mean" in v for v in gate.violations)


@pytest.mark.parametrize("bad", [{"mean": 1.0, "std": 0.1}, 0.10, "kappa_h"])
def test_only_a_ledger_summary_is_accepted(bad: object) -> None:
    """A look-alike mapping or bare number is not the producer's record."""
    with pytest.raises(ValueError, match="kappa_h_summary"):
        _input(kappa_h_summary=bad)


def test_a_bound_reading_qualifies_and_publishes_its_summary() -> None:
    """The pass path stays open, and the export carries what it was judged on."""
    gate = evaluate_wp2_qualification_gate(_input())
    assert gate.passed is True, gate.violations
    published = gate.to_dict()["evaluated_inputs"]
    assert published["kappa_h_mean"] == 1.0
    assert published["kappa_h_std"] == 0.10


@pytest.mark.parametrize(
    "tamper",
    [
        {"kappa_h_mean": None},
        {"kappa_h_std": None},
        {"kappa_h_std": 0.01},
        {"kappa_h_mean": 0.0},
    ],
)
def test_a_qualified_verdict_cannot_drop_or_bend_its_summary(
    tamper: dict[str, object],
) -> None:
    """A rebuilt pass re-derives the ratio from the summary it publishes."""
    gate = evaluate_wp2_qualification_gate(_input())
    inputs = {**gate.evaluated_inputs, **tamper}
    with pytest.raises(ValueError, match="kappa_h"):
        dataclasses.replace(gate, evaluated_inputs=inputs)
    assert isinstance(gate, QualificationGateResult)


def test_a_sibling_observable_is_not_credited_as_kappa_h() -> None:
    """``psi_hub`` is the same record type as ``kappa_h`` and must not qualify.

    The exact-head review at ``9b700d475550``: ``kappa_h_summary`` accepts any
    ``ObservableUncertaintySummary``, so a sibling observable whose
    ``std / mean`` matches the typed ``kappa_cv`` is credited as WP-2's
    ``kappa_h``. The gate has to read ``PropagatedUncertaintyReport.kappa_h``.
    """
    run = report_for_kappa_h(_KAPPA_H)
    psi_cv = run.psi_hub.std / run.psi_hub.mean
    assert math.isclose(psi_cv, 0.10)
    gate = evaluate_wp2_qualification_gate(
        _input(kappa_cv=psi_cv, kappa_h_summary=run.psi_hub)
    )
    assert gate.passed is False
    assert any("PropagatedUncertaintyReport" in item for item in gate.violations)


def test_a_real_ledger_run_binds_end_to_end() -> None:
    """A summary produced by the WP-2 ledger itself qualifies the sweep."""
    t = np.linspace(0.0, 0.3, 61)
    theta = 6.0 * t
    hub = np.stack([0.6 * np.cos(theta), 0.6 * np.sin(theta), 0.0 * t], axis=1)
    head = hub * 2.0
    run = propagate_observable_uncertainty(
        t,
        hub,
        head,
        UncertaintyNoiseConfig(hub_position_sigma_m=1e-4, n_draws=40, seed=3),
    )
    cv = run.kappa_h.std / run.kappa_h.mean
    assert math.isfinite(cv) and 0.0 <= cv < 0.25
    report = run_gated_h2_radius_lock_sweep(_input(kappa_cv=cv, kappa_h_summary=run))
    assert report.gate.passed is True, report.gate.violations
    assert len(report.samples) == 9
