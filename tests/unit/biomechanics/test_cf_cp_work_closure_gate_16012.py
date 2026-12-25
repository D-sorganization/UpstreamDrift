"""Tests for the CF/CP WP-2 closure gate, preregistered tolerances, and attrition verdict.

These are the #16029 FIX-NEEDED items that had no gate at head 8b78fa88b7:
the closure residual was computed and never consulted, ``work_floor_j`` was a
free caller-supplied knob, draw loss was checked only at 100 %, and the
attrition audit carried no threshold or verdict.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.biomechanics.cf_cp_uncertainty_ledger import (
    PREREGISTERED_CF_CP_TOLERANCES,
    FailedAttritionReport,
    InverseDynamicsWorkAudit,
    TrialOutcomeRecord,
    UncertaintyNoiseConfig,
    audit_failed_attrition,
    audit_inverse_dynamics_work_ledger,
    propagate_observable_uncertainty,
)

pytestmark = pytest.mark.unit

_T5 = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
_HUB60 = np.full(5, 60.0)
_WRIST40 = np.full(5, 40.0)


def _audit(ke_slope: float, **kw: object) -> InverseDynamicsWorkAudit:
    """Audit constant hub/wrist powers against a linear kinetic-energy ramp."""
    return audit_inverse_dynamics_work_ledger(
        _T5,
        _HUB60,
        _WRIST40,
        ke_slope * _T5,
        **kw,  # type: ignore[arg-type]
    )


def _arc(n: int = 41) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uniform planar arc: hub radius 0.5, shaft radial out to 1.5."""
    t = np.linspace(0.0, 0.8, n)
    c, s, z = np.cos(4.0 * t), np.sin(4.0 * t), np.zeros_like(t)
    return (
        t,
        np.column_stack([0.5 * c, 0.5 * s, z]),
        np.column_stack([1.5 * c, 1.5 * s, z]),
    )


def _kappa_bracket_width(hub_position_sigma_m: float) -> float:
    """Width of the kappa_h draw quantile bracket under position noise."""
    t, hub, head = _arc()
    rep = propagate_observable_uncertainty(
        t,
        hub,
        head,
        UncertaintyNoiseConfig(
            hub_position_sigma_m=hub_position_sigma_m, n_draws=40, seed=19
        ),
    )
    k = rep.kappa_h
    assert k.n_valid_draws == 40
    return float(k.draw_high_quantile - k.draw_low_quantile)


def test_closure_tolerance_is_preregistered() -> None:
    """The closure budget exists and matches the registered 2 % energy balance."""
    assert PREREGISTERED_CF_CP_TOLERANCES["closure_relative_residual"] == 0.02
    assert PREREGISTERED_CF_CP_TOLERANCES["work_floor_j"] == 1.0
    assert PREREGISTERED_CF_CP_TOLERANCES["max_attrition_rate"] == 0.15
    with pytest.raises(TypeError):
        PREREGISTERED_CF_CP_TOLERANCES["closure_relative_residual"] = 0.9  # type: ignore[index]


@pytest.mark.parametrize(
    ("ke_slope", "expected"),
    [
        (100.0, "resolved"),  # exact closure
        (101.0, "resolved"),  # +1 % residual, inside the 2 % budget
        (99.0, "resolved"),  # -1 % residual
        (103.0, "closure_violation"),  # +3 % residual, outside it
        (97.0, "closure_violation"),  # -3 % residual
        (1000.0, "closure_violation"),  # 900 % residual (the reported defect)
    ],
)
def test_closure_residual_gates_status(ke_slope: float, expected: str) -> None:
    """A violated energy balance is a distinct status, never 'resolved'."""
    assert _audit(ke_slope).status == expected


def test_reviewed_defect_case_now_fails_closed() -> None:
    """The exact measured case from the review: 1800 J residual was 'resolved'."""
    rep = _audit(1000.0)
    assert rep.power_balance_residual_j == pytest.approx(1800.0)
    assert rep.residual_fraction == pytest.approx(9.0)
    assert rep.status == "closure_violation"
    assert rep.qualifies is False


def test_resolved_status_cannot_be_constructed_over_budget() -> None:
    """DbC: a hand-built report cannot claim 'resolved' with a violated closure."""
    with pytest.raises(ValueError, match="closure"):
        InverseDynamicsWorkAudit(
            w_hub_j=120.0,
            w_wrist_j=80.0,
            delta_kinetic_energy_j=2000.0,
            power_balance_residual_j=1800.0,
            denominator_j=200.0,
            work_share_hub=0.6,
            status="resolved",
        )


@pytest.mark.parametrize("floor", [1e12, 1e-12, 2.0])
def test_work_floor_override_is_refused(floor: float) -> None:
    """Deviation from the preregistered floor fails closed, as admission.py does."""
    with pytest.raises(ValueError, match="preregistered"):
        _audit(100.0, work_floor_j=floor)


def test_non_positive_work_floor_is_rejected() -> None:
    """A zero or negative floor is rejected as malformed, not merely different."""
    with pytest.raises(ValueError, match="work_floor_j"):
        _audit(100.0, work_floor_j=0.0)


def test_below_floor_is_not_a_qualification() -> None:
    """An unevaluable ledger reports a non-qualifying, non-'resolved' status."""
    t3 = np.array([0.0, 0.5, 1.0])
    rep = audit_inverse_dynamics_work_ledger(
        t3, np.full(3, 0.1), np.full(3, -0.2), np.zeros(3)
    )
    assert rep.status == "below_resolution_floor"
    assert rep.work_share_hub is None
    assert rep.qualifies is False


def test_draw_quantiles_replace_mislabelled_ci() -> None:
    """Monte-Carlo draw percentiles are named for what they are."""
    t, hub, head = _arc()
    rep = propagate_observable_uncertainty(
        t,
        hub,
        head,
        UncertaintyNoiseConfig(hub_position_sigma_m=0.002, n_draws=30, seed=19),
    )
    k = rep.kappa_h
    assert not hasattr(k, "ci_low_95") and not hasattr(k, "ci_high_95")
    assert k.draw_low_quantile < k.draw_high_quantile


def test_draw_quantile_bracket_tracks_the_noise() -> None:
    """The bracket must measure the draws, not just be ordered by definition.

    ``percentile(2.5) <= percentile(97.5)`` cannot fail for any input, which is
    the tautology class of #16029 review finding 3. These assertions can: with
    zero noise every draw is identical so the bracket collapses, and a coarser
    position noise must widen it.
    """
    zero = _kappa_bracket_width(0.0)
    fine = _kappa_bracket_width(0.0005)
    coarse = _kappa_bracket_width(0.004)
    assert zero == pytest.approx(0.0, abs=1e-12)
    assert 0.0 < fine < coarse


def test_excessive_draw_loss_fails_closed() -> None:
    """The reviewer's 20-of-40 dropped-draw case must raise, not return a report."""
    t, hub, head = _arc()
    cfg = UncertaintyNoiseConfig(calibration_scale_sigma=3.0, n_draws=40, seed=5)
    with pytest.raises(ValueError, match="draw"):
        propagate_observable_uncertainty(t, hub, head, cfg)


def _records(pairs: list[tuple[str, str, bool]]) -> list[TrialOutcomeRecord]:
    """Build TrialOutcomeRecord objects from (trial_id, golfer_id, passed) triples."""
    return [
        TrialOutcomeRecord(tid, gid, ok, None if ok else "marker_dropout")
        for tid, gid, ok in pairs
    ]


def test_attrition_audit_reports_a_verdict() -> None:
    """Attrition has registered thresholds and a status, not just counts."""
    balanced = _records([(f"t{i}", f"g{i % 4}", i % 10 != 0) for i in range(40)])
    rep = audit_failed_attrition(balanced)
    assert isinstance(rep, FailedAttritionReport)
    assert (
        rep.max_golfer_imbalance
        <= PREREGISTERED_CF_CP_TOLERANCES["max_golfer_imbalance"]
    )
    assert rep.status == "qualified" and rep.qualifies is True

    skewed = _records(
        [("t1", "g1", True), ("t2", "g1", True)]
        + [(f"t{i}", "g2", False) for i in range(3, 13)]
    )
    bad = audit_failed_attrition(skewed)
    assert bad.attrition_rate == pytest.approx(10 / 12)
    assert bad.status != "qualified"
    assert bad.qualifies is False
    assert "attrition" in bad.status


def test_attrition_status_cannot_be_self_asserted() -> None:
    """DbC: constructing a qualified report over the registered budget raises."""
    with pytest.raises(ValueError, match="attrition"):
        FailedAttritionReport(
            total_trials=10,
            passed_trials=1,
            failed_trials=9,
            attrition_rate=0.9,
            per_golfer_trials={"g1": 10},
            per_golfer_failures={"g1": 9},
            reason_counts={"marker_dropout": 9},
            max_golfer_imbalance=0.0,
            status="qualified",
        )


def test_closure_gate_reads_recomputed_not_declared_quantities() -> None:
    """The closure verdict must follow the work primitives, not the caller's summary.

    ``__post_init__`` compares ``residual_fraction`` with the budget, but
    ``residual_fraction`` was built from the caller's own
    ``power_balance_residual_j``/``denominator_j``, so declaring a small residual
    laundered any ledger into ``resolved`` (#16029 repair round: the same
    self-confirming-gate class as review finding 3).
    """
    with pytest.raises(ValueError, match="power_balance_residual_j"):
        InverseDynamicsWorkAudit(
            w_hub_j=10.0,
            w_wrist_j=5.0,
            delta_kinetic_energy_j=1000.0,
            power_balance_residual_j=0.0,
            denominator_j=15.0,
            work_share_hub=10.0 / 15.0,
            status="resolved",
        )
    with pytest.raises(ValueError, match="denominator_j"):
        InverseDynamicsWorkAudit(
            w_hub_j=10.0,
            w_wrist_j=5.0,
            delta_kinetic_energy_j=15.0,
            power_balance_residual_j=0.0,
            denominator_j=1e9,
            work_share_hub=0.0,
            status="resolved",
        )
    # A ledger can close honestly and still report a fabricated hub share, so
    # that summary is recomputed too. Without this case the share guard is dead
    # weight: deleting it leaves every other assertion in the suite green.
    with pytest.raises(ValueError, match="work_share_hub"):
        InverseDynamicsWorkAudit(
            w_hub_j=120.0,
            w_wrist_j=80.0,
            delta_kinetic_energy_j=200.0,
            power_balance_residual_j=0.0,
            denominator_j=200.0,
            work_share_hub=0.9,
            status="resolved",
        )


def test_attrition_summaries_cannot_be_fabricated() -> None:
    """Rate and imbalance must follow the counts they summarise."""
    with pytest.raises(ValueError, match="attrition_rate"):
        FailedAttritionReport(
            total_trials=10,
            passed_trials=1,
            failed_trials=9,
            attrition_rate=0.0,
            per_golfer_trials={"g1": 10},
            per_golfer_failures={"g1": 9},
            reason_counts={"marker_dropout": 9},
            max_golfer_imbalance=0.0,
            status="qualified",
        )
    with pytest.raises(ValueError, match="max_golfer_imbalance"):
        FailedAttritionReport(
            total_trials=10,
            passed_trials=8,
            failed_trials=2,
            attrition_rate=0.2,
            per_golfer_trials={"g1": 2, "g2": 8},
            per_golfer_failures={"g1": 2, "g2": 0},
            reason_counts={"marker_dropout": 2},
            max_golfer_imbalance=0.0,
            status="attrition_exceeds_budget",
        )


def test_consistent_summaries_are_still_accepted() -> None:
    """The recomputation guards must stay failable in both directions.

    A guard that rejected every construction would be as useless as the
    tautological ``-1 <= share <= 1`` assertion removed in finding 3.
    """
    closed = InverseDynamicsWorkAudit(
        w_hub_j=120.0,
        w_wrist_j=80.0,
        delta_kinetic_energy_j=200.0,
        power_balance_residual_j=0.0,
        denominator_j=200.0,
        work_share_hub=0.6,
        status="resolved",
    )
    assert closed.qualifies is True
    assert closed.residual_fraction == pytest.approx(0.0)

    honest = FailedAttritionReport(
        total_trials=10,
        passed_trials=8,
        failed_trials=2,
        attrition_rate=0.2,
        per_golfer_trials={"g1": 5, "g2": 5},
        per_golfer_failures={"g1": 2, "g2": 0},
        reason_counts={"marker_dropout": 2},
        max_golfer_imbalance=0.4,
        status="attrition_exceeds_budget",
    )
    assert honest.qualifies is False


def test_numpy_scalars_still_satisfy_the_derivation_guard() -> None:
    """Recomputation must not narrow which numeric types the record accepts.

    Callers arriving from the trajectory pipelines hand over NumPy scalars, so
    the guard has to compare values rather than reject on Python-float identity.
    """
    audit = InverseDynamicsWorkAudit(
        w_hub_j=np.float64(120.0),
        w_wrist_j=np.float32(80.0),
        delta_kinetic_energy_j=np.float64(200.0),
        power_balance_residual_j=np.float64(0.0),
        denominator_j=np.float32(200.0),
        work_share_hub=np.float64(0.6),
        status="resolved",
    )
    assert audit.qualifies is True

    report = FailedAttritionReport(
        total_trials=10,
        passed_trials=8,
        failed_trials=2,
        attrition_rate=np.float64(0.2),
        per_golfer_trials={"g1": np.int64(5), "g2": np.int32(5)},
        per_golfer_failures={"g1": np.int64(2), "g2": np.int32(0)},
        reason_counts={"marker_dropout": 2},
        max_golfer_imbalance=np.float64(0.4),
        status="attrition_exceeds_budget",
    )
    assert report.qualifies is False


@pytest.mark.parametrize("bad", [None, "0.6", [0.6], True])
def test_non_numeric_summary_raises_value_error(bad: object) -> None:
    """A non-numeric summary is malformed input, refused with ValueError."""
    with pytest.raises(ValueError, match="work_share_hub"):
        InverseDynamicsWorkAudit(
            w_hub_j=120.0,
            w_wrist_j=80.0,
            delta_kinetic_energy_j=200.0,
            power_balance_residual_j=0.0,
            denominator_j=200.0,
            work_share_hub=bad,  # type: ignore[arg-type]
            status="resolved",
        )


def test_factory_output_satisfies_the_recomputed_invariants() -> None:
    """The shipped builders must remain constructible under the new guards."""
    audit = _audit(100.0)
    assert audit.qualifies is True
    assert audit.residual_fraction == pytest.approx(0.0, abs=1e-12)

    skewed_audit = _audit(1000.0)
    assert skewed_audit.status == "closure_violation"
    assert skewed_audit.qualifies is False

    reports = [
        audit_failed_attrition(
            _records([(f"t{i}", f"g{i % 3}", i % 7 != 0) for i in range(30)])
        ),
        audit_failed_attrition(_records([(f"t{i}", "g1", True) for i in range(12)])),
    ]
    for rep in reports:
        assert rep.attrition_rate == pytest.approx(
            rep.failed_trials / rep.total_trials, rel=1e-12, abs=1e-15
        )
        rates = list(rep.per_golfer_attrition.values())
        assert rep.max_golfer_imbalance == pytest.approx(
            max(rates) - min(rates), rel=1e-12, abs=1e-15
        )


def test_resolution_floor_cannot_be_bypassed_by_hand_building() -> None:
    """DbC: the resolution floor must bind the record, not only the builder.

    ``audit_inverse_dynamics_work_ledger`` refuses a sub-floor ledger, but the
    status it picked was never re-checked in ``__post_init__``, so the same
    physics could be hand-built straight into a qualifying ``resolved`` audit.
    """
    with pytest.raises(ValueError, match="below_resolution_floor"):
        InverseDynamicsWorkAudit(
            w_hub_j=0.6,
            w_wrist_j=0.39,
            delta_kinetic_energy_j=0.99,
            power_balance_residual_j=0.0,
            denominator_j=0.99,
            work_share_hub=0.6 / 0.99,
            status="resolved",
        )


def test_closure_violation_cannot_hide_behind_the_floor_status() -> None:
    """The reverse direction: a violated ledger may not read as "unresolvable".

    Reporting a 150 J miss as ``below_resolution_floor`` discards the closure
    violation instead of surfacing it, which is the outcome the gate exists to
    prevent (#16010 panel).
    """
    with pytest.raises(ValueError, match="closure_violation"):
        InverseDynamicsWorkAudit(
            w_hub_j=100.0,
            w_wrist_j=50.0,
            delta_kinetic_energy_j=0.0,
            power_balance_residual_j=150.0,
            denominator_j=150.0,
            work_share_hub=None,
            status="below_resolution_floor",
        )


def test_ledger_exactly_at_the_floor_is_still_qualifying() -> None:
    """Accepted-boundary half: the guard must stay failable, not absolute.

    A record that rejects the floor case *and* everything sitting exactly on it
    would silently void every honest audit near the registered budget.
    """
    at_floor = InverseDynamicsWorkAudit(
        w_hub_j=1.0,
        w_wrist_j=0.0,
        delta_kinetic_energy_j=1.0,
        power_balance_residual_j=0.0,
        denominator_j=1.0,
        work_share_hub=1.0,
        status="resolved",
    )
    assert at_floor.qualifies is True
    assert at_floor.status == "resolved"


def test_closure_violation_share_must_still_match_the_primitives() -> None:
    """A rejected ledger still reports a hub share, so that share is audited too.

    The builder emits ``work_share_hub`` for every status except the floor case,
    so deriving it only for ``resolved`` left a misreported share on the violated
    ledgers the panel actually reads.
    """
    with pytest.raises(ValueError, match="work_share_hub"):
        InverseDynamicsWorkAudit(
            w_hub_j=120.0,
            w_wrist_j=80.0,
            delta_kinetic_energy_j=2000.0,
            power_balance_residual_j=1800.0,
            denominator_j=200.0,
            work_share_hub=0.0,
            status="closure_violation",
        )
    honest = _audit(1000.0)
    assert honest.status == "closure_violation"
    assert honest.work_share_hub == pytest.approx(0.6)


@pytest.mark.parametrize(("passed", "failed"), [(11, -1), (-1, 11)])
def test_negative_trial_counts_are_refused(passed: int, failed: int) -> None:
    """DbC: counts are cardinalities, so the derived rate cannot go negative.

    ``attrition_rate`` is now recomputed from these fields, which makes them the
    last unbounded input to the verdict: 11 passed of 10 produced a negative
    rate inside both budgets and a fabricated ``qualified`` report.
    """
    with pytest.raises(ValueError, match="non-negative"):
        FailedAttritionReport(
            total_trials=10,
            passed_trials=passed,
            failed_trials=failed,
            attrition_rate=failed / 10,
            per_golfer_trials={"g1": 10},
            per_golfer_failures={"g1": 0},
            reason_counts={},
            max_golfer_imbalance=0.0,
            status="qualified",
        )


def test_golfer_failure_count_beyond_its_trials_is_refused() -> None:
    """A golfer cannot fail more trials than it took.

    The unit interval used to be a check on a caller-supplied rate map. It is now
    an arithmetic consequence of ``0 <= failures <= trials``, which makes the
    count bound the reachable guard instead of a range test on a declaration.
    """
    with pytest.raises(ValueError, match="cannot exceed"):
        FailedAttritionReport(
            total_trials=105,
            passed_trials=99,
            failed_trials=6,
            attrition_rate=6 / 105,
            per_golfer_trials={"A": 5, "B": 100},
            per_golfer_failures={"A": 6, "B": 0},
            reason_counts={"marker_dropout": 6},
            max_golfer_imbalance=0.0,
            status="qualified",
        )


def test_unit_interval_golfer_rates_are_still_accepted() -> None:
    """Accepted-boundary half for the rate range: 0.0 and 1.0 are legal."""
    rep = FailedAttritionReport(
        total_trials=4,
        passed_trials=2,
        failed_trials=2,
        attrition_rate=0.5,
        per_golfer_trials={"g1": 2, "g2": 2},
        per_golfer_failures={"g1": 2, "g2": 0},
        reason_counts={"marker_dropout": 2},
        max_golfer_imbalance=1.0,
        status="attrition_exceeds_budget",
    )
    assert rep.qualifies is False
    assert rep.max_golfer_imbalance == pytest.approx(1.0)


def _cohort() -> list[TrialOutcomeRecord]:
    """Fifteen real trials: g1 fails five of ten, g2 passes all five."""
    return (
        _records([(f"g1f{i}", "g1", False) for i in range(5)])
        + _records([(f"g1p{i}", "g1", True) for i in range(5)])
        + _records([(f"g2p{i}", "g2", True) for i in range(5)])
    )


def test_repeated_trial_ids_cannot_dilute_the_attrition_verdict() -> None:
    """DbC: a cohort is a set of trials, so a repeated trial_id is refused.

    ``audit_failed_attrition`` counted every record it was handed, so repeating
    a passed-trial id inflated both the aggregate denominator and the per-golfer
    denominators that produce the imbalance. Measured at head 08a9e91a34 on the
    same fifteen real trials: ``attrition_exceeds_budget`` (rate 0.333,
    imbalance 0.5) unpadded, ``qualified`` (rate 0.0435, imbalance 0.0455) after
    g1's five passed ids were repeated a hundred times. The qualification gate
    therefore turned inside out on itself through the documented public builder
    — review finding 4's "counts what it is told rather than observing
    failures", which rounds 19-20 closed for the records but not for the cohort.
    """
    assert audit_failed_attrition(_cohort()).qualifies is False
    padded = _cohort() + _records([(f"g1p{i % 5}", "g1", True) for i in range(100)])
    assert len({rec.trial_id for rec in padded}) == 15
    with pytest.raises(ValueError, match="Duplicate trial_id"):
        audit_failed_attrition(padded)


@pytest.mark.parametrize(
    ("reason_counts", "failed"),
    [
        ({"marker_dropout": 9}, 0),
        ({"marker_dropout": 4, "solver_diverged": 4}, 3),
        ({}, 3),
    ],
    ids=["invented", "over-partitioned", "unattributed"],
)
def test_reason_counts_must_partition_the_failed_trials(
    reason_counts: dict[str, int], failed: int
) -> None:
    """The reason ledger is a partition of the failures, not free annotation.

    ``qualifies`` never reads ``reason_counts``, which is why an earlier pass
    called it cosmetic: it is still the field the wave reports, and a qualified
    record used to be able to state 500 invented failures beside
    ``failed_trials=0``.
    """
    with pytest.raises(ValueError, match="reason_counts"):
        FailedAttritionReport(
            total_trials=10,
            passed_trials=10 - failed,
            failed_trials=failed,
            attrition_rate=failed / 10,
            per_golfer_trials={"g1": 10},
            per_golfer_failures={"g1": failed},
            reason_counts=reason_counts,
            max_golfer_imbalance=0.0,
            status="qualified" if failed / 10 <= 0.15 else "attrition_exceeds_budget",
        )


@pytest.mark.parametrize(
    "reason_counts",
    [
        {"marker_dropout": -1, "solver_diverged": 4},
        {"marker_dropout": 2.5},
        {"marker_dropout": True},
        {7: 3},
        {"  ": 3},
    ],
    ids=["negative", "fractional", "boolean", "non-str key", "blank key"],
)
def test_malformed_reason_entries_are_refused(
    reason_counts: dict[object, object],
) -> None:
    """Counts are cardinalities and keys are labels the report is read by."""
    with pytest.raises(ValueError, match="reason_counts"):
        FailedAttritionReport(
            total_trials=10,
            passed_trials=7,
            failed_trials=3,
            attrition_rate=0.3,
            per_golfer_trials={"g1": 10},
            per_golfer_failures={"g1": 3},
            reason_counts=reason_counts,  # type: ignore[arg-type]
            max_golfer_imbalance=0.0,
            status="attrition_exceeds_budget",
        )


def test_exact_reason_partition_is_still_accepted() -> None:
    """Accepted-boundary half: the partition guard must stay failable.

    A guard that refused every hand-built reason ledger would be as useless as
    the unreachable ``-1 <= share <= 1`` clip removed in finding 3.
    """
    rep = FailedAttritionReport(
        total_trials=10,
        passed_trials=7,
        failed_trials=3,
        attrition_rate=0.3,
        per_golfer_trials={"g1": 4, "g2": 6},
        per_golfer_failures={"g1": 3, "g2": 0},
        reason_counts={"marker_dropout": 2, "solver_diverged": 1},
        max_golfer_imbalance=0.75,
        status="attrition_exceeds_budget",
    )
    assert rep.qualifies is False
    assert sum(rep.reason_counts.values()) == rep.failed_trials


def test_zero_failure_cohorts_may_not_claim_a_cause() -> None:
    """A clean cohort has no failures to attribute, so the ledger stays empty."""
    rep = FailedAttritionReport(
        total_trials=6,
        passed_trials=6,
        failed_trials=0,
        attrition_rate=0.0,
        per_golfer_trials={"g1": 6},
        per_golfer_failures={"g1": 0},
        reason_counts={},
        max_golfer_imbalance=0.0,
        status="qualified",
    )
    assert rep.qualifies is True


def test_status_binds_the_derived_denominator_not_the_tolerated_one() -> None:
    """The verdict must read derived primitives, not the declared summary.

    ``_require_derived`` accepts a declaration within ``_DERIVATION_RTOL`` of the
    derived value, and the floor comparison then read that *declared* number, so
    a ledger whose real denominator is 0.99999999995 J — under the 1.0 J
    resolution floor — could still be filed ``resolved`` by declaring
    1.00000000005 J. Harmless in joules, but it is the exact seam the
    recomputation guards exist to close, and the stored-field read contradicted
    the module's own docstring.
    """
    with pytest.raises(ValueError, match="below_resolution_floor"):
        InverseDynamicsWorkAudit(
            w_hub_j=0.99999999995,
            w_wrist_j=0.0,
            delta_kinetic_energy_j=0.99999999995,
            power_balance_residual_j=0.0,
            denominator_j=1.00000000005,
            work_share_hub=0.9999999999,
            status="resolved",
        )


def _lopsided_cohort() -> list[TrialOutcomeRecord]:
    """One hundred five real trials: golfer A fails all five, golfer B is clean."""
    return _records([(f"a{i}", "A", False) for i in range(5)]) + _records(
        [(f"b{i}", "B", True) for i in range(100)]
    )


def test_rate_map_is_no_longer_a_constructor_input() -> None:
    """The imbalance verdict's input may not be handed over as a rate map.

    Measured at head 25f2006cfde: ``audit_failed_attrition`` returned
    ``golfer_imbalance_exceeds_budget`` (imbalance 1.0) for this cohort, while a
    hand-built report on the same truthful aggregates returned ``qualified``. A
    report stating five failed trials beside a 0.0 attrition rate for every
    golfer was accepted, because nothing tied ``per_golfer_attrition`` to the
    counts the same record publishes.
    """
    with pytest.raises(TypeError, match="per_golfer_attrition"):
        FailedAttritionReport(  # type: ignore[call-arg]
            total_trials=105,
            passed_trials=100,
            failed_trials=5,
            attrition_rate=5 / 105,
            per_golfer_attrition={"A": 0.0, "B": 0.0},
            reason_counts={"marker_dropout": 5},
            max_golfer_imbalance=0.0,
            status="qualified",
        )


def test_allocation_must_account_for_every_failed_trial() -> None:
    """DbC: the per-golfer failures are a partition of the published failures."""
    with pytest.raises(ValueError, match="per_golfer_failures"):
        FailedAttritionReport(
            total_trials=105,
            passed_trials=100,
            failed_trials=5,
            attrition_rate=5 / 105,
            per_golfer_trials={"A": 5, "B": 100},
            per_golfer_failures={"A": 0, "B": 0},
            reason_counts={"marker_dropout": 5},
            max_golfer_imbalance=0.0,
            status="qualified",
        )


def test_allocation_denominators_must_sum_to_the_cohort() -> None:
    """The per-golfer denominators are the cohort, not a free annotation."""
    with pytest.raises(ValueError, match="per_golfer_trials"):
        FailedAttritionReport(
            total_trials=105,
            passed_trials=99,
            failed_trials=6,
            attrition_rate=6 / 105,
            per_golfer_trials={"A": 5, "B": 10},
            per_golfer_failures={"A": 5, "B": 1},
            reason_counts={"marker_dropout": 6},
            max_golfer_imbalance=1.0,
            status="golfer_imbalance_exceeds_budget",
        )


@pytest.mark.parametrize(
    ("trials", "failures"),
    [
        ({"A": 5, "B": 100}, {"A": -1, "B": 6}),
        ({"A": 5, "B": 100}, {"A": 2.5, "B": 2.5}),
        ({"A": 5, "B": 100}, {"A": True, "B": 4}),
        ({"A": 0, "B": 105}, {"A": 0, "B": 5}),
        ({"A": 5, "B": 100}, {"A": 5, "C": 0}),
        ({"A": 5, "  ": 100}, {"A": 5, "  ": 0}),
    ],
    ids=[
        "negative",
        "fractional",
        "boolean",
        "zero-denominator",
        "unknown-golfer",
        "blank-key",
    ],
)
def test_malformed_allocations_are_refused(
    trials: dict[str, object], failures: dict[str, object]
) -> None:
    """Counts are cardinalities bounded by their own golfer's trial count."""
    with pytest.raises(ValueError, match="per_golfer"):
        FailedAttritionReport(
            total_trials=105,
            passed_trials=100,
            failed_trials=5,
            attrition_rate=5 / 105,
            per_golfer_trials=trials,  # type: ignore[arg-type]
            per_golfer_failures=failures,  # type: ignore[arg-type]
            reason_counts={"marker_dropout": 5},
            max_golfer_imbalance=0.0,
            status="qualified",
        )


def test_honest_integer_allocation_is_still_accepted() -> None:
    """Accepted-boundary half: a consistent allocation must still construct.

    A guard that refused every allocation would be as useless as the
    tautological ``-1 <= share <= 1`` assertion removed in finding 3. This one is
    also the residual the record cannot see: spreading A's five failures onto B
    is integer-feasible and qualifies, so the allocation is only as honest as the
    cohort handed to ``audit_failed_attrition``.
    """
    rep = FailedAttritionReport(
        total_trials=105,
        passed_trials=100,
        failed_trials=5,
        attrition_rate=5 / 105,
        per_golfer_trials={"A": 5, "B": 100},
        per_golfer_failures={"A": 0, "B": 5},
        reason_counts={"marker_dropout": 5},
        max_golfer_imbalance=0.05,
        status="qualified",
    )
    assert rep.qualifies is True
    assert dict(rep.per_golfer_attrition) == {"A": 0.0, "B": 0.05}


def test_declared_imbalance_must_match_the_count_derived_spread() -> None:
    """The spread is derived from the counts, so it cannot be declared away."""
    with pytest.raises(ValueError, match="max_golfer_imbalance"):
        FailedAttritionReport(
            total_trials=105,
            passed_trials=100,
            failed_trials=5,
            attrition_rate=5 / 105,
            per_golfer_trials={"A": 5, "B": 100},
            per_golfer_failures={"A": 5, "B": 0},
            reason_counts={"marker_dropout": 5},
            max_golfer_imbalance=0.0,
            status="golfer_imbalance_exceeds_budget",
        )


def test_verdict_reads_the_derived_spread_not_the_tolerated_declaration() -> None:
    """``_DERIVATION_RTOL`` slack must not be a laundering seam.

    A declaration only has to agree with the derived value to ``1e-9`` relative,
    and the imbalance budget sits where that slack straddles it: two golfers at
    2/5 and 10/100 give a spread of 0.30000000000000004, which is over the 0.3
    budget, while a declared 0.3 is under it and still passes the agreement
    check. Reading the declaration therefore turned a rejected cohort into
    ``qualified`` — the same seam closed for the work ledger in the previous
    round (#16029 review finding 4's class).
    """
    with pytest.raises(ValueError, match="attrition status"):
        FailedAttritionReport(
            total_trials=105,
            passed_trials=93,
            failed_trials=12,
            attrition_rate=12 / 105,
            per_golfer_trials={"A": 5, "B": 100},
            per_golfer_failures={"A": 2, "B": 10},
            reason_counts={"marker_dropout": 12},
            max_golfer_imbalance=0.3,
            status="qualified",
        )


def test_rate_exactly_on_the_budget_is_not_refused() -> None:
    """Accepted-boundary half for reading derived values.

    Fifteen failed trials of a hundred sits exactly on the registered attrition
    budget, which the gate treats as inside it. Deriving the verdict must not
    shift that boundary, so a record declaring the next float up still qualifies
    on the counts it actually carries.
    """
    rep = FailedAttritionReport(
        total_trials=100,
        passed_trials=85,
        failed_trials=15,
        attrition_rate=np.float64(0.15000000000000002),
        per_golfer_trials={"A": 50, "B": 50},
        per_golfer_failures={"A": 15, "B": 0},
        reason_counts={"marker_dropout": 15},
        max_golfer_imbalance=0.3,
        status="qualified",
    )
    assert rep.qualifies is True
    assert rep.attrition_rate == pytest.approx(0.15)


def test_empty_allocation_cannot_certify_a_cohort() -> None:
    """A report must say who the failures belong to, not only how many.

    The sum and key-set guards already refuse an empty allocation, so this pins
    the behaviour rather than a dedicated branch — the mutation sweep showed such
    a branch never changes a verdict.
    """
    with pytest.raises(ValueError, match="per_golfer_trials must sum"):
        FailedAttritionReport(
            total_trials=105,
            passed_trials=100,
            failed_trials=5,
            attrition_rate=5 / 105,
            per_golfer_trials={},
            per_golfer_failures={},
            reason_counts={"marker_dropout": 5},
            max_golfer_imbalance=0.0,
            status="qualified",
        )
    with pytest.raises(ValueError, match="same golfers"):
        FailedAttritionReport(
            total_trials=105,
            passed_trials=100,
            failed_trials=5,
            attrition_rate=5 / 105,
            per_golfer_trials={"A": 5, "B": 100},
            per_golfer_failures={},
            reason_counts={"marker_dropout": 5},
            max_golfer_imbalance=0.0,
            status="qualified",
        )


def test_builder_publishes_the_allocation_it_counted() -> None:
    """The shipped path records the denominators it used, and derives its rates."""
    rep = audit_failed_attrition(_lopsided_cohort())
    assert dict(rep.per_golfer_trials) == {"A": 5, "B": 100}
    assert dict(rep.per_golfer_failures) == {"A": 5, "B": 0}
    assert dict(rep.per_golfer_attrition) == {"A": 1.0, "B": 0.0}
    assert rep.max_golfer_imbalance == pytest.approx(1.0)
    assert rep.qualifies is False
    assert rep.status == "golfer_imbalance_exceeds_budget"


def test_numpy_integer_counts_are_accepted_and_floats_are_not() -> None:
    """Counts arrive from NumPy reducers, so integer scalars must pass.

    A float count means the caller back-computed the allocation from a rate,
    which is the laundering path this round closes, so it is refused even when it
    happens to be integral.
    """
    rep = FailedAttritionReport(
        total_trials=105,
        passed_trials=100,
        failed_trials=5,
        attrition_rate=np.float64(5 / 105),
        per_golfer_trials={"A": np.int64(5), "B": np.int32(100)},
        per_golfer_failures={"A": np.int64(5), "B": np.int32(0)},
        reason_counts={"marker_dropout": 5},
        max_golfer_imbalance=np.float32(1.0),
        status="golfer_imbalance_exceeds_budget",
    )
    assert dict(rep.per_golfer_attrition) == {"A": 1.0, "B": 0.0}

    with pytest.raises(ValueError, match="per_golfer_trials"):
        FailedAttritionReport(
            total_trials=105,
            passed_trials=100,
            failed_trials=5,
            attrition_rate=5 / 105,
            per_golfer_trials={"A": 5.0, "B": 100.0},
            per_golfer_failures={"A": 5, "B": 0},
            reason_counts={"marker_dropout": 5},
            max_golfer_imbalance=1.0,
            status="golfer_imbalance_exceeds_budget",
        )


def test_200j_work_closure_failure_with_zero_work_never_masks_as_below_floor() -> None:
    """FC-024b: a 200 J work-closure failure with zero work must fail loudly."""
    t3 = np.array([0.0, 0.5, 1.0])
    rep = audit_inverse_dynamics_work_ledger(
        t3, np.zeros(3), np.zeros(3), np.array([0.0, 100.0, 200.0])
    )
    assert rep.status == "closure_violation" and not rep.qualifies
    assert rep.power_balance_residual_j == pytest.approx(200.0)
    assert rep.work_share_hub == pytest.approx(0.0)


def test_200j_work_closure_failure_with_subfloor_work_never_masks_as_below_floor() -> (
    None
):
    """FC-024b: sub-floor work with a 200 J miss must be closure_violation."""
    t3 = np.array([0.0, 0.5, 1.0])
    rep = audit_inverse_dynamics_work_ledger(
        t3, np.full(3, 0.2), np.full(3, 0.2), np.array([0.0, 100.2, 200.4])
    )
    assert rep.denominator_j == pytest.approx(0.4)
    assert rep.power_balance_residual_j == pytest.approx(200.0)
    assert rep.status == "closure_violation" and not rep.qualifies
    assert rep.work_share_hub == pytest.approx(0.5)


def test_hand_built_200j_failure_cannot_claim_below_resolution_floor() -> None:
    """FC-024b DbC: hand-built 200 J closure failure cannot claim floor status."""
    with pytest.raises(ValueError, match="closure_violation"):
        InverseDynamicsWorkAudit(
            0.0, 0.0, 200.0, 200.0, 0.0, None, "below_resolution_floor"
        )


def test_subfloor_work_with_resolvable_dke_violation_fails_closed() -> None:
    """FC-024b: sub-floor work denominator cannot mask a resolvable dKE miss."""
    t3 = np.array([0.0, 0.5, 1.0])
    rep_dke = audit_inverse_dynamics_work_ledger(
        t3, np.full(3, 0.4), np.full(3, 0.4), np.array([0.0, 0.6, 1.2])
    )
    assert rep_dke.denominator_j == pytest.approx(0.8)
    assert rep_dke.status == "closure_violation" and not rep_dke.qualifies
    rep_res = audit_inverse_dynamics_work_ledger(
        t3, np.full(3, 0.4), np.full(3, 0.4), np.array([0.0, -0.4, -0.8])
    )
    assert rep_res.denominator_j == pytest.approx(0.8)
    assert rep_res.power_balance_residual_j == pytest.approx(1.6)
    assert rep_res.status == "closure_violation" and not rep_res.qualifies
