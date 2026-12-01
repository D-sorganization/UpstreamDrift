"""Unit tests for CF/CP WP-2 uncertainty propagation and inverse-dynamics work ledger."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.biomechanics.cf_cp_uncertainty_ledger import (
    FailedAttritionReport,
    InverseDynamicsWorkAudit,
    ObservableUncertaintySummary,
    PropagatedUncertaintyReport,
    TrialOutcomeRecord,
    UncertaintyNoiseConfig,
    audit_failed_attrition,
    audit_inverse_dynamics_work_ledger,
    propagate_observable_uncertainty,
)

pytestmark = pytest.mark.unit


def _make_swing(n: int = 81) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a planar circular hub arc with radially outward shaft."""
    t = np.linspace(0.0, 0.8, n)
    c, s, z = np.cos(4.0 * t), np.sin(4.0 * t), np.zeros_like(t)
    hub = np.column_stack([0.5 * c, 0.5 * s, z])
    return t, hub, np.column_stack([1.5 * c, 1.5 * s, z])


def test_uncertainty_noise_config_validation() -> None:
    """Validate bounds on UncertaintyNoiseConfig fields."""
    cases = [
        ({"n_draws": 9}, "n_draws"),
        ({"n_draws": True}, "n_draws"),
        ({"so3_sigma_rad": -0.1}, "so3_sigma_rad"),
        ({"seed": -1}, "seed"),
    ]
    for kwargs, match in cases:
        with pytest.raises(ValueError, match=match):
            UncertaintyNoiseConfig(**kwargs)  # type: ignore[arg-type]


def test_propagate_so3_invariance_and_noise() -> None:
    """Verify SO(3) invariance, determinism, and scale/timing/position spread."""
    t, hub, head = _make_swing()

    def _run(**kw: float | int) -> PropagatedUncertaintyReport:
        """Run propagation with given config overrides."""
        cfg = UncertaintyNoiseConfig(**kw)  # type: ignore[arg-type]
        return propagate_observable_uncertainty(t, hub, head, cfg)

    rep = _run(so3_sigma_rad=0.35, n_draws=25, seed=42)
    assert isinstance(rep, PropagatedUncertaintyReport)
    assert isinstance(rep.kappa_h, ObservableUncertaintySummary)
    assert rep == _run(so3_sigma_rad=0.35, n_draws=25, seed=42)
    obs = (rep.kappa_h, rep.psi_hub, rep.shaft_rate, rep.hub_rate)
    assert [o.mean for o in obs] == pytest.approx([2.0, np.pi / 2, 4.0, 4.0], rel=1e-2)
    assert all(o.std < 1e-10 and o.n_valid_draws == 25 for o in obs)

    s_rep = _run(calibration_scale_sigma=0.05, n_draws=30, seed=7)
    assert s_rep.kappa_h.std > 1e-3
    assert max(s_rep.psi_hub.std, s_rep.shaft_rate.std, s_rep.hub_rate.std) < 1e-10
    assert _run(timing_skew_sigma_s=0.004, n_draws=30, seed=11).psi_hub.std > 1e-4
    p_rep = _run(hub_position_sigma_m=0.002, n_draws=30, seed=19)
    assert p_rep.kappa_h.std > 0.0 and p_rep.hub_rate.std > 0.0
    assert p_rep.kappa_h.draw_low_quantile < p_rep.kappa_h.draw_high_quantile


def test_propagate_rejects_invalid_inputs() -> None:
    """Fail closed on malformed trajectories or degenerate geometry."""
    t, hub, head = _make_swing(n=10)
    cfg = UncertaintyNoiseConfig(n_draws=10, seed=1)
    for bad_t, bad_hub, bad_head, match in [
        (t[::-1], hub, head, "strictly increasing"),
        (t, hub[:-1], head, "shape"),
        (t, hub, hub.copy(), "degenerate"),
    ]:
        with pytest.raises(ValueError, match=match):
            propagate_observable_uncertainty(bad_t, bad_hub, bad_head, cfg)


def test_work_ledger_resolved_and_floor() -> None:
    """Verify trapezoidal integration, signed share, closure gate, resolution floor, ztcf."""
    fn = audit_inverse_dynamics_work_ledger
    t5 = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    a = fn(t5, np.full(5, 60.0), np.full(5, 40.0), 100.0 * t5)
    assert isinstance(a, InverseDynamicsWorkAudit)
    assert [a.w_hub_j, a.w_wrist_j, a.delta_kinetic_energy_j] == pytest.approx(
        [120, 80, 200]
    )
    assert a.power_balance_residual_j == pytest.approx(0.0, abs=1e-12)
    assert [a.denominator_j, a.work_share_hub] == pytest.approx([200.0, 0.6])
    assert a.status == "resolved" and a.ztcf_3d_status == "unavailable"

    opp = fn(t5, np.full(5, 50.0), np.full(5, -50.0), 100.0 * t5)
    assert opp.work_share_hub == pytest.approx(0.5)
    # ``-1 <= share <= 1`` was true for every input of share = W_hub /
    # (|W_hub| + |W_wrist|), so it audited nothing (#16029 review, finding 3).
    # The residual behind this fixture is the audited quantity: net work 0
    # against delta KE 200 is a 100 % miss and must not read as closed.
    assert opp.residual_fraction == pytest.approx(1.0)
    assert opp.status == "closure_violation" and opp.qualifies is False

    neg = fn(t5, np.full(5, -60.0), np.full(5, 40.0), -20.0 * t5)
    assert neg.status == "resolved"
    assert neg.work_share_hub == pytest.approx(-0.6)

    t3 = np.array([0.0, 0.5, 1.0])
    low = fn(t3, np.full(3, 0.1), np.full(3, -0.2), np.zeros(3), work_floor_j=1.0)
    assert low.status == "below_resolution_floor" and low.work_share_hub is None
    assert low.ztcf_3d_status == "unavailable"
    with pytest.raises(ValueError, match="ztcf_3d_status"):
        InverseDynamicsWorkAudit(
            10.0, 5.0, 15.0, 0.0, 15.0, 0.6, "resolved", "available"
        )
    with pytest.raises(ValueError, match="work_floor_j"):
        fn(t3, np.ones(3), np.ones(3), np.ones(3), work_floor_j=0.0)


def test_attrition_audit_summary_and_fail_closed() -> None:
    """Compute cohort attrition breakdown, golfer imbalance, and fail closed on invalid records."""
    outcomes = [
        TrialOutcomeRecord("t1", "g1", True, None),
        TrialOutcomeRecord("t2", "g1", True, None),
        TrialOutcomeRecord("t3", "g2", False, "marker_dropout"),
        TrialOutcomeRecord("t4", "g2", False, "solver_diverged"),
        TrialOutcomeRecord("t5", "g3", True, None),
        TrialOutcomeRecord("t6", "g3", False, "marker_dropout"),
    ]
    rep = audit_failed_attrition(outcomes)
    assert isinstance(rep, FailedAttritionReport)
    assert (rep.total_trials, rep.passed_trials, rep.failed_trials) == (6, 3, 3)
    assert rep.attrition_rate == pytest.approx(0.5)
    assert dict(rep.reason_counts) == {"marker_dropout": 2, "solver_diverged": 1}
    assert rep.per_golfer_attrition == {"g1": 0.0, "g2": 1.0, "g3": 0.5}
    assert rep.max_golfer_imbalance == pytest.approx(1.0)

    with pytest.raises(ValueError, match="empty"):
        audit_failed_attrition([])
    with pytest.raises(ValueError, match="trial_id"):
        TrialOutcomeRecord("", "g1", False, "dropout")


def test_trial_outcome_record_refuses_non_string_fields() -> None:
    """Refuse non-string identifiers/reasons with ValueError, not AttributeError."""
    cases = [
        ({"trial_id": 5}, "trial_id must be a non-empty string"),
        ({"golfer_id": None}, "golfer_id must be a non-empty string"),
        ({"failure_reason": 12.5}, "failure_reason must be non-empty"),
    ]
    for override, match in cases:
        fields = {
            "trial_id": "t1",
            "golfer_id": "g1",
            "passed": False,
            "failure_reason": "marker_dropout",
        }
        fields.update(override)
        with pytest.raises(ValueError, match=match):
            TrialOutcomeRecord(**fields)  # type: ignore[arg-type]


def test_trial_outcome_record_refuses_reason_on_passed_trial() -> None:
    """A passed trial carrying a failure reason is refused by the record itself.

    ``audit_failed_attrition`` rejected this pair, but the guard lived only in
    that one caller: constructing the record directly published a trial that
    both passed and failed for a stated reason, which is the builder-only
    invariant hole the other WP-2 records close for every guarded field.
    """
    with pytest.raises(ValueError, match="failure_reason"):
        TrialOutcomeRecord("t1", "g1", True, "unexpected")
    # Both legal shapes still construct.
    assert TrialOutcomeRecord("t1", "g1", True, None).failure_reason is None
    assert TrialOutcomeRecord("t2", "g1", False, "marker_dropout").passed is False


def test_uncertainty_summary_refuses_impossible_records() -> None:
    """A published draw summary cannot state a value no sample set can produce.

    Every other record in this module refuses a field its own primitives
    contradict; ``ObservableUncertaintySummary`` was the last one with no guard
    at all, so a hand-built report could publish ``NaN``, a negative spread, an
    inverted quantile bracket or a summary of zero draws.
    """
    good = ObservableUncertaintySummary(1.0, 0.25, 0.5, 1.5, 40)
    assert good.n_valid_draws == 40
    cases = [
        ({"mean": float("nan")}, "mean"),
        ({"mean": float("inf")}, "mean"),
        ({"mean": "1.0"}, "mean"),
        ({"std": float("nan")}, "std"),
        ({"std": -1.0}, "std"),
        ({"draw_low_quantile": float("nan")}, "draw_low_quantile"),
        ({"draw_low_quantile": 1.5, "draw_high_quantile": 0.5}, "draw_low_quantile"),
        ({"n_valid_draws": 0}, "n_valid_draws"),
        ({"n_valid_draws": -3}, "n_valid_draws"),
        ({"n_valid_draws": 12.5}, "n_valid_draws"),
        ({"n_valid_draws": "40"}, "n_valid_draws"),
        ({"n_valid_draws": True}, "n_valid_draws"),
    ]
    for override, match in cases:
        fields: dict[str, float | int | str] = {
            "mean": 1.0,
            "std": 0.25,
            "draw_low_quantile": 0.5,
            "draw_high_quantile": 1.5,
            "n_valid_draws": 40,
        }
        fields.update(override)
        with pytest.raises(ValueError, match=match):
            ObservableUncertaintySummary(**fields)  # type: ignore[arg-type]


def test_single_draw_summary_cannot_claim_a_spread() -> None:
    """One valid draw has no spread and no interval width, by ``_summarize_samples``."""
    for std, low, high in ((0.5, 0.5, 1.5), (0.0, 0.5, 1.5), (0.25, 1.0, 1.0)):
        with pytest.raises(ValueError, match="single valid draw"):
            ObservableUncertaintySummary(1.0, std, low, high, 1)
    assert ObservableUncertaintySummary(1.0, 0.0, 1.0, 1.0, 1).std == 0.0


def test_report_summaries_share_one_draw_count() -> None:
    """The four observables come from one draw loop, so they share a draw count.

    ``propagate_observable_uncertainty`` appends every accepted draw to all
    four buckets, so a report whose observables disagree about how many draws
    survived describes a run that cannot have happened.
    """

    def _summary(draws: int) -> ObservableUncertaintySummary:
        """A legal summary carrying ``draws`` valid draws."""
        return ObservableUncertaintySummary(1.0, 0.25, 0.5, 1.5, draws)

    with pytest.raises(ValueError, match="n_valid_draws"):
        PropagatedUncertaintyReport(
            _summary(40), _summary(40), _summary(40), _summary(3)
        )
    report = PropagatedUncertaintyReport(*(_summary(40) for _ in range(4)))
    assert report.shaft_rate.n_valid_draws == 40


def test_propagate_builder_satisfies_the_summary_contract() -> None:
    """The shipped propagation path still constructs under the new guards."""
    t, hub, head = _make_swing(n=25)
    rep = propagate_observable_uncertainty(
        t, hub, head, UncertaintyNoiseConfig(so3_sigma_rad=0.35, n_draws=12, seed=5)
    )
    obs = (rep.kappa_h, rep.psi_hub, rep.shaft_rate, rep.hub_rate)
    assert {o.n_valid_draws for o in obs} == {12}
    assert all(o.std >= 0.0 and np.isfinite(o.mean) for o in obs)
    assert all(o.draw_low_quantile <= o.draw_high_quantile for o in obs)


def test_summary_normalises_numpy_scalars() -> None:
    """A numpy-produced summary is stored as plain ``float``/``int``."""
    arr = np.array([1.0, 1.2, 0.9, 1.1])
    summary = ObservableUncertaintySummary(
        np.float64(arr.mean()),
        np.std(arr, ddof=1),
        np.percentile(arr, 2.5),
        np.percentile(arr, 97.5),
        np.int64(arr.size),
    )
    assert type(summary.mean) is float
    assert type(summary.std) is float
    assert type(summary.n_valid_draws) is int
    assert summary.n_valid_draws == 4


def test_reason_counts_accept_a_numpy_integer_tally() -> None:
    """``reason_counts`` follows the same integer rule as the per-golfer maps.

    ``_count`` accepts ``np.integer`` for ``per_golfer_trials`` while the reason
    ledger rejected it, so the natural producer of a tally (``np.bincount``)
    raised on an honest record. Widening one path to the other invents nothing.
    """
    rep = FailedAttritionReport(
        total_trials=10,
        passed_trials=8,
        failed_trials=2,
        attrition_rate=0.2,
        per_golfer_trials={"g1": 10},
        per_golfer_failures={"g1": 2},
        reason_counts={"marker_dropout": np.int64(2)},
        max_golfer_imbalance=0.0,
        status="attrition_exceeds_budget",
    )
    assert dict(rep.reason_counts) == {"marker_dropout": 2}
    assert rep.qualifies is False
    with pytest.raises(ValueError, match="reason_counts\\['bad'\\]"):
        FailedAttritionReport(
            total_trials=10,
            passed_trials=8,
            failed_trials=2,
            attrition_rate=0.2,
            per_golfer_trials={"g1": 10},
            per_golfer_failures={"g1": 2},
            reason_counts={"bad": True},
            max_golfer_imbalance=0.0,
            status="attrition_exceeds_budget",
        )


def test_non_real_numbers_refuse_with_value_error() -> None:
    """Every numeric boundary refuses a non-number with ValueError, not TypeError.

    ``_finite`` already carried this contract; ``_validate_finite`` handed the
    value straight to ``np.isfinite``, so a string or ``None`` escaped as a
    numpy ``TypeError`` instead.
    """
    times = np.linspace(0.0, 1.0, 3)
    for bad in ("0.1", None, [0.1], object()):
        with pytest.raises(ValueError, match="so3_sigma_rad"):
            UncertaintyNoiseConfig(so3_sigma_rad=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="work_floor_j"):
            audit_inverse_dynamics_work_ledger(
                times,
                np.full(3, 60.0),
                np.full(3, 40.0),
                np.full(3, 100.0),
                work_floor_j=bad,  # type: ignore[arg-type]
            )
