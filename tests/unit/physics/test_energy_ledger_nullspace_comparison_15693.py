"""Tests for Slice 5 null-space strategy ledger comparison (#15693)."""

from __future__ import annotations

from dataclasses import fields, replace

import pytest

from src.shared.python.physics import energy_ledger_charts as elch
from src.shared.python.physics import energy_ledger_contract as elc
from src.shared.python.physics import energy_ledger_evaluator as ele
from src.shared.python.physics import energy_ledger_nullspace_comparison as elnc


def _f(val: object) -> float:
    """Assert val is a float and return it typed for mypy."""
    assert isinstance(val, float)
    return val


def _sc(v: object, f: float) -> object:
    """Scale scalar or 3-vector ledger field while preserving UNAVAILABLE."""
    if isinstance(v, elc.UnavailableType):
        return v
    return (v[0] * f, v[1] * f, v[2] * f) if isinstance(v, tuple) else float(v) * f  # type: ignore[arg-type]


def _split(
    ser: elc.EnergyLedgerSeries, fracs: tuple[float, ...]
) -> tuple[ele.SegmentEnergyRecord, ...]:
    """Partition an EnergyLedgerSeries into conservative per-segment records."""
    sch, eng, av, recs = ser.schema_version, ser.engine, ser.availability, []
    keys = tuple(f.name for f in fields(elc.EnergyLedgerStep) if f.name != "time_s")
    for i, f in enumerate(fracs):
        st = tuple(
            replace(s, **{k: _sc(getattr(s, k), f) for k in keys}) for s in ser.steps
        )  # type: ignore[arg-type]
        m = ser.mass_kg * f if ser.mass_kg is not None else None
        s_ser = elc.EnergyLedgerSeries(sch, eng, av, st, m)
        recs.append(ele.SegmentEnergyRecord(f"s_{i}", s_ser))
    return tuple(recs)


def _entry(
    sid: str, tq: float = 10.0, leak: float = 0.0
) -> elnc.NullSpaceBundleLedgerInput:
    """Build a synthetic NullSpaceBundleLedgerInput from driven pendulum."""
    ser = elc.build_driven_pendulum_analytic_fixture(
        torque_nm=tq, duration_s=0.2, dt_s=0.01
    )
    if leak != 0.0:
        steps = list(ser.steps)
        steps[-1] = replace(steps[-1], kinetic_j=_f(steps[-1].kinetic_j) + leak)
        ser = replace(ser, steps=tuple(steps))
    return elnc.NullSpaceBundleLedgerInput(
        sid, f"b-{sid}", "k0", "w0", ser, _split(ser, (0.4, 0.6))
    )


@pytest.mark.unit
@pytest.mark.validates_physics
def test_compare_matched_strategies_ranks_pareto_and_deltas() -> None:
    """Matched strategies rank deterministically and compute Pareto front & deltas."""
    b = _entry("b", 12.0)
    lo = _entry("lo", 6.0, 2e-4)
    dm = _entry("dm", 16.0, 5e-4)
    fn = elnc.compare_nullspace_strategy_ledgers
    r1 = fn((dm, b, lo), baseline_strategy_id="b")
    r2 = fn((lo, dm, b), baseline_strategy_id="b")
    assert r1.to_dict() == r2.to_dict()
    assert r1.kinematics_matched and r1.club_wrench_matched and not r1.excluded_reasons
    by = {m.strategy_id: m for m in r1.metrics}
    assert (by["lo"].work_rank, by["b"].work_rank, by["dm"].work_rank) == (1, 2, 3)
    assert (by["b"].residual_rank, by["lo"].residual_rank) == (1, 2)
    assert set(r1.pareto_front_ids) == {"lo", "b"}
    dl = {d.strategy_id: d for d in r1.deltas_vs_baseline}
    assert _f(dl["lo"].delta_actuator_work_j) < 0.0
    assert _f(dl["b"].delta_actuator_work_j) == pytest.approx(0.0)


@pytest.mark.unit
def test_fail_closed_validation_and_digest_mismatch() -> None:
    """Empty, duplicate, missing baseline, and digest mismatch fail closed."""
    fn, b = elnc.compare_nullspace_strategy_ledgers, _entry("b")
    bk = replace(_entry("k"), kinematics_digest="x")
    bw = replace(_entry("w"), club_wrench_digest="y")
    cases = [
        ((), "b", "non-empty"),
        ((b, b), "b", "duplicate"),
        ((b,), "missing", "baseline"),
        ((b, bk), "b", "kinematics_digest"),
        ((b, bw), "b", "club_wrench_digest"),
    ]
    for bad_entries, base_id, msg in cases:
        with pytest.raises(ValueError, match=msg):
            fn(bad_entries, baseline_strategy_id=base_id)


@pytest.mark.unit
def test_allow_mismatched_excludes_with_explicit_reasons() -> None:
    """allow_mismatched=True excludes non-matching entries and records reasons."""
    b = _entry("b")
    bk = replace(_entry("bk"), kinematics_digest="x")
    bw = replace(_entry("bw"), club_wrench_digest="y")
    r = elnc.compare_nullspace_strategy_ledgers(
        (b, bk, bw), baseline_strategy_id="b", allow_mismatched=True
    )
    assert not r.kinematics_matched and not r.club_wrench_matched
    assert [m.strategy_id for m in r.metrics] == ["b"]
    assert "kinematics_digest" in r.excluded_reasons["bk"]
    assert "club_wrench_digest" in r.excluded_reasons["bw"]


@pytest.mark.unit
def test_unavailable_channels_preserved_and_competition_ties() -> None:
    """UNAVAILABLE channels stay UNAVAILABLE and ties share competition ranks."""
    b, tie, u = _entry("b"), _entry("b_tie"), elc.UNAVAILABLE
    ser = b.ledger_series
    av = replace(ser.availability, actuator_work=False, angular_momentum=False)
    st = tuple(
        replace(s, actuator_work_j=u, angular_momentum_nms=u, net_external_torque_nm=u)
        for s in ser.steps
    )
    p_ser = elc.EnergyLedgerSeries(ser.schema_version, ser.engine, av, st)
    part = replace(
        _entry("p"),
        ledger_series=p_ser,
        segment_records=_split(p_ser, (0.5, 0.5)),
        replay_status="allocation_only",
    )
    unav = replace(_entry("u", 4.0), replay_status="unavailable")
    pol = ele.tolerance_policy_preset("strict_analytic")
    r = elnc.compare_nullspace_strategy_ledgers(
        (b, tie, part, unav), baseline_strategy_id="b", policy=pol
    )
    by = {m.strategy_id: m for m in r.metrics}
    assert by["b"].work_rank == by["b_tie"].work_rank == 1
    assert by["b"].residual_rank == by["b_tie"].residual_rank == 1
    assert by["u"].work_rank is None and by["u"].residual_rank is None
    assert by["p"].total_actuator_work_j is u and by["p"].work_rank is None
    assert not by["p"].availability_complete and not by["u"].availability_complete
    assert set(r.pareto_front_ids) == {"b", "b_tie"}
    assert [m.strategy_id for m in r.metrics] == ["b", "b_tie", "p", "u"]
    assert r.metrics[0].availability_complete
    assert r.metrics[0].strategy_id in r.pareto_front_ids
    p_row = next(m for m in r.to_dict()["metrics"] if m["strategy_id"] == "p")
    assert p_row["total_actuator_work_j"] == "UNAVAILABLE"


@pytest.mark.unit
def test_incomplete_strategy_never_ranks_first() -> None:
    """An unavailable replay is excluded from ranking and sorts after complete rows."""
    b = _entry("b", 12.0)
    u2 = replace(_entry("u2", 6.0), replay_status="unavailable")
    r = elnc.compare_nullspace_strategy_ledgers((b, u2), baseline_strategy_id="b")
    by = {m.strategy_id: m for m in r.metrics}
    assert r.metrics[0].strategy_id == "b"
    assert (by["b"].work_rank, by["b"].residual_rank) == (1, 1)
    assert by["u2"].work_rank is None and by["u2"].residual_rank is None
    assert not by["u2"].availability_complete and by["b"].availability_complete
    assert tuple(r.pareto_front_ids) == ("b",)
    assert [m.strategy_id for m in r.metrics] == ["b", "u2"]


@pytest.mark.unit
def test_provenance_reaches_serialised_metrics() -> None:
    """Input provenance survives evaluation and appears in to_dict output."""
    b = replace(_entry("b"), provenance={"solver": "rk4", "capture": "anon-1"})
    u = replace(_entry("u", 6.0), provenance={"solver": "euler"})
    r = elnc.compare_nullspace_strategy_ledgers((b, u), baseline_strategy_id="b")
    rows = {m["strategy_id"]: m for m in r.to_dict()["metrics"]}
    assert rows["b"]["provenance"] == {"solver": "rk4", "capture": "anon-1"}
    assert rows["u"]["provenance"] == {"solver": "euler"}


@pytest.mark.unit
def test_max_res_unavailable_when_any_channel_missing() -> None:
    """_max_res fails closed if any single residual channel is UNAVAILABLE."""
    b = _entry("b", 12.0)
    pol = ele.tolerance_policy_preset("forward_replay")
    bal = ele.evaluate_segment_and_system_balance(
        b.ledger_series, b.segment_records, pol
    )
    wf = elch.build_cumulative_waterfall(b.ledger_series)
    assert isinstance(elnc._max_res(bal, wf), float)
    un = elc.UNAVAILABLE
    bad_sa = replace(
        bal, system_audit=replace(bal.system_audit, max_abs_energy_residual_j=un)
    )
    assert elnc._max_res(bad_sa, wf) is un
    assert elnc._max_res(bal, replace(wf, closure_residual_j=un)) is un
    bad_ss = replace(bal, segment_sum_residual_j=un)
    assert elnc._max_res(bad_ss, wf) is un
    head, *rest = bal.segment_evaluations
    bad_seg = replace(
        bal, segment_evaluations=(replace(head, max_abs_energy_residual_j=un), *rest)
    )
    assert elnc._max_res(bad_seg, wf) is un


@pytest.mark.unit
def test_ang_imp_single_step_is_unavailable() -> None:
    """A one-sample series has no interval to integrate: UNAVAILABLE, not 0.0."""
    ser = _entry("b", 12.0).ledger_series
    assert isinstance(elnc._ang_imp(ser), float)
    one = replace(ser, steps=(ser.steps[0],))
    assert elnc._ang_imp(one) is elc.UNAVAILABLE
