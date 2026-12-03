"""Null-space strategy ledger comparison across #15494 replay bundles (#15693)."""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field, fields, replace
from typing import Any

import numpy as np

from src.shared.python.physics.energy_ledger_charts import (
    CumulativeWaterfall,
    build_cumulative_waterfall,
)
from src.shared.python.physics.energy_ledger_contract import (
    UNAVAILABLE,
    EnergyLedgerSeries,
    LedgerScalar,
    UnavailableType,
)
from src.shared.python.physics.energy_ledger_evaluator import (
    VALID_STATUSES,
    SegmentEnergyRecord,
    SystemBalanceEvaluation,
    TolerancePolicy,
    evaluate_segment_and_system_balance,
    tolerance_policy_preset,
)

VALID_REPLAY_STATUSES = frozenset({"replayed", "allocation_only", "unavailable"})
_TIE_RTOL, _TIE_ATOL = 1e-9, 1e-12
_ID_FIELDS = ("strategy_id", "bundle_id", "kinematics_digest", "club_wrench_digest")


def _req_str(val: object, label: str) -> None:
    """Validate that val is a non-empty stripped string."""
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{label} must be a non-empty string")


def _dc_to_dict(obj: object) -> dict[str, Any]:
    """Serialize a dataclass instance to JSON, preserving UNAVAILABLE."""
    out: dict[str, Any] = {}
    for f in fields(obj):  # type: ignore[arg-type]
        v = getattr(obj, f.name)
        if isinstance(v, UnavailableType):
            out[f.name] = "UNAVAILABLE"
        elif isinstance(v, tuple):
            out[f.name] = [x.to_dict() if hasattr(x, "to_dict") else x for x in v]
        else:
            out[f.name] = dict(v) if isinstance(v, dict) else v
    return out


def _sub(a: LedgerScalar, b: LedgerScalar) -> LedgerScalar:
    """Return a - b when both are available, else UNAVAILABLE."""
    u = UnavailableType
    return UNAVAILABLE if isinstance(a, u) or isinstance(b, u) else float(a) - float(b)


def _ratio(a: LedgerScalar, b: LedgerScalar) -> LedgerScalar:
    """Return a / b when both are available and b != 0, else UNAVAILABLE."""
    u = UnavailableType
    return (
        UNAVAILABLE
        if isinstance(a, u) or isinstance(b, u) or b == 0.0
        else float(a) / float(b)
    )


@dataclass(frozen=True)
class NullSpaceBundleLedgerInput:
    """Strategy ledger & segment bundle aligned to #15494 kinematics/wrench digests."""

    strategy_id: str
    bundle_id: str
    kinematics_digest: str
    club_wrench_digest: str
    ledger_series: EnergyLedgerSeries
    segment_records: tuple[SegmentEnergyRecord, ...]
    replay_status: str = "replayed"
    provenance: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate identifiers, digest strings, segment records, and replay status."""
        for k in _ID_FIELDS:
            _req_str(getattr(self, k), k)
        if not isinstance(self.ledger_series, EnergyLedgerSeries):
            raise TypeError("ledger_series must be an EnergyLedgerSeries")
        recs = self.segment_records
        if not recs or not all(isinstance(r, SegmentEnergyRecord) for r in recs):
            raise ValueError("segment_records must be a non-empty tuple")
        if self.replay_status not in VALID_REPLAY_STATUSES:
            raise ValueError(f"invalid replay_status: {self.replay_status!r}")
        if not isinstance(self.provenance, dict):
            raise TypeError("provenance must be a dict[str, str]")


@dataclass(frozen=True)
class StrategyLedgerMetrics:
    """Evaluated conservation, work, impulse, and rank metrics for one strategy."""

    strategy_id: str
    bundle_id: str
    total_actuator_work_j: LedgerScalar
    total_dissipation_j: LedgerScalar
    net_kinetic_delta_j: LedgerScalar
    net_linear_impulse_ns: LedgerScalar
    net_angular_impulse_nms: LedgerScalar
    max_energy_residual_j: LedgerScalar
    balance_status: str
    availability_complete: bool
    work_rank: int | None
    residual_rank: int | None
    provenance: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate strategy identifiers, status, and completeness flag."""
        _req_str(self.strategy_id, "strategy_id")
        _req_str(self.bundle_id, "bundle_id")
        if self.balance_status not in VALID_STATUSES:
            raise ValueError(f"invalid balance_status: {self.balance_status!r}")
        if not isinstance(self.availability_complete, bool):
            raise TypeError("availability_complete must be a bool")
        if not isinstance(self.provenance, dict):
            raise TypeError("provenance must be a dict[str, str]")

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to a JSON-compatible dictionary."""
        return _dc_to_dict(self)


@dataclass(frozen=True)
class StrategyDelta:
    """Metric differences for an admitted strategy relative to the baseline."""

    strategy_id: str
    baseline_strategy_id: str
    delta_actuator_work_j: LedgerScalar
    delta_dissipation_j: LedgerScalar
    delta_net_kinetic_j: LedgerScalar
    delta_linear_impulse_ns: LedgerScalar
    delta_angular_impulse_nms: LedgerScalar
    delta_max_energy_residual_j: LedgerScalar
    work_ratio_vs_baseline: LedgerScalar

    def to_dict(self) -> dict[str, Any]:
        """Serialize strategy deltas to a JSON-compatible dictionary."""
        return _dc_to_dict(self)


@dataclass(frozen=True)
class StrategyComparisonReport:
    """Complete null-space strategy comparison report with Pareto front & deltas."""

    baseline_strategy_id: str
    kinematics_matched: bool
    club_wrench_matched: bool
    metrics: tuple[StrategyLedgerMetrics, ...]
    deltas_vs_baseline: tuple[StrategyDelta, ...]
    pareto_front_ids: tuple[str, ...] = ()
    excluded_reasons: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize comparison report to a JSON-compatible dictionary."""
        return _dc_to_dict(self)


def _ang_imp(series: EnergyLedgerSeries) -> LedgerScalar:
    """Norm of net external angular impulse; UNAVAILABLE without an interval."""
    steps = series.steps
    if not series.availability.angular_momentum:
        return UNAVAILABLE
    if len(steps) < 2:
        return UNAVAILABLE
    acc = [0.0, 0.0, 0.0]
    for i in range(1, len(steps)):
        sa, sb = steps[i - 1], steps[i]
        dt = sb.time_s - sa.time_s
        ta, tb = sa.net_external_torque_nm, sb.net_external_torque_nm
        if isinstance(ta, UnavailableType) or isinstance(tb, UnavailableType):
            return UNAVAILABLE
        acc = [acc[ax] + 0.5 * dt * (float(ta[ax]) + float(tb[ax])) for ax in range(3)]
    return math.sqrt(sum(c * c for c in acc))


def _max_res(bal: SystemBalanceEvaluation, wf: CumulativeWaterfall) -> LedgerScalar:
    """Return max energy residual across system, segments, and sum, or UNAVAILABLE."""
    sa, u = bal.system_audit, UnavailableType
    vals: list[LedgerScalar] = [
        sa.max_abs_energy_residual_j,
        wf.closure_residual_j,
        bal.segment_sum_residual_j,
        *(s.max_abs_energy_residual_j for s in bal.segment_evaluations),
    ]
    if any(isinstance(v, u) for v in vals):
        return UNAVAILABLE
    return max(float(v) for v in vals if not isinstance(v, u))


def _eval(
    entry: NullSpaceBundleLedgerInput, pol: TolerancePolicy
) -> StrategyLedgerMetrics:
    """Evaluate one admitted strategy entry via balance evaluator and waterfall."""
    s, u = entry.ledger_series, UnavailableType
    av, st = s.availability, s.steps
    bal = evaluate_segment_and_system_balance(s, entry.segment_records, pol)
    wf = build_cumulative_waterfall(s)
    wa, wd = wf.work_term("W_act").final_value, wf.work_term("W_diss").final_value
    a, b = st[0].kinetic_j, st[-1].kinetic_j
    k_ok = av.kinetic and not isinstance(a, u) and not isinstance(b, u)
    dk: LedgerScalar = float(b) - float(a) if k_ok else UNAVAILABLE  # type: ignore[arg-type]
    jv = wf.j_ext_ns[-1, :]
    jl: LedgerScalar = float(np.linalg.norm(jv)) if av.linear_momentum else UNAVAILABLE
    ch = (wa, wd, dk, jl, _ang_imp(s), _max_res(bal, wf))
    ok = entry.replay_status != "unavailable" and bal.status != "unavailable"
    ok = ok and not any(isinstance(c, u) for c in ch)
    cls = StrategyLedgerMetrics
    return cls(
        entry.strategy_id,
        entry.bundle_id,
        *ch,
        bal.status,
        ok,
        None,
        None,
        provenance=dict(entry.provenance),
    )


def _ranks(items: Sequence[tuple[str, LedgerScalar]]) -> dict[str, int | None]:
    """Compute deterministic competition ranks (1, 1, 3) for available scalar values."""
    u = UnavailableType
    av = sorted(
        ((k, float(v)) for k, v in items if not isinstance(v, u)),
        key=lambda x: (x[1], x[0]),
    )
    out: dict[str, int | None] = {k: None for k, _ in items}
    pv, pr = None, 1
    for pos, (sid, val) in enumerate(av, start=1):
        tied = pv is not None and math.isclose(
            val, pv, rel_tol=_TIE_RTOL, abs_tol=_TIE_ATOL
        )
        r = pr if tied else pos
        out[sid], pv, pr = r, val, r
    return out


def _pareto(metrics: Sequence[StrategyLedgerMetrics]) -> tuple[str, ...]:
    """Return IDs on the 2D Pareto frontier (min work vs max residual).

    Only ``availability_complete`` rows qualify, and frontier comparisons use
    exact float equality, unlike the tolerance-based ties in :func:`_ranks`.
    """
    pts: list[tuple[str, float, float]] = []
    u = UnavailableType
    for m in metrics:
        w, r = m.total_actuator_work_j, m.max_energy_residual_j
        if m.availability_complete and not isinstance(w, u) and not isinstance(r, u):
            pts.append((m.strategy_id, float(w), float(r)))
    pts.sort(key=lambda p: (p[1], p[2], p[0]))
    best_r, prev_w, front = math.inf, math.nan, []
    for s, w, r in pts:
        if r < best_r or (w == prev_w and r == best_r):
            front.append(s)
            best_r, prev_w = r, w
    return tuple(front)


def _partition(
    entries: Sequence[NullSpaceBundleLedgerInput], base_id: str, allow_mismatched: bool
) -> tuple[list[NullSpaceBundleLedgerInput], dict[str, str], bool, bool]:
    """Validate unique entries/baseline and enforce kinematics & club wrench match."""
    if not entries:
        raise ValueError("entries must be non-empty")
    _req_str(base_id, "baseline_strategy_id")
    by_id: dict[str, NullSpaceBundleLedgerInput] = {}
    for e in entries:
        if not isinstance(e, NullSpaceBundleLedgerInput):
            raise TypeError("every entry must be a NullSpaceBundleLedgerInput")
        if e.strategy_id in by_id:
            raise ValueError(f"duplicate strategy_id: {e.strategy_id!r}")
        by_id[e.strategy_id] = e
    if (base := by_id.get(base_id)) is None:
        raise ValueError(f"missing baseline_strategy_id: {base_id!r}")
    adm, exc, k_ok, w_ok = [], {}, True, True
    for e in entries:
        kd = e.kinematics_digest != base.kinematics_digest
        wd = e.club_wrench_digest != base.club_wrench_digest
        k_ok, w_ok = k_ok and not kd, w_ok and not wd
        bad = [
            t for c, t in ((kd, "kinematics_digest"), (wd, "club_wrench_digest")) if c
        ]
        if not bad:
            adm.append(e)
        elif not allow_mismatched:
            raise ValueError(f"strategy {e.strategy_id!r}: {', '.join(bad)} mismatch")
        else:
            exc[e.strategy_id] = f"{', '.join(bad)} mismatch"
    return adm, exc, k_ok, w_ok


def _delta(m: StrategyLedgerMetrics, b: StrategyLedgerMetrics) -> StrategyDelta:
    """Compute metric deltas and work ratio for one strategy relative to baseline."""
    dw = _sub(m.total_actuator_work_j, b.total_actuator_work_j)
    dd = _sub(m.total_dissipation_j, b.total_dissipation_j)
    dk = _sub(m.net_kinetic_delta_j, b.net_kinetic_delta_j)
    dl = _sub(m.net_linear_impulse_ns, b.net_linear_impulse_ns)
    da = _sub(m.net_angular_impulse_nms, b.net_angular_impulse_nms)
    dr = _sub(m.max_energy_residual_j, b.max_energy_residual_j)
    rt = _ratio(m.total_actuator_work_j, b.total_actuator_work_j)
    return StrategyDelta(m.strategy_id, b.strategy_id, dw, dd, dk, dl, da, dr, rt)


def compare_nullspace_strategy_ledgers(
    entries: Sequence[NullSpaceBundleLedgerInput],
    *,
    baseline_strategy_id: str,
    policy: TolerancePolicy | str | None = None,
    allow_mismatched: bool = False,
) -> StrategyComparisonReport:
    """Compare null-space strategy energy/momentum ledgers on matched #15494 bundles."""
    b_id = baseline_strategy_id
    adm, exc, k_ok, w_ok = _partition(entries, b_id, allow_mismatched)
    if isinstance(policy, str) or policy is None:
        pol = tolerance_policy_preset(policy or "forward_replay")
    elif isinstance(policy, TolerancePolicy):
        pol = policy
    else:
        raise TypeError("policy must be a TolerancePolicy, preset name, or None")
    raw = [_eval(e, pol) for e in adm]
    pool = [m for m in raw if m.availability_complete]
    wr = _ranks([(m.strategy_id, m.total_actuator_work_j) for m in pool])
    rr = _ranks([(m.strategy_id, m.max_energy_residual_j) for m in pool])
    inf = sys.maxsize
    rows = [
        replace(m, work_rank=wr.get(k), residual_rank=rr.get(k))
        for m in raw
        for k in (m.strategy_id,)
    ]
    rows.sort(key=lambda m: (m.work_rank or inf, m.residual_rank or inf, m.strategy_id))
    ranked = tuple(rows)
    bm = next(m for m in ranked if m.strategy_id == b_id)
    cls = StrategyComparisonReport
    return cls(
        b_id,
        k_ok,
        w_ok,
        ranked,
        tuple(_delta(m, bm) for m in ranked),
        _pareto(ranked),
        exc,
    )
