"""Failing-first offline TDD suite for UpstreamDrift#14893 Slice C (E7 load/latency gate)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import src.api.load_latency_budget_gate as g

pytestmark = pytest.mark.unit

_C, _Q, _EB = g.LoadBudgetConfigV1, g.CpuLoadAdmissionQueue, g.evaluate_latency_budget
_CFG = _C()


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _s(tail: float = 0.130) -> np.ndarray:
    return np.asarray(
        [0.01 + 0.002 * k for k in range(19)] + [0.08, tail], dtype=np.float64
    )


def test_tv01_pre_coercion_bool_nan_inf_and_inverted_budget_rejected() -> None:
    """AC-01: Rejects bool/np.bool_, NaN/Inf, and p95 > p99 under python and python -O."""
    for kw in (
        {"max_inflight": True},
        {"max_queued": np.bool_(False)},
        {"p95_budget_s": np.nan},
        {"p99_budget_s": np.inf},
        {"p95_budget_s": 0.200, "p99_budget_s": 0.150},
        {"cancel_budget_s": -0.001},
    ):
        with pytest.raises(g.LoadBudgetContractError):
            _C(**kw)  # type: ignore[arg-type]
    for bad in (
        np.asarray([True] * 10, dtype=np.bool_),
        *(np.asarray([0.02] * 9 + [v], dtype=np.float64) for v in (np.nan, np.inf)),
    ):
        with pytest.raises(g.LoadBudgetContractError):
            _EB(samples_s=bad, cancel_latencies_s=(), config=_CFG)


def test_tv02_queue_capacity_admission_and_fail_closed_429_backpressure() -> None:
    """AC-02: Enforces max_inflight + max_queued ceiling and emits 429 retry_after_s."""
    q = _Q(_C(max_inflight=2, max_queued=2, retry_after_s=1.25))
    states = tuple(q.submit(f"job-{i}").state for i in range(1, 5))
    _check(states == ("running", "running", "queued", "queued"), "State mismatch")
    _check(q.inflight_count == 2 and q.queued_count == 2, "Ceiling mismatch")
    with pytest.raises(g.QueueCapacityExceededError) as exc:
        q.submit("job-5")
    _check(exc.value.http_status == 429, "Expected HTTP 429")
    _check(abs(exc.value.retry_after_s - 1.25) <= 1e-12, "Unexpected retry_after_s")
    _check(q.inflight_count == 2 and q.queued_count == 2, "Queue mutated on 429")


def test_tv03_cancel_cleanup_fifo_promotion_and_terminal_guard() -> None:
    """AC-03: Cancelling a running job promotes the oldest queued job in FIFO order."""
    q = _Q(_C(max_inflight=1, max_queued=2))
    list(map(q.submit, ("job-a", "job-b", "job-c")))
    _check(q.cancel("job-a", cancel_latency_s=0.008).state == "cancelled", "Cancel")
    st = (q.job_state("job-b"), q.job_state("job-c"))
    _check(st == ("running", "queued"), "FIFO")
    q.complete("job-b", epoch=q.epoch, duration_s=0.042)
    with pytest.raises(g.JobLifecycleStateError):
        q.cancel("job-b", cancel_latency_s=0.004)


def test_tv04_worker_restart_epoch_isolation_rejects_stale_commit() -> None:
    """AC-04: Restart bumps epoch, drains active tickets, and blocks stale epoch commits."""
    q = _Q(_C(max_inflight=2, max_queued=2))
    old_ep = q.epoch
    list(map(q.submit, ("job-old-1", "job-old-2")))
    _check(q.restart_epoch() == old_ep + 1, "Epoch did not increment by 1")
    cnts = (q.inflight_count, q.queued_count, q.orphaned_count)
    _check(cnts == (0, 0, 0), "Leak")
    _check(q.job_state("job-old-1") == "aborted_on_restart", "Expected aborted")
    with pytest.raises(g.StaleWorkerEpochError):
        q.complete("job-old-1", epoch=old_ep, duration_s=0.030)


def test_tv05_float64_p95_p99_quantiles_and_tail_breach_classification() -> None:
    """AC-05: Verifies exact float64 linear percentiles (p50=0.030, p95=0.080, p99=0.120)."""
    f64 = np.float64
    c1, c2 = np.asarray([0.005, 0.012], dtype=f64), np.asarray([0.040], dtype=f64)
    ok = _EB(samples_s=_s(0.130), cancel_latencies_s=c1, config=_CFG)
    _check(ok.admitted is True and ok.breach_codes == (), "Valid run should pass")
    for got, want in ((ok.p50_s, 0.030), (ok.p95_s, 0.080), (ok.p99_s, 0.120)):
        _check(abs(got - want) <= 1e-12, f"Quantile mismatch: {got} vs {want}")
    bad = _EB(samples_s=_s(0.230), cancel_latencies_s=c2, config=_CFG, orphaned_jobs=1)
    _check(bad.admitted is False and abs(bad.p99_s - 0.200) <= 1e-12, "Breach failed")
    exp = ("P99_BUDGET_EXCEEDED", "CANCEL_LATENCY_EXCEEDED", "ORPHANED_JOBS_DETECTED")
    _check(bad.breach_codes == exp, f"Unexpected breach codes: {bad.breach_codes}")


def test_tv06_canonical_receipt_neg_zero_normalization_and_tamper_guard() -> None:
    """AC-06: -0.0 normalizes identically to +0.0; mutated receipt fails digest verification."""
    s = _s(0.130)
    r_neg = _EB(samples_s=s, cancel_latencies_s=[-0.0], config=_CFG)
    r_pos = _EB(samples_s=s, cancel_latencies_s=[+0.0], config=_CFG)
    s1, s2 = r_neg.receipt_sha256, r_pos.receipt_sha256
    _check(s1 == s2 and len(s1) == 64 and s1 != g.EMPTY_SHA256, "Sha invariant failed")
    _check(g.verify_load_latency_receipt(r_neg) is True, "Valid receipt rejected")
    with pytest.raises(g.LoadReceiptTamperError):
        g.verify_load_latency_receipt(dataclasses.replace(r_neg, p99_s=0.050))
