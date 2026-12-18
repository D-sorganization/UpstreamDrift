"""E7 CPU-heavy load admission, cancel/restart epoch isolation, and latency gate."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from typing import cast

import numpy as np
from numpy.typing import NDArray

EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_MAX_EPOCH = 10**9
SCHEMA_VERSION = "load-latency-receipt/1"
_TERM = frozenset({"completed", "cancelled", "aborted_on_restart"})


class LoadBudgetContractError(ValueError):
    """Raised on load-budget precondition, postcondition, or invariant failure."""


class QueueCapacityExceededError(LoadBudgetContractError):
    """Raised when inflight + queued capacity is exhausted (HTTP 429)."""

    def __init__(
        self, msg: str, *, retry_after_s: float, http_status: int = 429
    ) -> None:
        super().__init__(msg)
        self.http_status, self.retry_after_s = http_status, retry_after_s


class JobLifecycleStateError(LoadBudgetContractError):
    """Raised on invalid job state transitions or unknown/duplicate job IDs."""


class StaleWorkerEpochError(LoadBudgetContractError):
    """Raised when a completion arrives for a superseded worker epoch."""


class LoadReceiptTamperError(LoadBudgetContractError):
    """Raised when receipt SHA-256 or invariant verification fails."""


def _nz(v: float) -> float:
    return 0.0 if v == 0.0 else v


def _rn(v: object, nm: str, lo: float, hi: float, ii: bool, ic: bool) -> float:
    t = (int, np.integer) if ii else (int, float, np.integer, np.floating)
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, t):
        raise LoadBudgetContractError(f"{nm} invalid type")
    # isinstance against the runtime tuple ``t`` above does not narrow ``v`` for mypy.
    try:
        out = (
            float(int(cast("int", v)))
            if ii
            else _nz(float(np.float64(cast("float", v))))
        )
    except OverflowError as exc:
        raise LoadBudgetContractError(f"{nm} outside float64 range") from exc
    if not math.isfinite(out) or not ((out >= lo if ic else out > lo) and out <= hi):
        raise LoadBudgetContractError(f"{nm} out of bounds: {out}")
    return out


def _rf64(vals: object, nm: str, min_len: int = 0) -> NDArray[np.float64]:
    if vals is None or isinstance(vals, (str, bytes)):
        raise LoadBudgetContractError(f"{nm} must be 1-D numeric")
    if not isinstance(vals, np.ndarray):
        if not isinstance(vals, Iterable):
            raise LoadBudgetContractError(f"{nm} must be 1-D numeric, not a scalar")
        seq = list(vals)
        if any(isinstance(x, (bool, np.bool_)) for x in seq):
            raise LoadBudgetContractError(f"{nm} must not contain booleans")
        vals = np.asarray(seq)
    bad = vals.dtype.kind == "b" or vals.ndim != 1
    if bad or (vals.size and vals.dtype.kind not in "iuf"):
        raise LoadBudgetContractError(f"{nm} must be non-bool 1-D numeric")
    arr = np.array(vals, dtype=np.float64, copy=True)
    if arr.size < min_len or not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise LoadBudgetContractError(f"{nm} violates length/finite/non-neg")
    arr[arr == 0.0] = 0.0
    arr.setflags(write=False)
    return arr


def _ro(vals: list[float]) -> NDArray[np.float64]:
    arr = np.array(vals, dtype=np.float64)
    arr.setflags(write=False)
    return arr


def _rjid(jid: object) -> str:
    if not isinstance(jid, str) or not jid or jid != jid.strip():
        raise LoadBudgetContractError("job_id must be non-empty stripped str")
    if len(jid) > 128 or not jid.isascii():
        raise LoadBudgetContractError("job_id must be ASCII <= 128")
    return jid


@dataclass(frozen=True, slots=True)
class LoadBudgetConfigV1:
    """Validated bounded queue and latency budget configuration."""

    max_inflight: int = 4
    max_queued: int = 16
    min_samples: int = 10
    p95_budget_s: float = 0.100
    p99_budget_s: float = 0.150
    cancel_budget_s: float = 0.025
    retry_after_s: float = 1.0

    def __post_init__(self) -> None:
        s, p = self, object.__setattr__
        for k, lo, hi in (
            ("max_inflight", 1, 32),
            ("max_queued", 0, 128),
            ("min_samples", 1, 10_000),
        ):
            p(s, k, int(_rn(getattr(s, k), k, lo, hi, True, True)))
        for kf in ("p95_budget_s", "p99_budget_s", "retry_after_s"):
            p(s, kf, _rn(getattr(s, kf), kf, 0.0, 60.0, False, False))
        p(
            s,
            "cancel_budget_s",
            _rn(s.cancel_budget_s, "cancel_budget_s", 0.0, 10.0, False, False),
        )
        if s.p95_budget_s > s.p99_budget_s:
            raise LoadBudgetContractError("p95_budget_s > p99_budget_s")


@dataclass(frozen=True, slots=True)
class JobTicketV1:
    """Immutable snapshot of a queued, running, or terminal job."""

    job_id: str
    epoch: int
    state: str


@dataclass(frozen=True, slots=True)
class LoadLatencyReceiptV1:
    """Canonical RFC-8259 JSON + SHA-256 sealed latency budget verdict."""

    schema_version: str
    admitted: bool
    worker_epoch: int
    sample_count: int
    p50_s: float
    p95_s: float
    p99_s: float
    max_cancel_latency_s: float
    orphaned_jobs: int
    breach_codes: tuple[str, ...]
    receipt_sha256: str

    def to_canonical_json(self) -> str:
        """Return sorted-key RFC-8259 JSON for the receipt payload."""
        d = asdict(self)
        d.pop("receipt_sha256")
        d["breach_codes"] = list(self.breach_codes)
        for k in ("max_cancel_latency_s", "p50_s", "p95_s", "p99_s"):
            d[k] = _nz(float(d[k]))
        return json.dumps(d, sort_keys=True, separators=(",", ":"), allow_nan=False)


class CpuLoadAdmissionQueue:
    """Bounded FIFO admission queue with cancellation and epoch isolation."""

    def __init__(self, config: LoadBudgetConfigV1) -> None:
        if not isinstance(config, LoadBudgetConfigV1):
            raise LoadBudgetContractError("config must be LoadBudgetConfigV1")
        self._cfg, self._ep, self._orph = config, 1, 0
        self._run: set[str] = set()
        self._q: deque[str] = deque()
        self._tk: dict[str, JobTicketV1] = {}
        self._dur: list[float] = []
        self._can: list[float] = []

    @property
    def epoch(self) -> int:
        """Current worker epoch; completions from an older epoch are refused."""
        return self._ep

    @property
    def inflight_count(self) -> int:
        """Number of jobs currently running."""
        return len(self._run)

    @property
    def queued_count(self) -> int:
        """Number of jobs waiting for a running slot."""
        return len(self._q)

    @property
    def orphaned_count(self) -> int:
        """Total jobs drained by ``restart_epoch`` without completing, across all epochs."""
        return self._orph

    @property
    def completion_latencies_s(self) -> NDArray[np.float64]:
        """Read-only copy of every validated ``complete`` duration, in completion order."""
        return _ro(self._dur)

    @property
    def cancel_latencies_s(self) -> NDArray[np.float64]:
        """Read-only copy of every validated ``cancel`` latency, in cancellation order."""
        return _ro(self._can)

    def _get(self, jid_obj: object) -> JobTicketV1:
        jid = _rjid(jid_obj)
        if jid not in self._tk:
            raise JobLifecycleStateError(f"Unknown job_id: {jid}")
        return self._tk[jid]

    def _set(self, jid: str, ep: int, st: str) -> JobTicketV1:
        t = JobTicketV1(jid, ep, st)
        self._tk[jid] = t
        return t

    def job_state(self, job_id: str) -> str:
        """Return the lifecycle state of ``job_id``."""
        return self._get(job_id).state

    def _promote(self) -> None:
        if self._q and len(self._run) < self._cfg.max_inflight:
            nxt = self._q.popleft()
            self._run.add(nxt)
            self._set(nxt, self._ep, "running")

    def submit(self, job_id: str) -> JobTicketV1:
        """Admit ``job_id`` to run now or queue it, or raise when the queue is full."""
        jid = _rjid(job_id)
        if jid in self._tk:
            raise JobLifecycleStateError(f"Duplicate job_id: {jid}")
        if len(self._run) < self._cfg.max_inflight:
            self._run.add(jid)
            return self._set(jid, self._ep, "running")
        if len(self._q) < self._cfg.max_queued:
            self._q.append(jid)
            return self._set(jid, self._ep, "queued")
        raise QueueCapacityExceededError("Full", retry_after_s=self._cfg.retry_after_s)

    def complete(self, job_id: str, *, epoch: int, duration_s: float) -> JobTicketV1:
        """Complete a running job from the current epoch and promote the next queued job."""
        t = self._get(job_id)
        ep = int(_rn(epoch, "epoch", 1, _MAX_EPOCH, True, True))
        dur = _rn(duration_s, "duration_s", 0.0, 86_400.0, False, True)
        if ep != self._ep or t.epoch != self._ep:
            raise StaleWorkerEpochError(f"Stale epoch {ep}; current is {self._ep}")
        if t.state != "running":
            raise JobLifecycleStateError(f"Cannot complete job in {t.state!r}")
        self._run.remove(t.job_id)
        self._dur.append(dur)
        out = self._set(t.job_id, self._ep, "completed")
        self._promote()
        return out

    def cancel(self, job_id: str, *, cancel_latency_s: float) -> JobTicketV1:
        """Cancel a running or queued job; a terminal job cannot be cancelled."""
        t = self._get(job_id)
        lat = _rn(cancel_latency_s, "cancel_latency_s", 0.0, 86_400.0, False, True)
        if t.state in _TERM:
            raise JobLifecycleStateError(f"Cannot cancel job in {t.state!r}")
        self._can.append(lat)
        if t.state == "running":
            self._run.remove(t.job_id)
            self._promote()
        else:
            self._q.remove(t.job_id)
        return self._set(t.job_id, t.epoch, "cancelled")

    def restart_epoch(self) -> int:
        """Abort every running and queued job and start a new worker epoch."""
        prev = self._ep
        if prev >= _MAX_EPOCH:
            raise LoadBudgetContractError(f"epoch ceiling {_MAX_EPOCH} reached")
        drained = (*self._run, *self._q)
        for jid in drained:
            self._set(jid, prev, "aborted_on_restart")
        self._run.clear()
        self._q.clear()
        self._ep, self._orph = prev + 1, self._orph + len(drained)
        return self._ep


def evaluate_latency_budget(
    *,
    samples_s: object,
    cancel_latencies_s: object,
    config: LoadBudgetConfigV1,
    worker_epoch: int = 1,
    orphaned_jobs: int = 0,
) -> LoadLatencyReceiptV1:
    """Compute exact np.float64 quantiles, classify breaches, and seal receipt."""
    if not isinstance(config, LoadBudgetConfigV1):
        raise LoadBudgetContractError("config must be LoadBudgetConfigV1")
    ep = int(_rn(worker_epoch, "worker_epoch", 1, _MAX_EPOCH, True, True))
    o = int(_rn(orphaned_jobs, "orphaned_jobs", 0, 10**9, True, True))
    samples = _rf64(samples_s, "samples_s", config.min_samples)
    cancels = _rf64(cancel_latencies_s, "cancel_latencies_s", 0)
    qs = np.percentile(samples, [50.0, 95.0, 99.0], method="linear")
    p50, p95, p99 = (_nz(float(np.float64(x))) for x in qs)
    mc = _nz(float(np.max(cancels))) if cancels.size > 0 else 0.0
    if not (0.0 <= p50 <= p95 <= p99):
        raise LoadBudgetContractError("Quantile ordering invariant violated")
    rules = (
        (p95 > config.p95_budget_s, "P95_BUDGET_EXCEEDED"),
        (p99 > config.p99_budget_s, "P99_BUDGET_EXCEEDED"),
        (mc > config.cancel_budget_s, "CANCEL_LATENCY_EXCEEDED"),
        (o != 0, "ORPHANED_JOBS_DETECTED"),
    )
    sv, bc, n = SCHEMA_VERSION, tuple(c for cond, c in rules if cond), int(samples.size)
    draft = LoadLatencyReceiptV1(sv, not bc, ep, n, p50, p95, p99, mc, o, bc, "")
    sha = hashlib.sha256(draft.to_canonical_json().encode("utf-8")).hexdigest()
    return replace(draft, receipt_sha256=sha)


def verify_load_latency_receipt(receipt: LoadLatencyReceiptV1) -> bool:
    """Verify receipt invariants and canonical SHA-256 digest, raising on tamper."""
    if not isinstance(receipt, LoadLatencyReceiptV1):
        raise LoadReceiptTamperError("Invalid receipt type")
    r = receipt
    bad = r.schema_version != SCHEMA_VERSION or r.admitted != (not r.breach_codes)
    if bad or not (0.0 <= r.p50_s <= r.p95_s <= r.p99_s):
        raise LoadReceiptTamperError("Receipt invariant violated")
    try:
        expected = hashlib.sha256(r.to_canonical_json().encode("utf-8")).hexdigest()
    except (TypeError, ValueError) as exc:
        raise LoadReceiptTamperError(f"Non-canonical receipt: {exc}") from exc
    if expected != r.receipt_sha256 or r.receipt_sha256 == EMPTY_SHA256:
        raise LoadReceiptTamperError("Receipt SHA-256 verification failed")
    return True
