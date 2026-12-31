"""Cross-engine 6-simulator drift ledger for UpstreamDrift#14756."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import hashlib
import hmac
import json
import math
from typing import Any, Final, Literal

import numpy as np

from src.shared.python.contracts import ContractViolationError, ensure, require

SCHEMA_ID: Final[str] = "cross-engine-drift-ledger/v1"
EMPTY_SHA256: Final[str] = (
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
)
CANONICAL_ENGINES: Final[tuple[str, ...]] = (
    "mujoco",
    "os9",
    "msk",
    "pinocchio",
    "myosuite",
    "drake",
)
_ENGINE_INDEX: Final[dict[str, int]] = {n: i for i, n in enumerate(CANONICAL_ENGINES)}
_GATE_CEILINGS: Final[dict[str, float]] = {
    "max_q_rms_rad": 5.0e-3,
    "max_q_peak_rad": 1.5e-2,
    "max_grf_rms_n": 15.0,
    "max_grf_peak_n": 40.0,
    "max_clubhead_vel_rms_mps": 0.25,
    "max_clubhead_vel_peak_mps": 0.75,
}
_TIME_ALIGN_REL_TOL: Final[float] = 1.0e-12  # scaled by max|timestamps_s|, min 1 s
_CHANNEL_SPECS: Final[tuple[tuple[str, str, str, str], ...]] = (
    ("joint_kinematics", "rad", "max_q_rms_rad", "max_q_peak_rad"),
    ("grf", "N", "max_grf_rms_n", "max_grf_peak_n"),
    (
        "clubhead_velocity",
        "m/s",
        "max_clubhead_vel_rms_mps",
        "max_clubhead_vel_peak_mps",
    ),
)

ChannelStatus = Literal["PASS", "FAIL", "UNAVAILABLE"]
LedgerStatus = Literal["PASS", "INCOMPLETE", "FAIL"]


class DriftLedgerContractError(ContractViolationError, ValueError):
    """Raised when a drift-ledger precondition or postcondition is violated."""

    def __init__(self, message: str, value: Any = None) -> None:
        super().__init__("PRE", message, value)


class DriftLedgerContextError(DriftLedgerContractError):
    """Raised when snapshots disagree on run_id, frame, units, or time grid."""


class DriftToleranceWideningError(DriftLedgerContractError):
    """Raised when a tolerance gate exceeds its canonical upper ceiling."""


def _guard(
    cond: bool,
    msg: str,
    exc: type[DriftLedgerContractError] = DriftLedgerContractError,
    val: Any = None,
) -> None:
    if not cond:
        raise exc(msg, val)
    require(cond, msg, val)


def _require_f64_scalar(value: object, name: str) -> float:
    _guard(not isinstance(value, (bool, np.bool_)), f"{name}: bool", val=value)
    _guard(isinstance(value, (int, float, np.integer, np.floating)), f"{name}: type")
    try:
        out = float(np.float64(value))  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError) as exc:
        raise DriftLedgerContractError(f"{name}: not float64", value) from exc
    _guard(math.isfinite(out), f"{name}: non-finite", val=out)
    return 0.0 if out == 0.0 else out


def _require_f64_array(
    arr: object, name: str, *, ndim: int, cols: int | None = None
) -> np.ndarray:
    _guard(isinstance(arr, np.ndarray), f"{name}: not ndarray", val=type(arr))
    raw = arr if isinstance(arr, np.ndarray) else np.empty(0)
    _guard(not np.issubdtype(raw.dtype, np.bool_), f"{name}: bool dtype")
    _guard(
        raw.dtype != object and np.issubdtype(raw.dtype, np.number), f"{name}: dtype"
    )
    _guard(not np.issubdtype(raw.dtype, np.complexfloating), f"{name}: complex")
    _guard(raw.ndim == ndim, f"{name}: ndim != {ndim}", val=raw.ndim)
    if cols is not None:
        _guard(raw.shape[1:] == (cols,), f"{name}: cols != {cols}", val=raw.shape)
    else:
        _guard(all(d >= 1 for d in raw.shape), f"{name}: empty", val=raw.shape)
    out = np.array(raw, dtype=np.float64, copy=True)
    _guard(bool(np.all(np.isfinite(out))), f"{name}: non-finite")
    out.flags.writeable = False
    return out


def _norm_json(obj: Any) -> Any:
    if isinstance(obj, float):
        _guard(math.isfinite(obj), "Non-finite float in JSON", val=obj)
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, dict):
        return {str(k): _norm_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_norm_json(v) for v in obj]
    return obj


def _canonical_sha256(payload: dict[str, Any]) -> str:
    raw = json.dumps(
        _norm_json(payload), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True, slots=True)
class DriftToleranceGatesV1:
    """Non-widening tolerance ceilings for cross-engine drift channels."""

    max_q_rms_rad: float = 5.0e-3
    max_q_peak_rad: float = 1.5e-2
    max_grf_rms_n: float = 15.0
    max_grf_peak_n: float = 40.0
    max_clubhead_vel_rms_mps: float = 0.25
    max_clubhead_vel_peak_mps: float = 0.75

    def __post_init__(self) -> None:
        for fname, ceil in _GATE_CEILINGS.items():
            val = _require_f64_scalar(getattr(self, fname), fname)
            _guard(val > 0.0, f"{fname} <= 0", val=val)
            _guard(val <= ceil, f"{fname} > {ceil}", DriftToleranceWideningError, val)
            object.__setattr__(self, fname, val)
        for r_f, p_f in (
            ("max_q_rms_rad", "max_q_peak_rad"),
            ("max_grf_rms_n", "max_grf_peak_n"),
            ("max_clubhead_vel_rms_mps", "max_clubhead_vel_peak_mps"),
        ):
            _guard(getattr(self, p_f) >= getattr(self, r_f), f"{p_f} < {r_f}")


@dataclass(frozen=True, slots=True)
class EngineMetricSnapshotV1:
    """Immutable SI z_up_rh trajectory snapshot for one canonical engine."""

    engine_id: str
    run_id: str
    frame_id: str
    units: str
    timestamps_s: np.ndarray
    q_rad: np.ndarray | None = None
    grf_n: np.ndarray | None = None
    clubhead_vel_mps: np.ndarray | None = None

    def __post_init__(self) -> None:
        _guard(self.engine_id in _ENGINE_INDEX, "Unknown engine_id", val=self.engine_id)
        ok_run = isinstance(self.run_id, str) and bool(self.run_id.strip())
        _guard(ok_run and self.run_id.isascii(), "Invalid run_id", val=self.run_id)
        _guard(self.frame_id == "z_up_rh", "Bad frame_id", DriftLedgerContextError)
        _guard(self.units == "SI", "Bad units", DriftLedgerContextError)
        t = _require_f64_array(self.timestamps_s, "timestamps_s", ndim=1)
        _guard(t.shape[0] >= 2 and bool(np.all(np.diff(t) > 0.0)), "Bad timestamps_s")
        object.__setattr__(self, "timestamps_s", t)
        for attr, cols in (("q_rad", None), ("grf_n", 3), ("clubhead_vel_mps", 3)):
            val = getattr(self, attr)
            if val is not None:
                arr = _require_f64_array(val, attr, ndim=2, cols=cols)
                _guard(arr.shape[0] == t.shape[0], f"{attr} length mismatch")
                object.__setattr__(self, attr, arr)


@dataclass(frozen=True, slots=True)
class ChannelDriftResultV1:
    """Pairwise drift summary for a single physical channel."""

    channel: str
    unit: str
    status: ChannelStatus
    rms: float | None
    peak: float | None
    max_rms_gate: float
    max_peak_gate: float


@dataclass(frozen=True, slots=True)
class EnginePairDriftV1:
    """Pairwise drift results across all three channels for (engine_a, engine_b)."""

    engine_a: str
    engine_b: str
    joint_kinematics: ChannelDriftResultV1
    grf: ChannelDriftResultV1
    clubhead_velocity: ChannelDriftResultV1


@dataclass(frozen=True, slots=True)
class CrossEngineDriftLedgerV1:
    """Deterministic SHA-256-sealed cross-engine drift ledger."""

    schema_id: str
    run_id: str
    engines: tuple[str, ...]
    overall_status: LedgerStatus
    available_channel_count: int
    unavailable_channel_count: int
    failed_channel_count: int
    pairs: tuple[EnginePairDriftV1, ...]
    ledger_sha256: str


def _ch_drift(
    ch: str,
    unit: str,
    a: np.ndarray | None,
    b: np.ndarray | None,
    max_rms: float,
    max_peak: float,
    *,
    vec: bool,
) -> ChannelDriftResultV1:
    if a is None or b is None:
        return ChannelDriftResultV1(
            ch, unit, "UNAVAILABLE", None, None, max_rms, max_peak
        )
    diff = b - a
    mag = np.linalg.norm(diff, axis=1) if vec else np.abs(diff)
    rms = float(np.sqrt(np.mean(mag * mag)))
    peak = float(np.max(mag))
    rms, peak = (0.0 if rms == 0.0 else rms), (0.0 if peak == 0.0 else peak)
    st: ChannelStatus = "PASS" if (rms <= max_rms and peak <= max_peak) else "FAIL"
    return ChannelDriftResultV1(ch, unit, st, rms, peak, max_rms, max_peak)


def _ledger_payload(ledger: CrossEngineDriftLedgerV1) -> dict[str, Any]:
    data = asdict(ledger)
    data.pop("ledger_sha256", None)
    return data


def _validate_snapshot_context(
    ordered: Sequence[EngineMetricSnapshotV1],
) -> EngineMetricSnapshotV1:
    ref = ordered[0]
    q_dims = {s.q_rad.shape[1] for s in ordered if s.q_rad is not None}
    _guard(len(q_dims) <= 1, "q_rad column mismatch", DriftLedgerContextError)
    for snap in ordered[1:]:
        _guard(snap.run_id == ref.run_id, "run_id mismatch", DriftLedgerContextError)
        _guard(
            snap.timestamps_s.shape == ref.timestamps_s.shape,
            "T mismatch",
            DriftLedgerContextError,
        )
        max_dt = float(np.max(np.abs(snap.timestamps_s - ref.timestamps_s)))
        scale = max(
            1.0,
            float(np.max(np.abs(ref.timestamps_s))),
            float(np.max(np.abs(snap.timestamps_s))),
        )
        _guard(
            max_dt <= _TIME_ALIGN_REL_TOL * scale,
            "timestamps_s misaligned",
            DriftLedgerContextError,
            max_dt,
        )
    return ref


def _build_pairs(
    ordered: Sequence[EngineMetricSnapshotV1], gates: DriftToleranceGatesV1
) -> tuple[tuple[EnginePairDriftV1, ...], int, int, int]:
    pairs: list[EnginePairDriftV1] = []
    avail = unavail = failed = 0
    for i in range(len(ordered)):
        for j in range(i + 1, len(ordered)):
            a, b = ordered[i], ordered[j]
            cq = _ch_drift(
                "joint_kinematics",
                "rad",
                a.q_rad,
                b.q_rad,
                gates.max_q_rms_rad,
                gates.max_q_peak_rad,
                vec=False,
            )
            cg = _ch_drift(
                "grf",
                "N",
                a.grf_n,
                b.grf_n,
                gates.max_grf_rms_n,
                gates.max_grf_peak_n,
                vec=True,
            )
            cv = _ch_drift(
                "clubhead_velocity",
                "m/s",
                a.clubhead_vel_mps,
                b.clubhead_vel_mps,
                gates.max_clubhead_vel_rms_mps,
                gates.max_clubhead_vel_peak_mps,
                vec=True,
            )
            for ch in (cq, cg, cv):
                if ch.status == "UNAVAILABLE":
                    unavail += 1
                else:
                    avail += 1
                    failed += int(ch.status == "FAIL")
            pairs.append(EnginePairDriftV1(a.engine_id, b.engine_id, cq, cg, cv))
    return tuple(pairs), avail, unavail, failed


def aggregate_cross_engine_drift_ledger(
    snapshots: Sequence[EngineMetricSnapshotV1],
    gates: DriftToleranceGatesV1 = DriftToleranceGatesV1(),
) -> CrossEngineDriftLedgerV1:
    """Aggregate pairwise drift across 2..6 canonical engine snapshots."""
    _guard(2 <= len(snapshots) <= 6, "Expected 2..6 snapshots", val=len(snapshots))
    _guard(isinstance(gates, DriftToleranceGatesV1), "Invalid gates")
    ordered = sorted(snapshots, key=lambda s: _ENGINE_INDEX[s.engine_id])
    engines = tuple(s.engine_id for s in ordered)
    _guard(len(set(engines)) == len(engines), "Duplicate engine_id")
    ref = _validate_snapshot_context(ordered)
    pairs, avail, unavail, failed = _build_pairs(ordered, gates)
    overall: LedgerStatus = (
        "FAIL" if failed > 0 else ("INCOMPLETE" if unavail > 0 else "PASS")
    )
    prelim = CrossEngineDriftLedgerV1(
        SCHEMA_ID,
        ref.run_id,
        engines,
        overall,
        avail,
        unavail,
        failed,
        tuple(pairs),
        "",
    )
    digest = _canonical_sha256(_ledger_payload(prelim))
    ledger = CrossEngineDriftLedgerV1(
        SCHEMA_ID,
        ref.run_id,
        engines,
        overall,
        avail,
        unavail,
        failed,
        tuple(pairs),
        digest,
    )
    _guard(len(ledger.pairs) == len(ordered) * (len(ordered) - 1) // 2, "Pair count")
    _guard(avail + unavail == 3 * len(ledger.pairs), "Channel count")
    _guard(digest != EMPTY_SHA256 and len(digest) == 64, "Invalid digest")
    ensure(len(ledger.ledger_sha256) == 64, "Invalid ledger_sha256")
    _guard(verify_drift_ledger_sha256(ledger), "Ledger failed self-verification")
    return ledger


def _channel_consistent(ch: object, spec: tuple[str, str, str, str]) -> bool:
    """Recompute one channel verdict from its stored rms/peak and gates."""
    if not isinstance(ch, ChannelDriftResultV1):
        return False
    name, unit, rms_key, peak_key = spec
    if ch.channel != name or ch.unit != unit:
        return False
    try:
        rms_gate = _require_f64_scalar(ch.max_rms_gate, "max_rms_gate")
        peak_gate = _require_f64_scalar(ch.max_peak_gate, "max_peak_gate")
    except DriftLedgerContractError:
        return False
    if not (0.0 < rms_gate <= _GATE_CEILINGS[rms_key]):
        return False
    if not (0.0 < peak_gate <= _GATE_CEILINGS[peak_key]) or peak_gate < rms_gate:
        return False
    if ch.status == "UNAVAILABLE":
        return ch.rms is None and ch.peak is None
    if ch.status not in ("PASS", "FAIL") or ch.rms is None or ch.peak is None:
        return False
    try:
        rms = _require_f64_scalar(ch.rms, "rms")
        peak = _require_f64_scalar(ch.peak, "peak")
    except DriftLedgerContractError:
        return False
    if rms < 0.0 or peak < 0.0:
        return False
    # Peak (max magnitude) cannot be below RMS beyond a magnitude-scaled slack.
    if peak < rms - _TIME_ALIGN_REL_TOL * max(1.0, rms, peak):
        return False
    recomputed: ChannelStatus = (
        "PASS" if (rms <= rms_gate and peak <= peak_gate) else "FAIL"
    )
    return ch.status == recomputed


def _ledger_consistent(ledger: CrossEngineDriftLedgerV1) -> bool:
    """Recompute schema, pair completeness, counts, and overall verdict."""
    if ledger.schema_id != SCHEMA_ID:
        return False
    if (
        not isinstance(ledger.run_id, str)
        or not ledger.run_id.strip()
        or not ledger.run_id.isascii()
    ):
        return False
    engines = ledger.engines
    if not isinstance(engines, tuple) or not (2 <= len(engines) <= 6):
        return False
    if any(e not in _ENGINE_INDEX for e in engines):
        return False
    if list(engines) != sorted(engines, key=lambda e: _ENGINE_INDEX[e]):
        return False
    if len(set(engines)) != len(engines):
        return False
    for count in (
        ledger.available_channel_count,
        ledger.unavailable_channel_count,
        ledger.failed_channel_count,
    ):
        if isinstance(count, bool) or not isinstance(count, int):
            return False
    expected_pairs = [
        (engines[i], engines[j])
        for i in range(len(engines))
        for j in range(i + 1, len(engines))
    ]
    if not isinstance(ledger.pairs, tuple) or len(ledger.pairs) != len(expected_pairs):
        return False
    avail = unavail = failed = 0
    for pair, (exp_a, exp_b) in zip(ledger.pairs, expected_pairs, strict=True):
        if not isinstance(pair, EnginePairDriftV1):
            return False
        if (pair.engine_a, pair.engine_b) != (exp_a, exp_b):
            return False
        channels = (pair.joint_kinematics, pair.grf, pair.clubhead_velocity)
        for ch, spec in zip(channels, _CHANNEL_SPECS, strict=True):
            if not _channel_consistent(ch, spec):
                return False
            if ch.status == "UNAVAILABLE":
                unavail += 1
            else:
                avail += 1
                failed += int(ch.status == "FAIL")
    if (avail, unavail, failed) != (
        ledger.available_channel_count,
        ledger.unavailable_channel_count,
        ledger.failed_channel_count,
    ):
        return False
    overall: LedgerStatus = (
        "FAIL" if failed > 0 else ("INCOMPLETE" if unavail > 0 else "PASS")
    )
    return ledger.overall_status == overall


def verify_drift_ledger_sha256(ledger: CrossEngineDriftLedgerV1) -> bool:
    """Recompute verdicts/counts from stored metrics, then check the digest.

    A resealed (attacker-recomputed) digest over forged verdicts, counts,
    overall status, or incomplete pairs fails the recomputation checks.
    """
    try:
        if not isinstance(ledger, CrossEngineDriftLedgerV1):
            return False
        if not isinstance(ledger.ledger_sha256, str) or len(ledger.ledger_sha256) != 64:
            return False
        if ledger.ledger_sha256 == EMPTY_SHA256:
            return False
        if not _ledger_consistent(ledger):
            return False
        return hmac.compare_digest(
            ledger.ledger_sha256, _canonical_sha256(_ledger_payload(ledger))
        )
    except (
        AttributeError,
        DriftLedgerContractError,
        KeyError,
        OverflowError,
        TypeError,
        ValueError,
    ):
        return False
