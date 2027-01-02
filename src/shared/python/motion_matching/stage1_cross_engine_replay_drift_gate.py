"""Stage 1 cross-engine independent replay residual-drift gate (UpstreamDrift#14918)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
import hashlib
import hmac
import json
import math
import re

import numpy as np
from numpy.typing import NDArray

SCHEMA_ID = "stage1-cross-engine-replay-drift/v1"
CANONICAL_GRAVITY_M_S2: tuple[float, float, float] = (0.0, 0.0, -9.80665)
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
CANONICAL_FRAME_ID = "z_up_rh"

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_CLOCK_TOLERANCE_S = 1.0e-12
_STATE_TOLERANCE = 1.0e-12
_GRAVITY_TOLERANCE = 1.0e-12
_MIN_FRAMES = 5
_TERMINAL_FRACTION = 0.80
_REASON_CODES = (
    "Q_DRIFT_EXCEEDED",
    "V_DRIFT_EXCEEDED",
    "POS_RMS_DRIFT_EXCEEDED",
    "TERMINAL_POS_RMS_DRIFT_EXCEEDED",
    "POS_PEAK_DRIFT_EXCEEDED",
    "ENERGY_DRIFT_EXCEEDED",
)

Array = NDArray[np.float64]


class CrossEngineContractError(ValueError):
    """Fail-closed violation of a cross-engine drift-gate contract."""


class CrossEngineContextMismatchError(CrossEngineContractError):
    """Provenance, frame, clock, or marker-mask parity violated."""


class OpenLoopIsolationViolationError(CrossEngineContractError):
    """Closed-loop gain, mid-rollout reset, or frame-0 offset detected."""


class DriftToleranceWideningError(CrossEngineContractError):
    """A requested drift budget exceeds its canonical Stage 1 ceiling."""


@dataclass(frozen=True, slots=True)
class CrossEngineDriftBudgetsV1:
    max_q_drift_rad: float = 5.0e-3
    max_v_drift_rad_s: float = 5.0e-2
    max_pos_rms_m: float = 2.0e-3
    max_terminal_pos_rms_m: float = 3.0e-3
    max_pos_peak_m: float = 5.0e-3
    max_energy_drift_j: float = 5.0e-2

    def __post_init__(self) -> None:
        for name in _CEILINGS:
            value = _require_finite_scalar(f"budgets.{name}", getattr(self, name))
            if value <= 0.0:
                raise CrossEngineContractError(f"budgets.{name} must be > 0.0")
            if value > _CEILINGS[name]:
                raise DriftToleranceWideningError(f"budgets.{name} widens ceiling")


_CEILINGS = {f.name: float(f.default) for f in fields(CrossEngineDriftBudgetsV1)}


@dataclass(frozen=True, slots=True)
class EngineRolloutTraceV1:
    capture_id: str
    engine_id: str
    frame_id: str
    gravity_m_s2: tuple[float, float, float]
    model_sha256: str
    capture_sha256: str
    timestamps_s: Array
    q: Array
    v: Array
    marker_pos_m: Array
    valid_marker_mask: NDArray[np.bool_]
    total_energy_j: Array
    kp_max: float = 0.0
    kd_max: float = 0.0
    state_reset_count: int = 0


@dataclass(frozen=True, slots=True)
class CrossEngineDriftReceiptV1:
    schema_id: str
    capture_id: str
    anchor_engine_id: str
    replay_engine_id: str
    model_sha256: str
    capture_sha256: str
    admitted: bool
    q_max_drift_rad: float
    v_max_drift_rad_s: float
    pos_rms_m: float
    terminal_pos_rms_m: float
    pos_peak_m: float
    energy_max_drift_j: float
    rejection_reasons: tuple[str, ...]
    receipt_sha256: str


Trace = EngineRolloutTraceV1


def _require_finite_scalar(name: str, raw: object) -> float:
    if isinstance(raw, (bool, np.bool_)):
        raise CrossEngineContractError(f"{name}: bool rejected")
    if not isinstance(raw, (int, float, np.integer, np.floating)):
        raise CrossEngineContractError(f"{name}: numeric scalar required")
    value = float(raw)
    if not math.isfinite(value):
        raise CrossEngineContractError(f"{name}: NaN/Inf rejected")
    return value


def _require_reset_count(name: str, raw: object) -> int:
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)):
        raise CrossEngineContractError(f"{name}: non-bool int required")
    value = int(raw)
    if value < 0:
        raise CrossEngineContractError(f"{name}: must be >= 0")
    return value


def _require_f64_array(name: str, raw: object) -> Array:
    if not isinstance(raw, np.ndarray):
        raise CrossEngineContractError(f"{name}: np.ndarray required")
    if raw.dtype == np.bool_ or raw.dtype == object:
        raise CrossEngineContractError(f"{name}: bool/object dtype rejected")
    if not np.issubdtype(raw.dtype, np.number):
        raise CrossEngineContractError(f"{name}: numeric dtype required")
    if not bool(np.all(np.isfinite(raw))):
        raise CrossEngineContractError(f"{name}: NaN/Inf rejected")
    return raw


def _require_sha256(name: str, raw: object) -> str:
    if not isinstance(raw, str) or raw == EMPTY_SHA256 or not _HEX64.match(raw):
        raise CrossEngineContextMismatchError(f"{name}: non-empty 64-hex digest")
    return raw


def _require_trace_hygiene(role: str, trace: Trace) -> None:
    if not isinstance(trace.capture_id, str) or not trace.capture_id:
        raise CrossEngineContractError(f"{role}: capture_id must be non-empty")
    _require_finite_scalar(f"{role}.kp_max", trace.kp_max)
    _require_finite_scalar(f"{role}.kd_max", trace.kd_max)
    _require_reset_count(f"{role}.state_reset_count", trace.state_reset_count)
    t_s = _require_f64_array(f"{role}.timestamps_s", trace.timestamps_s)
    _require_f64_array(f"{role}.q", trace.q)
    _require_f64_array(f"{role}.v", trace.v)
    pos = _require_f64_array(f"{role}.marker_pos_m", trace.marker_pos_m)
    _require_f64_array(f"{role}.total_energy_j", trace.total_energy_j)
    mask = trace.valid_marker_mask
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_:
        raise CrossEngineContextMismatchError(f"{role}: strict bool mask required")
    if t_s.ndim != 1 or pos.ndim != 3 or pos.shape[2] != 3:
        raise CrossEngineContractError(f"{role}: 1D clock and (T, M, 3) markers")
    if mask.ndim != 2 or mask.shape[0] != t_s.shape[0] or mask.shape[1] < 1:
        raise CrossEngineContextMismatchError(f"{role}: mask must be (T, M), M >= 1")


def _require_context_parity(anchor: Trace, replay: Trace) -> None:
    for role, trace in (("anchor", anchor), ("replay", replay)):
        if not isinstance(trace.engine_id, str) or not trace.engine_id:
            raise CrossEngineContextMismatchError(f"{role}: engine_id required")
        if trace.frame_id != CANONICAL_FRAME_ID:
            raise CrossEngineContextMismatchError(f"{role}: frame_id must be z_up_rh")
        g = trace.gravity_m_s2
        if len(g) != 3:
            raise CrossEngineContextMismatchError(f"{role}: gravity must be 3-D")
        err = max(abs(a - b) for a, b in zip(g, CANONICAL_GRAVITY_M_S2, strict=True))
        if err > _GRAVITY_TOLERANCE:
            raise CrossEngineContextMismatchError(f"{role}: non-canonical gravity")
        _require_sha256(f"{role}.model_sha256", trace.model_sha256)
        _require_sha256(f"{role}.capture_sha256", trace.capture_sha256)
    if anchor.engine_id == replay.engine_id:
        raise CrossEngineContextMismatchError("anchor/replay engine_id must differ")
    if anchor.capture_id != replay.capture_id:
        raise CrossEngineContextMismatchError("capture_id mismatch")
    if anchor.model_sha256 != replay.model_sha256:
        raise CrossEngineContextMismatchError("model_sha256 mismatch")
    if anchor.capture_sha256 != replay.capture_sha256:
        raise CrossEngineContextMismatchError("capture_sha256 mismatch")
    for role, t_s in (("anchor", anchor.timestamps_s), ("replay", replay.timestamps_s)):
        if t_s.shape[0] < _MIN_FRAMES or not bool(np.all(np.diff(t_s) > 0.0)):
            raise CrossEngineContextMismatchError(f"{role}: clock must be monotonic")
    if anchor.timestamps_s.shape != replay.timestamps_s.shape:
        raise CrossEngineContextMismatchError("clock length mismatch")
    offset = float(np.max(np.abs(anchor.timestamps_s - replay.timestamps_s)))
    if offset > _CLOCK_TOLERANCE_S:
        raise CrossEngineContextMismatchError("clock misaligned")
    anchor_mask = anchor.valid_marker_mask
    replay_mask = replay.valid_marker_mask
    if anchor_mask.shape != replay_mask.shape:
        raise CrossEngineContextMismatchError("mask shape mismatch")
    if not bool(np.any(anchor_mask)):
        raise CrossEngineContextMismatchError("mask must contain a True")
    if not bool(np.array_equal(anchor_mask, replay_mask)):
        raise CrossEngineContextMismatchError("mask mismatch")


def _require_open_loop_isolation(anchor: Trace, replay: Trace) -> None:
    for role, trace in (("anchor", anchor), ("replay", replay)):
        if trace.kp_max != 0.0 or trace.kd_max != 0.0:
            raise OpenLoopIsolationViolationError(f"{role}: gains must be 0.0")
        if trace.state_reset_count != 0:
            raise OpenLoopIsolationViolationError(f"{role}: state resets forbidden")
    q0 = float(np.max(np.abs(replay.q[0] - anchor.q[0])))
    v0 = float(np.max(np.abs(replay.v[0] - anchor.v[0])))
    if q0 > _STATE_TOLERANCE or v0 > _STATE_TOLERANCE:
        raise OpenLoopIsolationViolationError("frame-0 q/v lock violated")


def _measure_drift(anchor: Trace, replay: Trace) -> tuple[float, ...]:
    mask = anchor.valid_marker_mask
    delta = anchor.marker_pos_m - replay.marker_pos_m
    sq_m = np.sum(delta * delta, axis=2, dtype=np.float64)
    pos_rms = math.sqrt(float(np.sum(sq_m[mask]) / np.count_nonzero(mask)))
    pos_peak = math.sqrt(float(np.max(sq_m[mask])))
    t_s = anchor.timestamps_s
    threshold = float(t_s[0] + _TERMINAL_FRACTION * (t_s[-1] - t_s[0]))
    # The real threshold can round ~2 ulps up and drop an exactly-qualifying
    # boundary sample; widen by 2 ulps only (never a full grid step).
    threshold -= 2.0 * math.ulp(threshold)
    terminal = mask & (t_s >= threshold)[:, np.newaxis]
    if not bool(np.any(terminal)):
        raise CrossEngineContextMismatchError("terminal window has no valid marker")
    term_rms = math.sqrt(float(np.sum(sq_m[terminal]) / np.count_nonzero(terminal)))
    frames = np.any(mask, axis=1)
    d_anc = np.diff(anchor.total_energy_j, prepend=anchor.total_energy_j[0])
    d_rep = np.diff(replay.total_energy_j, prepend=replay.total_energy_j[0])
    # Tuple order matches CrossEngineDriftBudgetsV1 fields and _REASON_CODES.
    return (
        float(np.max(np.abs(anchor.q[frames] - replay.q[frames]))),
        float(np.max(np.abs(anchor.v[frames] - replay.v[frames]))),
        pos_rms,
        term_rms,
        pos_peak,
        float(np.max(np.abs((d_rep - d_anc)[frames]))),
    )


def _receipt_payload(receipt: CrossEngineDriftReceiptV1) -> dict[str, object]:
    p: dict[str, object] = asdict(receipt)
    p.pop("receipt_sha256", None)
    return {k: 0.0 if isinstance(v, float) and v == 0.0 else v for k, v in p.items()}


def _canonical_sha256(payload: dict[str, object]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def verify_cross_engine_drift_receipt(receipt: CrossEngineDriftReceiptV1) -> bool:
    """Recompute the canonical RFC-8259 SHA-256 seal and compare in constant time."""
    expected = _canonical_sha256(_receipt_payload(receipt))
    return hmac.compare_digest(expected, receipt.receipt_sha256)


def evaluate_cross_engine_replay_drift(
    anchor: EngineRolloutTraceV1,
    replay: EngineRolloutTraceV1,
    budgets: CrossEngineDriftBudgetsV1 = CrossEngineDriftBudgetsV1(),
) -> CrossEngineDriftReceiptV1:
    """Admit an independent secondary-engine replay only under every contract."""
    _require_trace_hygiene("anchor", anchor)
    _require_trace_hygiene("replay", replay)
    _require_context_parity(anchor, replay)
    _require_open_loop_isolation(anchor, replay)
    metrics = _measure_drift(anchor, replay)
    caps = [float(value) for value in asdict(budgets).values()]
    pairs = zip(_REASON_CODES, metrics, caps, strict=True)
    reasons = tuple(code for code, value, cap in pairs if value > cap)
    receipt = CrossEngineDriftReceiptV1(
        schema_id=SCHEMA_ID,
        capture_id=anchor.capture_id,
        anchor_engine_id=anchor.engine_id,
        replay_engine_id=replay.engine_id,
        model_sha256=anchor.model_sha256,
        capture_sha256=anchor.capture_sha256,
        admitted=not reasons,
        q_max_drift_rad=metrics[0],
        v_max_drift_rad_s=metrics[1],
        pos_rms_m=metrics[2],
        terminal_pos_rms_m=metrics[3],
        pos_peak_m=metrics[4],
        energy_max_drift_j=metrics[5],
        rejection_reasons=reasons,
        receipt_sha256=EMPTY_SHA256,
    )
    return replace(receipt, receipt_sha256=_canonical_sha256(_receipt_payload(receipt)))
