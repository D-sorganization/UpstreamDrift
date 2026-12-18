"""Stage 1 cross-engine independent replay residual-drift gate (Refs #14918)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import hmac
import json
import math
import re

import numpy as np

from src.shared.python.core.physics_constants import GRAVITY_M_S2

SCHEMA_ID: str = "stage1-cross-engine-replay-drift/v1"
CANONICAL_GRAVITY_M_S2: tuple[float, float, float] = (0.0, 0.0, -float(GRAVITY_M_S2))
EMPTY_SHA256: str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_NUM_T = (int, float, np.integer, np.floating)
_PROV_KEYS = ("model_sha256", "capture_sha256")

# Canonical non-widening ceilings; the budget defaults below are these values.
_MAX_Q_DRIFT_RAD: float = 5.0e-3
_MAX_V_DRIFT_RAD_S: float = 5.0e-2
_MAX_POS_RMS_M: float = 2.0e-3
_MAX_TERMINAL_POS_RMS_M: float = 3.0e-3
_MAX_POS_PEAK_M: float = 5.0e-3
_MAX_ENERGY_DRIFT_J: float = 5.0e-2

# Order of the sealed ``applied_budgets`` tuple and of the drift metrics.
_BUDGET_FIELDS = (
    "max_q_drift_rad",
    "max_v_drift_rad_s",
    "max_pos_rms_m",
    "max_terminal_pos_rms_m",
    "max_pos_peak_m",
    "max_energy_drift_j",
)
_BUDGET_CEILINGS = dict(
    zip(
        _BUDGET_FIELDS,
        (
            _MAX_Q_DRIFT_RAD,
            _MAX_V_DRIFT_RAD_S,
            _MAX_POS_RMS_M,
            _MAX_TERMINAL_POS_RMS_M,
            _MAX_POS_PEAK_M,
            _MAX_ENERGY_DRIFT_J,
        ),
        strict=True,
    )
)
_METRIC_FIELDS = (
    "q_max_drift_rad",
    "v_max_drift_rad_s",
    "pos_rms_m",
    "terminal_pos_rms_m",
    "pos_peak_m",
    "energy_max_drift_j",
)
_DRIFT_REASONS = (
    "Q_DRIFT_EXCEEDED",
    "V_DRIFT_EXCEEDED",
    "POS_RMS_DRIFT_EXCEEDED",
    "TERMINAL_POS_RMS_DRIFT_EXCEEDED",
    "POS_PEAK_DRIFT_EXCEEDED",
    "ENERGY_DRIFT_EXCEEDED",
)


class CrossEngineContractError(ValueError):
    """Base contract error for cross-engine replay drift evaluation."""


class CrossEngineContextMismatchError(CrossEngineContractError):
    """Raised when provenance, frame, clock, or mask parity fails."""


class OpenLoopIsolationViolationError(CrossEngineContractError):
    """Raised on feedback leakage, state resets, or Frame-0 mismatch."""


class DriftToleranceWideningError(CrossEngineContractError):
    """Raised when a drift budget exceeds its canonical ceiling."""


def _nz(val: float) -> float:
    return 0.0 if val == 0.0 else float(val)


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return _nz(float(np.max(np.abs(a - b))))


def _rms(x: np.ndarray) -> float:
    return _nz(float(np.sqrt(np.mean(x * x))))


def _req_f64(val: object, name: str, allow_neg: bool = False) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, _NUM_T):
        raise CrossEngineContractError(f"{name} must be non-bool real scalar")
    fval = float(val)
    if not math.isfinite(fval) or (not allow_neg and fval < 0.0):
        raise CrossEngineContractError(f"{name} must be finite")
    return _nz(fval)


def _req_arr(val: object, name: str, ndim: int) -> np.ndarray:
    if not isinstance(val, np.ndarray) or val.dtype.kind not in ("f", "i", "u"):
        raise CrossEngineContractError(f"{name} must be numeric np.ndarray")
    if val.ndim != ndim:
        raise CrossEngineContextMismatchError(f"{name} must be {ndim}D")
    arr = np.asarray(val, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise CrossEngineContractError(f"{name} contains non-finite values")
    return arr


def _req_id(val: object, name: str) -> str:
    """Return the normalized (stripped, casefolded) identity string."""
    if not isinstance(val, str) or not val.strip():
        raise CrossEngineContractError(f"{name} must be a non-empty str")
    return val.strip().casefold()


def _req_sha(val: object, name: str) -> str:
    if not isinstance(val, str) or not _SHA256_RE.match(val) or val == EMPTY_SHA256:
        raise CrossEngineContextMismatchError(f"{name} invalid sha256")
    return val


@dataclass(frozen=True, slots=True)
class CrossEngineDriftBudgetsV1:
    """Non-widening drift ceilings for Stage 1 cross-engine replay."""

    max_q_drift_rad: float = _MAX_Q_DRIFT_RAD
    max_v_drift_rad_s: float = _MAX_V_DRIFT_RAD_S
    max_pos_rms_m: float = _MAX_POS_RMS_M
    max_terminal_pos_rms_m: float = _MAX_TERMINAL_POS_RMS_M
    max_pos_peak_m: float = _MAX_POS_PEAK_M
    max_energy_drift_j: float = _MAX_ENERGY_DRIFT_J

    def __post_init__(self) -> None:
        for fname in _BUDGET_FIELDS:
            val = _req_f64(getattr(self, fname), fname)
            if val <= 0.0:
                raise CrossEngineContractError(f"{fname} must be > 0.0")
            ceil = _BUDGET_CEILINGS[fname]
            if val > ceil:
                raise DriftToleranceWideningError(f"{fname}={val} > {ceil}")
            object.__setattr__(self, fname, val)


@dataclass(frozen=True, slots=True)
class EngineRolloutTraceV1:
    """Immutable single-engine rollout trace for cross-engine adjudication."""

    capture_id: str
    engine_id: str
    frame_id: str
    gravity_m_s2: tuple[float, float, float]
    model_sha256: str
    capture_sha256: str
    timestamps_s: np.ndarray
    q: np.ndarray
    v: np.ndarray
    marker_pos_m: np.ndarray
    valid_marker_mask: np.ndarray
    total_energy_j: np.ndarray
    kp_max: float = 0.0
    kd_max: float = 0.0
    state_reset_count: int = 0


@dataclass(frozen=True, slots=True)
class CrossEngineDriftReceiptV1:
    """Deterministic sealed receipt for cross-engine replay drift verdict."""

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
    # Gate configuration the verdict was adjudicated under (sealed like the
    # metrics); defaults keep pre-existing positional constructions valid.
    applied_budgets: tuple[float, ...] = ()
    frame_id: str = ""
    gravity_m_s2: tuple[float, float, float] = (0.0, 0.0, 0.0)


def _canonical_sha256(r: CrossEngineDriftReceiptV1) -> str:
    d = {
        k: _nz(v) if isinstance(v, float) else list(v) if isinstance(v, tuple) else v
        for k, v in asdict(r).items()
        if k != "receipt_sha256"
    }
    return hashlib.sha256(
        json.dumps(d, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
    ).hexdigest()


def _validate_trace(
    tr: EngineRolloutTraceV1, lbl: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    _req_id(tr.engine_id, f"{lbl}.engine_id")
    _req_id(tr.capture_id, f"{lbl}.capture_id")
    kp, kd = _req_f64(tr.kp_max, f"{lbl}.kp"), _req_f64(tr.kd_max, f"{lbl}.kd")
    rst = tr.state_reset_count
    if isinstance(rst, bool) or not isinstance(rst, int) or rst < 0:
        raise CrossEngineContractError(f"{lbl}.state_reset_count invalid")
    if not isinstance(tr.gravity_m_s2, (tuple, list)) or len(tr.gravity_m_s2) != 3:
        raise CrossEngineContractError(f"{lbl}.gravity_m_s2 invalid")
    g_v = np.array([_req_f64(g, "g", True) for g in tr.gravity_m_s2], dtype=np.float64)
    t_s = _req_arr(tr.timestamps_s, f"{lbl}.timestamps_s", 1)
    q = _req_arr(tr.q, f"{lbl}.q", 2)
    v = _req_arr(tr.v, f"{lbl}.v", 2)
    pos = _req_arr(tr.marker_pos_m, f"{lbl}.marker_pos_m", 3)
    ene = _req_arr(tr.total_energy_j, f"{lbl}.total_energy_j", 1)
    msk = tr.valid_marker_mask
    if not isinstance(msk, np.ndarray) or msk.dtype != np.bool_:
        raise CrossEngineContractError(f"{lbl}.valid_marker_mask must be bool")
    n_t = t_s.shape[0]
    bad_s = msk.ndim != 2 or pos.shape[2] != 3 or msk.shape != pos.shape[:2] or n_t < 5
    bad_a = any(a.shape[0] != n_t or a.shape[1] < 1 for a in (q, v, pos))
    if bad_s or bad_a or ene.shape[0] != n_t or not np.all(np.diff(t_s) > 0.0):
        raise CrossEngineContextMismatchError(f"{lbl} shape, energy, or clock invalid")
    g_ref = np.asarray(CANONICAL_GRAVITY_M_S2)
    if tr.frame_id != "z_up_rh" or _max_abs(g_v, g_ref) > 1e-12:
        raise CrossEngineContextMismatchError(f"{lbl} frame or gravity non-canonical")
    _req_sha(tr.model_sha256, "model_sha256")
    _req_sha(tr.capture_sha256, "capture_sha256")
    if kp > 0.0 or kd > 0.0 or rst != 0:
        raise OpenLoopIsolationViolationError(f"{lbl} open-loop isolation violated")
    return t_s, q, v, pos, msk, ene


def evaluate_cross_engine_replay_drift(
    anchor: EngineRolloutTraceV1,
    replay: EngineRolloutTraceV1,
    budgets: CrossEngineDriftBudgetsV1 = CrossEngineDriftBudgetsV1(),
) -> CrossEngineDriftReceiptV1:
    """Adjudicate cross-engine open-loop replay drift and seal a canonical receipt.

    Energy contract (AC-03, zero-reference): ``energy_max_drift_j`` compares
    each trace against its own first sample, so a constant cross-engine
    energy offset is invisible by design; only within-trace energy change
    drift is gated. The sealed receipt binds the applied budgets, frame_id
    and gravity so an auditor can tell which ceilings produced the verdict.
    """
    if not (
        isinstance(anchor, EngineRolloutTraceV1)
        and isinstance(replay, EngineRolloutTraceV1)
        and isinstance(budgets, CrossEngineDriftBudgetsV1)
    ):  # noqa: E501
        raise CrossEngineContractError("Invalid trace or budget type")
    t_a, q_a, v_a, p_a, m_a, e_a = _validate_trace(anchor, "anchor")
    t_r, q_r, v_r, p_r, m_r, e_r = _validate_trace(replay, "replay")
    ae, re_id = (
        _req_id(anchor.engine_id, "anchor.engine_id"),
        _req_id(replay.engine_id, "replay.engine_id"),
    )
    if ae == re_id:
        raise CrossEngineContextMismatchError("Distinct engine_ids required")
    if _req_id(anchor.capture_id, "capture_id") != _req_id(
        replay.capture_id, "replay.capture_id"
    ) or any(getattr(anchor, k) != getattr(replay, k) for k in _PROV_KEYS):
        raise CrossEngineContextMismatchError("Provenance mismatch")
    if t_a.shape != t_r.shape or _max_abs(t_a, t_r) > 1e-12:
        raise CrossEngineContextMismatchError("Clock alignment mismatch")
    if q_a.shape != q_r.shape or v_a.shape != v_r.shape:
        raise CrossEngineContextMismatchError("State dimension mismatch")
    if m_a.shape != m_r.shape or not np.array_equal(m_a, m_r) or not np.any(m_a):
        raise CrossEngineContextMismatchError("valid_marker_mask mismatch or all False")
    term_rows = t_a >= (t_a[0] + 0.80 * (t_a[-1] - t_a[0]) - 1e-12)
    if not np.any(m_a[term_rows]):
        raise CrossEngineContextMismatchError("No valid markers in terminal window")
    if _max_abs(q_r[0], q_a[0]) > 1e-12 or _max_abs(v_r[0], v_a[0]) > 1e-12:
        raise OpenLoopIsolationViolationError("Frame-0 initial-state mismatch")
    dist = np.linalg.norm(p_r - p_a, axis=2)
    vd, td = dist[m_a], dist[m_a & term_rows[:, None]]
    q_d, v_d = _max_abs(q_r, q_a), _max_abs(v_r, v_a)
    p_rms, t_rms = _rms(vd), _rms(td)
    p_pk, e_d = _nz(float(np.max(vd))), _max_abs(e_r - e_r[0], e_a - e_a[0])
    metrics = (q_d, v_d, p_rms, t_rms, p_pk, e_d)
    budget_vals = tuple(getattr(budgets, f) for f in _BUDGET_FIELDS)
    reasons = tuple(
        code
        for val, lim, code in zip(metrics, budget_vals, _DRIFT_REASONS, strict=True)
        if val > lim
    )
    draft = CrossEngineDriftReceiptV1(
        SCHEMA_ID,
        anchor.capture_id,
        anchor.engine_id,
        replay.engine_id,
        anchor.model_sha256,
        anchor.capture_sha256,
        not reasons,
        *metrics,
        reasons,
        "",
        applied_budgets=budget_vals,
        frame_id=anchor.frame_id,
        gravity_m_s2=CANONICAL_GRAVITY_M_S2,
    )
    return replace(draft, receipt_sha256=_canonical_sha256(draft))


def _finite_metric(val: object) -> bool:
    return (
        not isinstance(val, (bool, np.bool_))
        and isinstance(val, _NUM_T)
        and math.isfinite(float(val))
    )


def verify_cross_engine_drift_receipt(receipt: CrossEngineDriftReceiptV1) -> bool:
    """Verify a drift receipt against its sealed metrics and applied budgets.

    Fail-closed contract: the seal is unkeyed SHA-256, so integrity alone is
    not authenticity. Admission and the rejection-reason tuple are therefore
    re-derived from the receipt's own metrics and sealed ``applied_budgets``
    and must agree exactly. Any tampered or round-tripped receipt (non-str
    digest, non-finite or non-numeric metric, widened budget, unserialisable
    field) returns ``False``; this verifier never raises on receipt content.
    """
    if not isinstance(receipt, CrossEngineDriftReceiptV1):
        return False
    s = receipt.receipt_sha256
    if not isinstance(s, str) or not _SHA256_RE.match(s) or s == EMPTY_SHA256:
        return False
    if not all(_finite_metric(getattr(receipt, f)) for f in _METRIC_FIELDS):
        return False
    if not isinstance(receipt.admitted, bool):
        return False
    budgets, reasons = receipt.applied_budgets, receipt.rejection_reasons
    if not isinstance(budgets, tuple) or len(budgets) != len(_BUDGET_FIELDS):
        return False
    if not all(_finite_metric(b) and float(b) > 0.0 for b in budgets):
        return False
    if any(
        float(b) > _BUDGET_CEILINGS[f]
        for b, f in zip(budgets, _BUDGET_FIELDS, strict=True)
    ):
        return False
    try:  # identity fields must be valid strings, not raw objects.
        if _req_id(receipt.anchor_engine_id, "anchor") == _req_id(
            receipt.replay_engine_id, "replay"
        ):
            return False
        _req_id(receipt.capture_id, "capture_id")
    except CrossEngineContractError:
        return False
    if (
        not isinstance(reasons, tuple)
        or not all(isinstance(c, str) for c in reasons)
        or len(set(reasons)) != len(reasons)
    ):
        return False
    derived = tuple(
        code
        for field, lim, code in zip(
            _METRIC_FIELDS, budgets, _DRIFT_REASONS, strict=True
        )
        if getattr(receipt, field) > float(lim)
    )
    if reasons != derived or receipt.admitted is not (not derived):
        return False
    try:
        expected = _canonical_sha256(receipt)
    except (TypeError, ValueError):
        return False
    return hmac.compare_digest(expected, s)
