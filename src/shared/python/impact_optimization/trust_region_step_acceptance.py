# fmt: off
# ruff: noqa: E301, E302, E305, E306, E701, E702
"""Spline-torque trust-region step acceptance & Armijo line-search gate (Refs #14559).

Accepts or rejects one full step by the reduction ratio rho, else Armijo-backtracks
alpha_j = beta**j along the envelope-clamped torque arc; updates the radius (shrink
/ hold / expand), reports binding torque constraints and seals the verdict in an
RFC-8259 SHA-256 receipt.  ZTCF/ZVCF provenance follows #14497 / ADR-0062 (ZTCF =
passive drift, ZVCF = active control; z_up_rh, SI).  The spec's 10-parameter entry
point is folded around frozen TorqueEnvelopeV1 / ReductionOracleV1 DTOs to respect
the 8-parameter architecture budget (band2-2908 precedent); acceptance behaviour is
unchanged.  Guards are explicit if/raise (python -O parity); callers never mutate.
"""
from __future__ import annotations
import hashlib
import hmac
import json
import math
import re
from dataclasses import dataclass, fields
from typing import Any, Callable
import numpy as np
from src.shared.python.contracts import ContractViolationError, ensure, require

ObjectiveFn = Callable[[np.ndarray], float]
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_HEX64 = re.compile(r"[0-9a-f]{64}")
_REJECTED = "REJECTED_BACKTRACK_EXHAUSTED"

class StepAcceptanceContractError(ContractViolationError, ValueError):
    """Fail-closed contract violation raised by the step-acceptance gate."""

def _pre(cond: bool, message: str, value: Any = None) -> None:
    """Explicit precondition guard; raises under python and python -O alike."""
    if not cond: raise StepAcceptanceContractError("pre-condition", message, value)
    require(cond, message, value)

def _post(cond: bool, message: str, value: Any = None) -> None:
    """Explicit postcondition guard; raises under python and python -O alike."""
    if not cond: raise StepAcceptanceContractError("post-condition", message, value)
    ensure(cond, message, value)

def _f64_scalar(name: str, value: object, *, finite: bool = True) -> float:
    """PRE-01: inspect a raw scalar before coercion; reject bool, non-reals, NaN, inf."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise StepAcceptanceContractError("pre-condition", f"{name} must be a real number", type(value).__name__)
    out = float(value)
    _pre(not finite or math.isfinite(out), f"{name} must be finite", out)
    return out

def _f64_1d(name: str, value: object, *, size: int | None = None) -> np.ndarray:
    """PRE-01/03: read-only float64 copy of a finite 1-D numeric array (n >= 1)."""
    if not isinstance(value, np.ndarray) or value.dtype.kind not in "if":
        raise StepAcceptanceContractError("pre-condition", f"{name} must be a numeric 1-D ndarray", type(value).__name__)
    _pre(value.ndim == 1 and value.size >= 1 and (size is None or value.size == size),
         f"{name} must be a 1-D array of {size or '>=1'} numeric entries", value.shape)
    arr = np.array(value, dtype=np.float64, copy=True)
    _pre(bool(np.all(np.isfinite(arr))), f"{name} must be finite")
    arr.setflags(write=False)
    return arr

def _strict_int(name: str, value: object, *, minimum: int) -> int:
    """Accept only non-bool (numpy) integers >= minimum; reject bools and floats."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise StepAcceptanceContractError("pre-condition", f"{name} must be a non-bool integer", type(value).__name__)
    out = int(value)
    _pre(out >= minimum, f"{name} must be >= {minimum}", out)
    return out

def _store(obj: Any, values: dict[str, Any]) -> None:
    """Write validated values back onto a frozen DTO."""
    for name, val in values.items(): object.__setattr__(obj, name, val)

def _norm0(value: float) -> float:
    """RFC-8259 hygiene: normalize -0.0 to +0.0 before canonical serialization."""
    return 0.0 if value == 0.0 else float(value)

@dataclass(frozen=True, slots=True)
class TrustRegionStateV1:
    """Current trust radius (N m torque space) with its floor and ceiling."""
    radius: float; min_radius: float = 1.0e-6; max_radius: float = 10.0

    def __post_init__(self) -> None:
        vals = {n: _f64_scalar(n, getattr(self, n)) for n in ("radius", "min_radius", "max_radius")}
        _pre(0.0 < vals["min_radius"] <= vals["radius"] <= vals["max_radius"],
             "PRE-02 requires 0 < min_radius <= radius <= max_radius", tuple(vals.values()))
        _store(self, vals)

@dataclass(frozen=True, slots=True)
class StepAcceptanceConfigV1:
    """Acceptance, shrink/expand, Armijo and sealing constants for one gate call."""
    eta_accept: float = 0.25; eta_expand: float = 0.75
    shrink_factor: float = 0.25; expand_factor: float = 2.0
    backtrack_beta: float = 0.5; armijo_c1: float = 1.0e-4
    max_backtracks: int = 8; binding_tol_nm: float = 1.0e-9; seed: int = 0

    def __post_init__(self) -> None:
        names = ("eta_accept", "eta_expand", "shrink_factor", "expand_factor",
                 "backtrack_beta", "armijo_c1", "binding_tol_nm")
        vals: dict[str, Any] = {n: _f64_scalar(n, getattr(self, n)) for n in names}
        _pre(0.0 < vals["eta_accept"] < vals["eta_expand"] < 1.0
             and 0.0 < vals["shrink_factor"] < 1.0 < vals["expand_factor"]
             and 0.0 < vals["backtrack_beta"] < 1.0
             and 0.0 < vals["armijo_c1"] <= 0.5 and vals["binding_tol_nm"] >= 0.0,
             "PRE-02 eta/factor/beta/c1 domain violated", tuple(vals.values()))
        vals.update({"max_backtracks": _strict_int("max_backtracks", self.max_backtracks, minimum=1),
                     "seed": _strict_int("seed", self.seed, minimum=0)})
        _store(self, vals)

@dataclass(frozen=True, slots=True)
class TorqueEnvelopeV1:
    """Folded tau_min_nm / tau_max_nm box (N m): ordered, finite, equal-length."""
    tau_min_nm: np.ndarray; tau_max_nm: np.ndarray

    def __post_init__(self) -> None:
        lo = _f64_1d("tau_min_nm", self.tau_min_nm)
        hi = _f64_1d("tau_max_nm", self.tau_max_nm, size=lo.size)
        _pre(bool(np.all(lo < hi)), "PRE-03 tau_min_nm must be < tau_max_nm elementwise")
        _store(self, {"tau_min_nm": lo, "tau_max_nm": hi})

@dataclass(frozen=True, slots=True)
class ReductionOracleV1:
    """Folded objective_fn / current_obj / predicted_reduction evaluation model."""
    objective_fn: ObjectiveFn; current_obj: float; predicted_reduction: float

    def __post_init__(self) -> None:
        _pre(callable(self.objective_fn), "objective_fn must be callable", self.objective_fn)
        f_curr = _f64_scalar("current_obj", self.current_obj)
        pred = _f64_scalar("predicted_reduction", self.predicted_reduction)
        _pre(pred > 0.0, "PRE-03 predicted_reduction must be > 0", pred)
        _store(self, {"current_obj": f_curr, "predicted_reduction": pred})

@dataclass(frozen=True, slots=True)
class ZtcfZvcfProvenanceV1:
    """#14497/ADR-0062 record locking z_up_rh SI accelerations (ztcf/1, zvcf/2)."""
    frame_id: str; units: str; ztcf_id: str; zvcf_id: str
    a_ztcf_rad_s2: np.ndarray; a_zvcf_rad_s2: np.ndarray
    a_full_rad_s2: np.ndarray; a_zvcf_zero_torque_rad_s2: np.ndarray

    def __post_init__(self) -> None:
        for name, want in zip(("frame_id", "units", "ztcf_id", "zvcf_id"),
                              ("z_up_rh", "SI", "ztcf/1", "zvcf/2"), strict=True):
            raw = getattr(self, name)
            _pre(isinstance(raw, str) and raw == want, f"PRE-04 {name} must be '{want}'", raw)
        ztcf = _f64_1d("a_ztcf_rad_s2", self.a_ztcf_rad_s2)
        zvcf = _f64_1d("a_zvcf_rad_s2", self.a_zvcf_rad_s2, size=ztcf.size)
        full = _f64_1d("a_full_rad_s2", self.a_full_rad_s2, size=ztcf.size)
        zero = _f64_1d("a_zvcf_zero_torque_rad_s2", self.a_zvcf_zero_torque_rad_s2, size=ztcf.size)
        closure = float(np.max(np.abs((ztcf + zvcf) - full)))
        _pre(closure <= 1.0e-12 * max(1.0, float(np.max(np.abs(full)))),
             "PRE-04 superposition closure (a_ZTCF + a_ZVCF) == a_full violated", closure)
        _pre(float(np.max(np.abs(zero))) <= 1.0e-15,
             "PRE-04 zero-torque control identity violated", float(np.max(np.abs(zero))))
        _store(self, {"a_ztcf_rad_s2": ztcf, "a_zvcf_rad_s2": zvcf,
                      "a_full_rad_s2": full, "a_zvcf_zero_torque_rad_s2": zero})

@dataclass(frozen=True, slots=True)
class BindingTorqueConstraint:
    """One torque coordinate pinned within binding_tol_nm of its envelope side."""
    index: int; side: str; clearance_nm: float

    def __post_init__(self) -> None:
        clearance = _f64_scalar("clearance_nm", self.clearance_nm)
        _pre(self.side in ("lower", "upper"), "side must be 'lower' or 'upper'", self.side)
        _pre(clearance >= 0.0, "clearance_nm must be >= 0", clearance)
        _store(self, {"index": _strict_int("index", self.index, minimum=0), "clearance_nm": _norm0(clearance)})

@dataclass(frozen=True, slots=True)
class StepAcceptanceReceiptV1:
    """Sealed, replay-verdictable outcome of one trust-region acceptance step."""
    accepted: bool; status: str; rho: float; alpha_accepted: float
    backtracks_used: int; current_obj: float; next_obj: float; next_radius: float
    radius_floor_reached: bool; tau_next_nm: np.ndarray
    binding_constraints: tuple[BindingTorqueConstraint, ...]
    seed: int; ztcf_id: str; zvcf_id: str; receipt_sha256: str

    def __post_init__(self) -> None:
        _pre(self.status in ("ACCEPTED_FULL", "ACCEPTED_BACKTRACK", _REJECTED), "status must be a sealed verdict", self.status)
        _pre(isinstance(self.binding_constraints, tuple)
             and all(isinstance(b, BindingTorqueConstraint) for b in self.binding_constraints),
             "binding_constraints must be a tuple of BindingTorqueConstraint", self.binding_constraints)
        sealed = self.receipt_sha256
        _pre(isinstance(sealed, str) and _HEX64.fullmatch(sealed) is not None and sealed != EMPTY_SHA256,
             "receipt_sha256 must be a 64-hex lowercase digest != EMPTY_SHA256", sealed)
        vals: dict[str, Any] = {n: _norm0(_f64_scalar(n, getattr(self, n)))
                               for n in ("rho", "alpha_accepted", "current_obj", "next_obj", "next_radius")}
        vals.update({"backtracks_used": _strict_int("backtracks_used", self.backtracks_used, minimum=0),
                     "seed": _strict_int("seed", self.seed, minimum=0),
                     "tau_next_nm": _f64_1d("tau_next_nm", self.tau_next_nm)})
        _store(self, vals)

def _binding_constraints(tau: np.ndarray, lo: np.ndarray, hi: np.ndarray, tol: float) -> tuple[BindingTorqueConstraint, ...]:
    """AC-02: deterministically ordered constraints tau_next sits within tol of."""
    hits: list[BindingTorqueConstraint] = []
    for i in range(tau.size):
        lower = float(np.float64(tau[i]) - np.float64(lo[i]))
        upper = float(np.float64(hi[i]) - np.float64(tau[i]))
        if abs(lower) <= tol: hits.append(BindingTorqueConstraint(i, "lower", max(lower, 0.0)))
        if abs(upper) <= tol: hits.append(BindingTorqueConstraint(i, "upper", max(upper, 0.0)))
    hits.sort(key=lambda b: (b.index, b.side))
    return tuple(hits)

def _backtrack_along_arc(oracle: ReductionOracleV1, curr: np.ndarray, step: np.ndarray,
                         lo: np.ndarray, hi: np.ndarray, config: StepAcceptanceConfigV1) -> tuple[float, int, np.ndarray, float]:
    """AC-01 Armijo search over alpha_j = beta**j along the envelope-clamped arc."""
    f_curr, pred = oracle.current_obj, oracle.predicted_reduction
    for j in range(1, config.max_backtracks + 1):
        alpha = config.backtrack_beta**j
        trial = np.clip(curr + alpha * step, lo, hi)
        trial.setflags(write=False)
        f_trial = _f64_scalar("objective_fn result", oracle.objective_fn(trial), finite=False)
        if math.isfinite(f_trial) and f_trial <= f_curr - config.armijo_c1 * alpha * pred:
            return alpha, j, trial, f_trial
    return 0.0, config.max_backtracks, curr, f_curr

def _jsonable(fields: dict[str, Any]) -> dict[str, Any]:
    """Canonicalize a receipt-shaped dict: arrays -> float lists, bindings -> triples."""
    out = dict(fields)
    out["tau_next_nm"] = [float(v) for v in fields["tau_next_nm"]]
    out["binding_constraints"] = [[b.index, b.side, b.clearance_nm] for b in fields["binding_constraints"]]
    return out

def _canonical_receipt_sha256(payload: dict[str, Any]) -> str:
    """AC-05: SHA-256 over sorted-key RFC-8259 UTF-8 JSON (allow_nan=False)."""
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def _seal_receipt(fields: dict[str, Any]) -> StepAcceptanceReceiptV1:
    """Seal a field dict with its canonical digest and construct the receipt."""
    data = dict(fields)
    data["receipt_sha256"] = _canonical_receipt_sha256(_jsonable(data))
    return StepAcceptanceReceiptV1(**data)

def _internally_consistent(receipt: StepAcceptanceReceiptV1) -> bool:
    """Re-derive the verdict from the record fields (never trust the sealed flags)."""
    armijo_ok = (receipt.next_obj < receipt.current_obj if receipt.accepted
                 else receipt.next_obj == receipt.current_obj)
    return bool(receipt.accepted == (receipt.status != _REJECTED)
                and 0.0 <= receipt.alpha_accepted <= 1.0
                and (receipt.alpha_accepted > 0.0) == receipt.accepted and armijo_ok)

def verify_step_acceptance_receipt(receipt: StepAcceptanceReceiptV1) -> bool:
    """POST-02 verifier: recompute the canonical digest and verdict; True iff sealed."""
    _pre(isinstance(receipt, StepAcceptanceReceiptV1), "receipt must be a StepAcceptanceReceiptV1", type(receipt).__name__)
    payload = {f.name: getattr(receipt, f.name) for f in fields(receipt) if f.name != "receipt_sha256"}
    recomputed = _canonical_receipt_sha256(_jsonable(payload))
    return bool(hmac.compare_digest(recomputed, receipt.receipt_sha256)
                and receipt.receipt_sha256 != EMPTY_SHA256 and _internally_consistent(receipt))

def evaluate_tr_step_and_backtrack(
    *, tau_curr_nm: np.ndarray, step_nm: np.ndarray, envelope_nm: TorqueEnvelopeV1,
    reduction: ReductionOracleV1, trust_region: TrustRegionStateV1,
    provenance: ZtcfZvcfProvenanceV1, config: StepAcceptanceConfigV1,
) -> StepAcceptanceReceiptV1:
    """Decide one spline-torque trust-region step (AC-01..AC-05, Refs #14559).

    Accepts the full step when rho >= eta_accept with positive actual reduction,
    otherwise Armijo-backtracks along the envelope-clamped arc; rejections keep
    tau_next == tau_curr and shrink the radius to its floor.
    """
    for dto, kind in ((envelope_nm, TorqueEnvelopeV1), (reduction, ReductionOracleV1),
                      (trust_region, TrustRegionStateV1), (provenance, ZtcfZvcfProvenanceV1),
                      (config, StepAcceptanceConfigV1)):
        _pre(isinstance(dto, kind), f"expected a {kind.__name__}", type(dto).__name__)
    curr = _f64_1d("tau_curr_nm", tau_curr_nm)
    step = _f64_1d("step_nm", step_nm, size=curr.size)
    lo, hi = envelope_nm.tau_min_nm, envelope_nm.tau_max_nm
    radius, f_curr, pred = trust_region.radius, reduction.current_obj, reduction.predicted_reduction
    tau_full = np.clip(curr + step, lo, hi)
    tau_full.setflags(write=False)
    f_full = _f64_scalar("objective_fn result", reduction.objective_fn(tau_full), finite=False)
    # AC-05: rho -1.0 is the sealed sentinel for a non-finite candidate objective.
    rho = float((np.float64(f_curr) - np.float64(f_full)) / np.float64(pred)) if math.isfinite(f_full) else -1.0
    accept_full = math.isfinite(f_full) and f_curr - f_full > 0.0 and rho >= config.eta_accept
    if accept_full:
        floor_reached = False
        step_norm = float(np.linalg.norm(tau_full - curr))
        expand = rho > config.eta_expand and step_norm >= 0.9 * radius
        next_radius = min(config.expand_factor * radius, trust_region.max_radius) if expand else radius
        status, alpha, backtracks, tau_next, next_obj = "ACCEPTED_FULL", 1.0, 0, tau_full, f_full
    else:
        shrunk = config.shrink_factor * radius
        floor_reached = shrunk < trust_region.min_radius
        next_radius = max(shrunk, trust_region.min_radius)
        alpha, backtracks, tau_next, next_obj = _backtrack_along_arc(reduction, curr, step, lo, hi, config)
        status = "ACCEPTED_BACKTRACK" if alpha > 0.0 else _REJECTED
    accepted = alpha > 0.0
    _post(bool(np.all(tau_next >= lo)) and bool(np.all(tau_next <= hi)), "POST-01 tau_next outside envelope")
    if accepted:
        _post(math.isfinite(next_obj) and next_obj < f_curr, "POST-01 accepted step must reduce the objective", next_obj)
    return _seal_receipt({
        "accepted": accepted, "status": status, "rho": _norm0(rho),
        "alpha_accepted": _norm0(alpha), "backtracks_used": backtracks,
        "current_obj": _norm0(f_curr), "next_obj": _norm0(next_obj), "next_radius": _norm0(next_radius),
        "radius_floor_reached": floor_reached, "tau_next_nm": tau_next,
        "binding_constraints": _binding_constraints(tau_next, lo, hi, config.binding_tol_nm),
        "seed": config.seed, "ztcf_id": provenance.ztcf_id, "zvcf_id": provenance.zvcf_id,
    })
