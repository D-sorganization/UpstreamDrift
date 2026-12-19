"""Trust-region target-deviation and constraint ledger for matched-swing optimization."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.shared.python.contracts import ContractViolationError, ensure, require

EMPTY_SHA256: str = hashlib.sha256(b"").hexdigest()
_MAX_SEED: int = 2**63 - 1
_CANONICAL_FRAME_ID: str = "z_up_rh"


class TargetDeviationContractError(ContractViolationError, ValueError):
    """Domain contract violation for target-deviation ledger evaluation."""

    def __init__(self, message: str, condition_type: str = "TargetDeviation") -> None:
        super().__init__(condition_type=condition_type, message=message)


def _require(condition: bool, message: str) -> None:
    """Enforce precondition identically under normal execution and python -O."""
    if not condition:
        raise TargetDeviationContractError(message)
    require(condition, message)


def _ensure(condition: bool, message: str) -> None:
    """Enforce postcondition identically under normal execution and python -O."""
    if not condition:
        raise TargetDeviationContractError(message)
    ensure(condition, message)


def _norm_f64(value: float) -> float:
    """Normalize -0.0 to +0.0 for deterministic IEEE-754 serialization."""
    return 0.0 if value == 0.0 else value


def _set_fields(obj: object, **fields: Any) -> None:
    """Assign validated attributes on a frozen dataclass during __post_init__."""
    for key, value in fields.items():
        object.__setattr__(obj, key, value)


def _require_f64_scalar(
    val: object,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    lo_inc: bool = True,
) -> float:
    """Validate and convert a scalar to finite float64 before numeric coercion."""
    if isinstance(val, (bool, np.bool_)):
        raise TargetDeviationContractError(f"{name} must not be bool, got {val!r}")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise TargetDeviationContractError(
            f"{name} must be real numeric, got {type(val).__name__}"
        )
    fval = float(val)
    if not math.isfinite(fval):
        raise TargetDeviationContractError(f"{name} must be finite, got {val!r}")
    if lo is not None and not (fval >= lo if lo_inc else fval > lo):
        raise TargetDeviationContractError(f"{name} violates lower bound {lo}: {fval}")
    if hi is not None and not (fval <= hi):
        raise TargetDeviationContractError(f"{name} violates upper bound {hi}: {fval}")
    return _norm_f64(fval)


def _require_f64_1d(arr: object, name: str) -> np.ndarray:
    """Validate and return a read-only 1-D float64 copy of a numeric vector."""
    if isinstance(arr, (bool, np.bool_, str, bytes, bytearray)) or arr is None:
        raise TargetDeviationContractError(f"{name} must be 1-D numeric sequence")
    if isinstance(arr, np.ndarray):
        if arr.dtype == np.bool_ or arr.dtype == object:
            raise TargetDeviationContractError(
                f"{name} must not have dtype {arr.dtype}"
            )
        if not np.issubdtype(arr.dtype, np.number) or np.issubdtype(
            arr.dtype, np.complexfloating
        ):
            raise TargetDeviationContractError(
                f"{name} must have real numeric dtype, got {arr.dtype}"
            )
    else:
        try:
            items = list(arr)  # type: ignore[call-overload]
        except TypeError as exc:
            raise TargetDeviationContractError(
                f"{name} must be 1-D numeric sequence"
            ) from exc
        for item in items:
            _require_f64_scalar(item, f"{name}[]")

    vec = np.array(arr, dtype=np.float64, copy=True)
    _require(vec.ndim == 1, f"{name} must be 1-D, got ndim={vec.ndim}")
    _require(vec.size >= 1, f"{name} must be non-empty")
    _require(bool(np.all(np.isfinite(vec))), f"{name} must contain only finite values")
    vec[vec == 0.0] = 0.0
    vec.flags.writeable = False
    return vec


def _classify_active_bounds(
    tau_opt: np.ndarray, bounds: TorqueBoundSpec
) -> tuple[tuple[str, int], ...]:
    """Classify coordinates at or within tolerance of box bounds."""
    active: list[tuple[str, int]] = []
    atol = bounds.bound_atol_nm
    for idx in range(tau_opt.size):
        val = float(tau_opt[idx])
        if val <= float(bounds.tau_min_nm[idx]) + atol:
            active.append(("lower", idx))
        if val >= float(bounds.tau_max_nm[idx]) - atol:
            active.append(("upper", idx))
    return tuple(active)


def _canonical_ledger_sha256(payload: dict[str, Any]) -> str:
    """Compute canonical RFC-8259 UTF-8 JSON SHA-256 digest."""
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class DeliveryState:
    """Clubhead delivery state in degrees and m/s."""

    face_deg: float
    path_deg: float
    aoa_deg: float
    clubhead_speed_mps: float

    def __post_init__(self) -> None:
        _set_fields(
            self,
            face_deg=_require_f64_scalar(self.face_deg, "face_deg"),
            path_deg=_require_f64_scalar(self.path_deg, "path_deg"),
            aoa_deg=_require_f64_scalar(self.aoa_deg, "aoa_deg"),
            clubhead_speed_mps=_require_f64_scalar(
                self.clubhead_speed_mps, "clubhead_speed_mps", lo=0.0, lo_inc=False
            ),
        )


@dataclass(frozen=True, slots=True)
class TargetDeliverySpec:
    """Target delivery angles and non-widening acceptance tolerances."""

    face_deg: float
    path_deg: float
    aoa_deg: float
    face_atol_deg: float = 0.5
    path_atol_deg: float = 1.5
    aoa_atol_deg: float = 1.0
    speed_atol_mps: float = 0.5

    def __post_init__(self) -> None:
        _set_fields(
            self,
            face_deg=_require_f64_scalar(self.face_deg, "face_deg"),
            path_deg=_require_f64_scalar(self.path_deg, "path_deg"),
            aoa_deg=_require_f64_scalar(self.aoa_deg, "aoa_deg"),
            face_atol_deg=_require_f64_scalar(
                self.face_atol_deg, "face_atol_deg", lo=0.0, hi=0.5, lo_inc=False
            ),
            path_atol_deg=_require_f64_scalar(
                self.path_atol_deg, "path_atol_deg", lo=0.0, hi=1.5, lo_inc=False
            ),
            aoa_atol_deg=_require_f64_scalar(
                self.aoa_atol_deg, "aoa_atol_deg", lo=0.0, hi=1.0, lo_inc=False
            ),
            speed_atol_mps=_require_f64_scalar(
                self.speed_atol_mps, "speed_atol_mps", lo=0.0, hi=0.5, lo_inc=False
            ),
        )


@dataclass(frozen=True, slots=True)
class TorqueBoundSpec:
    """Box torque bounds and L2 trust-region radius specification."""

    tau_min_nm: np.ndarray
    tau_max_nm: np.ndarray
    trust_region_radius_nm: float
    bound_atol_nm: float = 1e-9

    def __post_init__(self) -> None:
        tau_min = _require_f64_1d(self.tau_min_nm, "tau_min_nm")
        tau_max = _require_f64_1d(self.tau_max_nm, "tau_max_nm")
        _require(
            tau_min.shape == tau_max.shape,
            f"Shape mismatch: {tau_min.shape} vs {tau_max.shape}",
        )
        _require(
            bool(np.all(tau_min < tau_max)), "tau_min_nm must be strictly < tau_max_nm"
        )
        _set_fields(
            self,
            tau_min_nm=tau_min,
            tau_max_nm=tau_max,
            trust_region_radius_nm=_require_f64_scalar(
                self.trust_region_radius_nm,
                "trust_region_radius_nm",
                lo=0.0,
                lo_inc=False,
            ),
            bound_atol_nm=_require_f64_scalar(
                self.bound_atol_nm, "bound_atol_nm", lo=0.0, lo_inc=True
            ),
        )


@dataclass(frozen=True, slots=True)
class TargetDeviationLedger:
    """Immutable cryptographic ledger of target errors and constraint status."""

    seed: int
    frame_id: str
    face_err_deg: float
    path_err_deg: float
    aoa_err_deg: float
    speed_delta_mps: float
    targets_met: bool
    deviation_l2_nm: float
    active_torque_bounds: tuple[tuple[str, int], ...]
    trust_region_active: bool
    ledger_sha256: str


def _ledger_payload(
    *,
    seed: int,
    frame_id: str,
    face_err_deg: float,
    path_err_deg: float,
    aoa_err_deg: float,
    speed_delta_mps: float,
    targets_met: bool,
    deviation_l2_nm: float,
    active_torque_bounds: tuple[tuple[str, int], ...],
    trust_region_active: bool,
) -> dict[str, Any]:
    """Build canonical JSON-serializable payload for SHA-256 hashing."""
    return {
        "active_torque_bounds": [[kind, idx] for kind, idx in active_torque_bounds],
        "aoa_err_deg": _norm_f64(aoa_err_deg),
        "deviation_l2_nm": _norm_f64(deviation_l2_nm),
        "face_err_deg": _norm_f64(face_err_deg),
        "frame_id": frame_id,
        "path_err_deg": _norm_f64(path_err_deg),
        "seed": seed,
        "speed_delta_mps": _norm_f64(speed_delta_mps),
        "targets_met": targets_met,
        "trust_region_active": trust_region_active,
    }


def verify_ledger_sha256(ledger: TargetDeviationLedger) -> bool:
    """Verify a TargetDeviationLedger's SHA-256 digest in constant time."""
    if not isinstance(ledger, TargetDeviationLedger):
        return False
    if len(ledger.ledger_sha256) != 64 or ledger.ledger_sha256 == EMPTY_SHA256:
        return False
    expected = _canonical_ledger_sha256(
        _ledger_payload(
            seed=ledger.seed,
            frame_id=ledger.frame_id,
            face_err_deg=ledger.face_err_deg,
            path_err_deg=ledger.path_err_deg,
            aoa_err_deg=ledger.aoa_err_deg,
            speed_delta_mps=ledger.speed_delta_mps,
            targets_met=ledger.targets_met,
            deviation_l2_nm=ledger.deviation_l2_nm,
            active_torque_bounds=ledger.active_torque_bounds,
            trust_region_active=ledger.trust_region_active,
        )
    )
    return hmac.compare_digest(ledger.ledger_sha256, expected)


def evaluate_target_deviation_ledger(
    matched: DeliveryState,
    candidate: DeliveryState,
    target: TargetDeliverySpec,
    tau_fit_nm: np.ndarray,
    tau_opt_nm: np.ndarray,
    bounds: TorqueBoundSpec,
    *,
    seed: int,
    frame_id: str = _CANONICAL_FRAME_ID,
) -> TargetDeviationLedger:
    """Evaluate delivery target errors, torque L2 deviation, and active constraints."""
    _require(isinstance(matched, DeliveryState), "matched must be DeliveryState")
    _require(isinstance(candidate, DeliveryState), "candidate must be DeliveryState")
    _require(
        isinstance(target, TargetDeliverySpec), "target must be TargetDeliverySpec"
    )
    _require(isinstance(bounds, TorqueBoundSpec), "bounds must be TorqueBoundSpec")
    _require(
        frame_id == _CANONICAL_FRAME_ID,
        f"frame_id must be {_CANONICAL_FRAME_ID!r}, got {frame_id!r}",
    )
    _require(
        isinstance(seed, int) and not isinstance(seed, bool) and 0 <= seed <= _MAX_SEED,
        f"seed must be a non-bool int in [0, {_MAX_SEED}], got {seed!r}",
    )

    tau_fit = _require_f64_1d(tau_fit_nm, "tau_fit_nm")
    tau_opt = _require_f64_1d(tau_opt_nm, "tau_opt_nm")
    _require(
        tau_fit.shape == bounds.tau_min_nm.shape
        and tau_opt.shape == bounds.tau_min_nm.shape,
        "Shape mismatch",
    )

    atol = bounds.bound_atol_nm
    _require(
        bool(np.all(tau_opt >= bounds.tau_min_nm - atol))
        and bool(np.all(tau_opt <= bounds.tau_max_nm + atol)),
        "tau_opt_nm violates torque box bounds beyond bound_atol_nm",
    )

    deviation_l2_nm = _norm_f64(float(np.linalg.norm(tau_opt - tau_fit, ord=2)))
    _require(
        deviation_l2_nm <= bounds.trust_region_radius_nm + atol,
        "tau_opt_nm violates trust_region_radius_nm beyond bound_atol_nm",
    )

    face_err_deg = _norm_f64(candidate.face_deg - target.face_deg)
    path_err_deg = _norm_f64(candidate.path_deg - target.path_deg)
    aoa_err_deg = _norm_f64(candidate.aoa_deg - target.aoa_deg)
    speed_delta_mps = _norm_f64(
        candidate.clubhead_speed_mps - matched.clubhead_speed_mps
    )
    targets_met = (
        abs(face_err_deg) <= target.face_atol_deg
        and abs(path_err_deg) <= target.path_atol_deg
        and abs(aoa_err_deg) <= target.aoa_atol_deg
        and abs(speed_delta_mps) <= target.speed_atol_mps
    )
    active_torque_bounds = _classify_active_bounds(tau_opt, bounds)
    trust_region_active = bool(deviation_l2_nm >= bounds.trust_region_radius_nm - atol)
    digest = _canonical_ledger_sha256(
        _ledger_payload(
            seed=seed,
            frame_id=frame_id,
            face_err_deg=face_err_deg,
            path_err_deg=path_err_deg,
            aoa_err_deg=aoa_err_deg,
            speed_delta_mps=speed_delta_mps,
            targets_met=targets_met,
            deviation_l2_nm=deviation_l2_nm,
            active_torque_bounds=active_torque_bounds,
            trust_region_active=trust_region_active,
        )
    )
    ledger = TargetDeviationLedger(
        seed=seed,
        frame_id=frame_id,
        face_err_deg=face_err_deg,
        path_err_deg=path_err_deg,
        aoa_err_deg=aoa_err_deg,
        speed_delta_mps=speed_delta_mps,
        targets_met=targets_met,
        deviation_l2_nm=deviation_l2_nm,
        active_torque_bounds=active_torque_bounds,
        trust_region_active=trust_region_active,
        ledger_sha256=digest,
    )
    _ensure(ledger.deviation_l2_nm >= 0.0, "deviation_l2_nm must be non-negative")
    _ensure(
        ledger.ledger_sha256 != EMPTY_SHA256 and verify_ledger_sha256(ledger),
        "SHA-256 verification failed",
    )
    return ledger
