"""Wiffle/ProV1 pre-impact equivalence and impact badge gate (#15787, slice 5).

Pre-impact thresholds are identical for every ball type and may only be
tightened. The impact-impulse audit checks clubhead momentum consistency, an
impulse-magnitude interval and translational passivity in ``z_up_rh`` SI units.
The provenance badge is derived from replay outcomes, never trusted from a claim.

Preconditions raise ``TypeError``/``ValueError`` explicitly so they stay active
under ``python -O``; ``ensure`` documents postconditions.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from src.shared.python.contracts import ensure

FRAME_ID = "z_up_rh"
ENERGY_EPS_J = 1e-12
VALID_BALL_TYPES = frozenset({"Wiffle", "ProV1"})
BADGE_FULL = "full-swing-replayed"
BADGE_PRE = "pre-impact-replayed"
BADGE_KINEMATIC = "kinematic-only"
VALID_BADGES = frozenset({BADGE_FULL, BADGE_PRE, BADGE_KINEMATIC})
CANONICAL_PRE_IMPACT_LIMITS: Mapping[str, float] = MappingProxyType(
    {
        "pos_rmse_max_m": 0.005,
        "rot_rmse_max_rad": 0.015,
        "speed_err_max_mps": 0.5,
        "grip_closure_max_m": 0.005,
    }
)
# (metric attribute, limit key, failed-gate code) in report order.
_PRE_IMPACT_GATES = (
    ("pos_rmse_m", "pos_rmse_max_m", "PRE_POS_RMSE"),
    ("rot_rmse_rad", "rot_rmse_max_rad", "PRE_ROT_RMSE"),
    ("speed_err_mps", "speed_err_max_mps", "PRE_SPEED_ERR"),
    ("grip_closure_m", "grip_closure_max_m", "PRE_GRIP_CLOSURE"),
)


class ImpactBadgeGateError(ValueError):
    """Base error for the slice-5 impact badge gate."""


class PreImpactThresholdRelaxationError(ImpactBadgeGateError):
    """A pre-impact limit override would widen or invent a threshold."""


class ProvenanceBadgeContractError(ImpactBadgeGateError):
    """A claimed badge is unknown or disagrees with derived eligibility."""


def _require_finite_float(
    value: Any, name: str, *, minimum: float | None = None
) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and out < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return out + 0.0  # normalize -0.0 to 0.0


def _require_vec3_f64(value: Any, name: str) -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be a numeric array, got dtype {raw.dtype}")
    if raw.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {raw.shape}")
    arr = np.array(raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    arr.setflags(write=False)
    return arr


def _require_flag(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool")
    return bool(value)


def _require_choice(value: Any, name: str, allowed: frozenset[str]) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{name} must be one of {sorted(allowed)}, got {value!r}")
    return value


def _set(obj: object, name: str, value: Any) -> None:
    object.__setattr__(obj, name, value)


@dataclass(frozen=True, slots=True)
class PreImpactMetrics:
    """Pre-impact replay residuals for one trial (SI, ``z_up_rh``)."""

    ball_type: str
    frame_id: str
    pos_rmse_m: float
    rot_rmse_rad: float
    speed_err_mps: float
    grip_closure_m: float

    def __post_init__(self) -> None:
        _require_choice(self.ball_type, "ball_type", VALID_BALL_TYPES)
        _require_choice(self.frame_id, "frame_id", frozenset({FRAME_ID}))
        for attr, _limit, _code in _PRE_IMPACT_GATES:
            _set(
                self,
                attr,
                _require_finite_float(getattr(self, attr), attr, minimum=0.0),
            )


@dataclass(frozen=True, slots=True)
class PreImpactEquivalenceResult:
    ball_type: str
    passed: bool
    failed_gates: tuple[str, ...]
    applied_limits: Mapping[str, float]


def _resolve_limits(override: Mapping[str, Any] | None) -> Mapping[str, float]:
    limits = dict(CANONICAL_PRE_IMPACT_LIMITS)
    for key, raw in (override or {}).items():
        if key not in CANONICAL_PRE_IMPACT_LIMITS:
            raise PreImpactThresholdRelaxationError(f"unknown pre-impact limit {key!r}")
        value = _require_finite_float(raw, key)
        if not 0.0 <= value <= CANONICAL_PRE_IMPACT_LIMITS[key]:
            raise PreImpactThresholdRelaxationError(
                f"{key}={value} widens canonical {CANONICAL_PRE_IMPACT_LIMITS[key]}"
            )
        limits[key] = value
    return MappingProxyType(limits)


def evaluate_pre_impact_equivalence(
    metrics: PreImpactMetrics,
    limits_override: Mapping[str, Any] | None = None,
) -> PreImpactEquivalenceResult:
    """Gate pre-impact residuals with ball-type-independent limits.

    Postcondition: ``passed`` iff ``failed_gates == ()``; limits never depend on
    ``ball_type`` and may only be tightened by ``limits_override``.
    """
    if not isinstance(metrics, PreImpactMetrics):
        raise TypeError("metrics must be PreImpactMetrics")
    limits = _resolve_limits(limits_override)
    failed = tuple(
        code
        for attr, key, code in _PRE_IMPACT_GATES
        if getattr(metrics, attr) > limits[key]
    )
    result = PreImpactEquivalenceResult(metrics.ball_type, not failed, failed, limits)
    ensure(result.passed == (failed == ()), "passed must mirror failed_gates")
    return result


@dataclass(frozen=True, slots=True)
class ImpactImpulseBounds:
    """Admissible ``||J_cand||`` interval and momentum-consistency tolerance (N*s)."""

    j_min_ns: float
    j_max_ns: float
    consistency_tol_ns: float = 1e-6

    def __post_init__(self) -> None:
        j_min = _require_finite_float(self.j_min_ns, "j_min_ns", minimum=0.0)
        j_max = _require_finite_float(self.j_max_ns, "j_max_ns", minimum=0.0)
        tol = _require_finite_float(self.consistency_tol_ns, "consistency_tol_ns")
        if j_min > j_max:
            raise ValueError("j_min_ns must be <= j_max_ns")
        if tol <= 0.0:
            raise ValueError("consistency_tol_ns must be > 0")
        _set(self, "j_min_ns", j_min)
        _set(self, "j_max_ns", j_max)
        _set(self, "consistency_tol_ns", tol)


@dataclass(frozen=True, slots=True)
class ImpactImpulseSample:
    """Clubhead velocities across impact and a candidate impulse (``z_up_rh``)."""

    frame_id: str
    ball_type: str
    club_mass_kg: float
    v_club_pre_mps: np.ndarray
    v_club_post_mps: np.ndarray
    impulse_cand_ns: np.ndarray

    def __post_init__(self) -> None:
        _require_choice(self.frame_id, "frame_id", frozenset({FRAME_ID}))
        _require_choice(self.ball_type, "ball_type", VALID_BALL_TYPES)
        mass = _require_finite_float(self.club_mass_kg, "club_mass_kg")
        if mass <= 0.0:
            raise ValueError("club_mass_kg must be > 0")
        _set(self, "club_mass_kg", mass)
        for attr in ("v_club_pre_mps", "v_club_post_mps", "impulse_cand_ns"):
            _set(self, attr, _require_vec3_f64(getattr(self, attr), attr))


@dataclass(frozen=True, slots=True)
class ImpactImpulseReport:
    passed: bool
    failed_gates: tuple[str, ...]
    impulse_norm_ns: float
    momentum_residual_ns: float
    delta_ke_club_j: float
    impulse_work_j: float


def audit_impact_impulse_interval(
    sample: ImpactImpulseSample, bounds: ImpactImpulseBounds
) -> ImpactImpulseReport:
    """Audit ``J_cand`` against ``J_meas = m (v+ - v-)``, its interval and passivity.

    Postcondition: ``passed`` iff residual <= tol, ``j_min <= ||J|| <= j_max``,
    ``dT_club <= ENERGY_EPS_J`` and ``W_imp <= ENERGY_EPS_J``.
    """
    if not isinstance(sample, ImpactImpulseSample):
        raise TypeError("sample must be ImpactImpulseSample")
    if not isinstance(bounds, ImpactImpulseBounds):
        raise TypeError("bounds must be ImpactImpulseBounds")
    mass, v_pre, v_post = (
        sample.club_mass_kg,
        sample.v_club_pre_mps,
        sample.v_club_post_mps,
    )
    j_cand = sample.impulse_cand_ns
    residual = float(np.linalg.norm(j_cand - mass * (v_post - v_pre)))
    norm = float(np.linalg.norm(j_cand))
    delta_ke = 0.5 * mass * (float(v_post @ v_post) - float(v_pre @ v_pre))
    work = float(j_cand @ (0.5 * (v_pre + v_post)))
    failed: list[str] = []
    if residual > bounds.consistency_tol_ns:
        failed.append("IMPULSE_MOMENTUM_MISMATCH")
    if not bounds.j_min_ns <= norm <= bounds.j_max_ns:
        failed.append("IMPULSE_OUT_OF_INTERVAL")
    if delta_ke > ENERGY_EPS_J or work > ENERGY_EPS_J:
        failed.append("IMPACT_ENERGY_GAIN")
    report = ImpactImpulseReport(
        not failed, tuple(failed), norm, residual, delta_ke, work
    )
    ensure(
        report.passed == (report.failed_gates == ()), "passed must mirror failed_gates"
    )
    return report


@dataclass(frozen=True, slots=True)
class ReplayBadgeInput:
    """Replay outcomes and event times used to derive the provenance badge."""

    t_address_s: float
    t_impact_s: float
    t_finish_s: float
    pre_impact_passed: bool
    post_impact_passed: bool
    pre_drift_m: float
    post_drift_m: float
    pre_drift_budget_m: float
    post_drift_budget_m: float
    claimed_badge: str | None = None

    def __post_init__(self) -> None:
        for attr in ("t_address_s", "t_impact_s", "t_finish_s"):
            _set(self, attr, _require_finite_float(getattr(self, attr), attr))
        if not self.t_address_s < self.t_impact_s < self.t_finish_s:
            raise ValueError("require t_address_s < t_impact_s < t_finish_s")
        for attr in (
            "pre_drift_m",
            "post_drift_m",
            "pre_drift_budget_m",
            "post_drift_budget_m",
        ):
            _set(
                self,
                attr,
                _require_finite_float(getattr(self, attr), attr, minimum=0.0),
            )
        for attr in ("pre_impact_passed", "post_impact_passed"):
            _set(self, attr, _require_flag(getattr(self, attr), attr))
        if self.claimed_badge is not None and self.claimed_badge not in VALID_BADGES:
            raise ProvenanceBadgeContractError(f"unknown badge {self.claimed_badge!r}")


@dataclass(frozen=True, slots=True)
class ProvenanceBadgeReceipt:
    provenance_badge: str
    replayed_interval_s: tuple[float, float]
    receipt_sha256: str


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _derive_badge(inp: ReplayBadgeInput) -> tuple[str, tuple[float, float]]:
    pre_ok = inp.pre_impact_passed and inp.pre_drift_m <= inp.pre_drift_budget_m
    post_ok = inp.post_impact_passed and inp.post_drift_m <= inp.post_drift_budget_m
    if pre_ok and post_ok:
        return BADGE_FULL, (inp.t_address_s, inp.t_finish_s)
    if pre_ok:
        return BADGE_PRE, (inp.t_address_s, inp.t_impact_s)
    return BADGE_KINEMATIC, (inp.t_address_s, inp.t_address_s)


def emit_interval_provenance_badge(inp: ReplayBadgeInput) -> ProvenanceBadgeReceipt:
    """Derive exactly one badge with its replayed interval and a canonical receipt.

    Raises ``ProvenanceBadgeContractError`` when ``claimed_badge`` disagrees.
    Postcondition: ``receipt_sha256`` is 64 lowercase hex chars and deterministic.
    """
    if not isinstance(inp, ReplayBadgeInput):
        raise TypeError("inp must be ReplayBadgeInput")
    badge, interval = _derive_badge(inp)
    if inp.claimed_badge is not None and inp.claimed_badge != badge:
        raise ProvenanceBadgeContractError(
            f"claimed {inp.claimed_badge!r} but replay evidence supports {badge!r}"
        )
    payload = {name: getattr(inp, name) for name in ReplayBadgeInput.__slots__}
    payload.update(provenance_badge=badge, replayed_interval_s=list(interval))
    digest = _canonical_sha256(payload)
    ensure(len(digest) == 64 and digest == digest.lower(), "receipt must be sha256 hex")
    return ProvenanceBadgeReceipt(badge, interval, digest)
