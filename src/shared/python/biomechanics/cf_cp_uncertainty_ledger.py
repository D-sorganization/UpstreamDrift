"""Uncertainty propagation, inverse-dynamics work ledger, and attrition audit.

Decoupled WP-2 helpers for CF/CP release-regime investigations (#16012, #16010).
All trajectory inputs are raw NumPy arrays with zero dependency on cohort modules.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt

FloatArray: TypeAlias = npt.NDArray[np.float64]
_EPS = 1e-9
_MIN_DRAWS = 10


def _validate_finite(name: str, value: float, *, positive: bool = False) -> float:
    """Validate that a numeric parameter is finite and satisfies lower bound."""
    bad = isinstance(value, bool) or not np.isfinite(value)
    if bad or (value <= 0.0 if positive else value < 0.0):
        raise ValueError(f"{name} must be finite and {'>' if positive else '>='} 0")
    return float(value)


def _validate_time_axis(times_s: Any, min_samples: int) -> FloatArray:
    """Validate a strictly increasing 1-D finite timestamp array."""
    times = np.asarray(times_s, dtype=float)
    if times.ndim != 1 or times.size < min_samples or not np.all(np.isfinite(times)):
        raise ValueError(f"times_s must be 1-D finite with >= {min_samples} samples")
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("times_s must be strictly increasing")
    return times


def _validate_array(name: str, values: Any, shape: tuple[int, ...]) -> FloatArray:
    """Validate a finite NumPy array against an expected shape."""
    arr = np.asarray(values, dtype=float)
    if arr.shape != shape or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite with shape {shape}")
    return arr


@dataclass(frozen=True)
class UncertaintyNoiseConfig:
    """Configuration for Monte Carlo uncertainty propagation."""

    so3_sigma_rad: float = 0.0
    calibration_scale_sigma: float = 0.0
    timing_skew_sigma_s: float = 0.0
    hub_position_sigma_m: float = 0.0
    n_draws: int = 100
    seed: int = 0

    def __post_init__(self) -> None:
        """Validate noise magnitudes, draw count, and RNG seed."""
        for attr in (
            "so3_sigma_rad",
            "calibration_scale_sigma",
            "timing_skew_sigma_s",
            "hub_position_sigma_m",
        ):
            object.__setattr__(self, attr, _validate_finite(attr, getattr(self, attr)))
        for attr, lo in (("n_draws", _MIN_DRAWS), ("seed", 0)):
            val = getattr(self, attr)
            if isinstance(val, bool) or not isinstance(val, int) or val < lo:
                raise ValueError(f"{attr} must be an integer >= {lo}")


@dataclass(frozen=True)
class ObservableUncertaintySummary:
    """Empirical summary statistics for one propagated scalar observable."""

    mean: float
    std: float
    ci_low_95: float
    ci_high_95: float
    n_valid_draws: int


@dataclass(frozen=True)
class PropagatedUncertaintyReport:
    """Propagated uncertainty summaries for CF/CP kinematic observables."""

    kappa_h: ObservableUncertaintySummary
    psi_hub: ObservableUncertaintySummary
    shaft_rate: ObservableUncertaintySummary
    hub_rate: ObservableUncertaintySummary


def _rodrigues_matrix(rotvec: FloatArray) -> FloatArray:
    """Convert an axis-angle rotation vector (3,) to an SO(3) matrix."""
    theta = float(np.linalg.norm(rotvec))
    if theta < 1e-15:
        return np.eye(3, dtype=float)
    kx, ky, kz = (float(x) for x in rotvec / theta)
    skew = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=float)
    eye = np.eye(3, dtype=float)
    return eye + np.sin(theta) * skew + (1.0 - np.cos(theta)) * (skew @ skew)


def _interpolate_series(t: FloatArray, series: FloatArray, skew: float) -> FloatArray:
    """Resample a (N, 3) series at clamped time-shifted timestamps."""
    q = np.clip(t + skew, t[0], t[-1])
    return np.column_stack([np.interp(q, t, series[:, c]) for c in range(3)])


def _compute_swing_observables(
    times_s: FloatArray, hub_pos_m: FloatArray, head_pos_m: FloatArray
) -> tuple[float, float, float, float] | None:
    """Compute SO(3)-invariant (kappa_h, psi_hub, shaft_rate, hub_rate) means."""
    vel_hub = np.gradient(hub_pos_m, times_s, axis=0)
    acc_hub = np.gradient(vel_hub, times_s, axis=0)
    speed_hub = np.linalg.norm(vel_hub, axis=1)
    shaft_vec = head_pos_m - hub_pos_m
    shaft_len = np.linalg.norm(shaft_vec, axis=1)
    valid = (speed_hub > _EPS) & (shaft_len > _EPS)
    if times_s.size >= 5:
        interior = np.zeros_like(valid)
        interior[1:-1] = True
        if np.any(valid & interior):
            valid = valid & interior
    if not np.any(valid):
        return None
    shaft_dir = np.zeros_like(shaft_vec)
    shaft_ok = shaft_len > _EPS
    shaft_dir[shaft_ok] = shaft_vec[shaft_ok] / shaft_len[shaft_ok, None]
    shaft_dot = np.gradient(shaft_dir, times_s, axis=0)
    cross_norm = np.linalg.norm(np.cross(vel_hub[valid], acc_hub[valid]), axis=1)
    speeds = speed_hub[valid]
    kappa_h = float(np.mean(cross_norm / (speeds**3)))
    hub_rate = float(np.mean(cross_norm / (speeds**2)))
    shaft_rate = float(np.mean(np.linalg.norm(shaft_dot[valid], axis=1)))
    cos_psi = np.clip(
        np.sum((vel_hub[valid] / speeds[:, None]) * shaft_dir[valid], axis=1), -1.0, 1.0
    )
    psi_hub = float(np.mean(np.arccos(cos_psi)))
    vals = (kappa_h, psi_hub, shaft_rate, hub_rate)
    return vals if all(np.isfinite(v) for v in vals) else None


def _summarize_samples(samples: list[float]) -> ObservableUncertaintySummary:
    """Build an ObservableUncertaintySummary from valid Monte Carlo draws."""
    arr = np.asarray(samples, dtype=float)
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
    return ObservableUncertaintySummary(float(np.mean(arr)), std, lo, hi, int(arr.size))


def _perturb_draw(
    t: FloatArray,
    hub: FloatArray,
    head: FloatArray,
    cfg: UncertaintyNoiseConfig,
    rng: np.random.Generator,
) -> tuple[FloatArray, FloatArray] | None:
    """Apply one Monte Carlo perturbation draw to hub and head trajectories."""
    s_sig = cfg.calibration_scale_sigma
    scale = 1.0 + (float(rng.normal(0.0, s_sig)) if s_sig > 0.0 else 0.0)
    if scale <= 1e-6:
        return None
    hub_d, head_d = hub * scale, head * scale
    if cfg.so3_sigma_rad > 0.0:
        rot = _rodrigues_matrix(rng.normal(0.0, cfg.so3_sigma_rad, size=3))
        hub_d, head_d = hub_d @ rot.T, head_d @ rot.T
    if cfg.timing_skew_sigma_s > 0.0:
        dt_sig = cfg.timing_skew_sigma_s
        hub_d = _interpolate_series(t, hub_d, float(rng.normal(0.0, dt_sig)))
        head_d = _interpolate_series(t, head_d, float(rng.normal(0.0, dt_sig)))
    if cfg.hub_position_sigma_m > 0.0:
        hub_d = hub_d + rng.normal(0.0, cfg.hub_position_sigma_m, size=hub_d.shape)
    return hub_d, head_d


def propagate_observable_uncertainty(
    times_s: Any, hub_pos_m: Any, head_pos_m: Any, config: UncertaintyNoiseConfig
) -> PropagatedUncertaintyReport:
    """Propagate sensor and calibration noise through SO(3)-invariant observables."""
    times = _validate_time_axis(times_s, min_samples=3)
    hub = _validate_array("hub_pos_m", hub_pos_m, (times.size, 3))
    head = _validate_array("head_pos_m", head_pos_m, (times.size, 3))
    if _compute_swing_observables(times, hub, head) is None:
        raise ValueError("Trajectory geometry is degenerate (zero speed or shaft)")
    rng = np.random.default_rng(config.seed)
    buckets: list[list[float]] = [[], [], [], []]
    for _ in range(config.n_draws):
        perturbed = _perturb_draw(times, hub, head, config, rng)
        if perturbed is None:
            continue
        obs = _compute_swing_observables(times, perturbed[0], perturbed[1])
        if obs is not None:
            for idx, value in enumerate(obs):
                buckets[idx].append(value)
    if not buckets[0]:
        raise ValueError("No valid Monte Carlo draws remained after perturbation")
    return PropagatedUncertaintyReport(*(_summarize_samples(b) for b in buckets))


@dataclass(frozen=True)
class InverseDynamicsWorkAudit:
    """Work-ledger closure audit for hub and wrist inverse-dynamics powers."""

    w_hub_j: float
    w_wrist_j: float
    delta_kinetic_energy_j: float
    power_balance_residual_j: float
    denominator_j: float
    work_share_hub: float | None
    status: str
    ztcf_3d_status: str = "unavailable"

    def __post_init__(self) -> None:
        """Enforce ledger invariants and forbid fabricating 3-D ZTCF status."""
        if self.ztcf_3d_status != "unavailable":
            raise ValueError("ztcf_3d_status must remain 'unavailable'")
        if self.status not in ("resolved", "below_resolution_floor"):
            raise ValueError(f"Unsupported audit status: {self.status!r}")
        if self.status == "below_resolution_floor" and self.work_share_hub is not None:
            raise ValueError("work_share_hub must be None below resolution floor")
        if self.status == "resolved" and (
            self.work_share_hub is None or not (-1.0 <= self.work_share_hub <= 1.0)
        ):
            raise ValueError("resolved work_share_hub must lie in [-1.0, 1.0]")


def audit_inverse_dynamics_work_ledger(
    times_s: Any,
    power_hub_w: Any,
    power_wrist_w: Any,
    kinetic_energy_j: Any,
    *,
    work_floor_j: float = 1.0,
) -> InverseDynamicsWorkAudit:
    """Integrate hub/wrist powers and audit kinetic-energy work closure."""
    floor = _validate_finite("work_floor_j", work_floor_j, positive=True)
    times = _validate_time_axis(times_s, min_samples=2)
    p_hub = _validate_array("power_hub_w", power_hub_w, (times.size,))
    p_wrist = _validate_array("power_wrist_w", power_wrist_w, (times.size,))
    ke = _validate_array("kinetic_energy_j", kinetic_energy_j, (times.size,))
    dt = np.diff(times)
    wh = float(np.sum(0.5 * (p_hub[:-1] + p_hub[1:]) * dt))
    ww = float(np.sum(0.5 * (p_wrist[:-1] + p_wrist[1:]) * dt))
    dke = float(ke[-1] - ke[0])
    res, denom = float(abs((wh + ww) - dke)), float(abs(wh) + abs(ww))
    below = denom < floor
    status = "below_resolution_floor" if below else "resolved"
    share = None if below else float(np.clip(wh / denom, -1.0, 1.0))
    return InverseDynamicsWorkAudit(
        wh, ww, dke, res, denom, share, status, "unavailable"
    )


@dataclass(frozen=True)
class TrialOutcomeRecord:
    """Single trial outcome record for FAILED attrition auditing."""

    trial_id: str
    golfer_id: str
    passed: bool
    failure_reason: str | None = None

    def __post_init__(self) -> None:
        """Validate identifier strings and failure_reason formatting."""
        for attr in ("trial_id", "golfer_id"):
            if not getattr(self, attr).strip():
                raise ValueError(f"{attr} must be a non-empty string")
        if not isinstance(self.passed, bool):
            raise ValueError("passed must be a bool")
        if self.failure_reason is not None and not self.failure_reason.strip():
            raise ValueError("failure_reason must be non-empty when provided")


@dataclass(frozen=True)
class FailedAttritionReport:
    """Cohort-level FAILED trial attrition breakdown and golfer imbalance."""

    total_trials: int
    passed_trials: int
    failed_trials: int
    attrition_rate: float
    reason_counts: Mapping[str, int] = field(
        default_factory=lambda: MappingProxyType({})
    )
    per_golfer_attrition: Mapping[str, float] = field(
        default_factory=lambda: MappingProxyType({})
    )
    max_golfer_imbalance: float = 0.0

    def __post_init__(self) -> None:
        """Freeze mapping fields into read-only MappingProxyType instances."""
        for attr in ("reason_counts", "per_golfer_attrition"):
            object.__setattr__(self, attr, MappingProxyType(dict(getattr(self, attr))))


def audit_failed_attrition(
    outcomes: Sequence[TrialOutcomeRecord],
) -> FailedAttritionReport:
    """Audit failed-trial attrition rates and per-golfer imbalance."""
    if not outcomes:
        raise ValueError("outcomes must not be empty")
    reasons: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    passed_count = 0
    for rec in outcomes:
        if rec.passed and rec.failure_reason is not None:
            raise ValueError(
                f"Passed trial {rec.trial_id!r} cannot specify failure_reason"
            )
        totals[rec.golfer_id] += 1
        if rec.passed:
            passed_count += 1
        else:
            failures[rec.golfer_id] += 1
            reasons[rec.failure_reason or "unspecified"] += 1
    n, ok = len(outcomes), passed_count
    bad = n - ok
    per_g = {g: failures[g] / cnt for g, cnt in sorted(totals.items())}
    rates = list(per_g.values())
    imb = float(max(rates) - min(rates)) if rates else 0.0
    return FailedAttritionReport(
        n, ok, bad, bad / n, dict(sorted(reasons.items())), per_g, imb
    )
