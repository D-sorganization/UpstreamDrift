"""Uncertainty propagation, inverse-dynamics work ledger, and attrition audit.

Decoupled WP-2 helpers for CF/CP release-regime investigations (#16012, #16010).
All trajectory inputs are raw NumPy arrays with zero dependency on cohort modules.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Any, Final, TypeAlias

import numpy as np
import numpy.typing as npt

FloatArray: TypeAlias = npt.NDArray[np.float64]
_MIN_DRAWS = 10
#: Mirrors ``cf_cp_cohort.HUB_SPEED_FLOOR_MPS`` at #16028 branch head
#: 4bcd8cfa39. WP-1 owns the swing-geometry contract; this module mirrors its
#: arithmetic instead of forking it (#16029 review, finding 4: the old
#: ``_EPS = 1e-9`` + default ``edge_order=1`` + interior mask made kappa_h
#: measurably two numbers across the wave, rel 9.9e-3 on one fixture).
#: Replace with an import from the shared module once #16028 lands on main.
_HUB_SPEED_FLOOR_MPS = 1e-8

#: Decision budgets for the CF/CP release regime (#16012). Preregistered so a
#: caller cannot shop a threshold after seeing the residual, following the
#: refusal convention in ``optimization/admission.py::PREREGISTERED_TOLERANCES``.
PREREGISTERED_CF_CP_TOLERANCES: Final[Mapping[str, float]] = MappingProxyType(
    {
        # |residual| / (|W_hub| + |W_wrist|) above which the ledger does not close.
        "closure_relative_residual": 0.02,
        # Total |work| below which the share is not resolvable at all.
        "work_floor_j": 1.0,
        # Monte Carlo draws that may be discarded before the report is untrustworthy.
        "max_draw_loss_fraction": 0.25,
        "max_attrition_rate": 0.15,
        "max_golfer_imbalance": 0.3,
    }
)
_ATTRITION_QUALIFIED = "qualified"
_ATTRITION_BUDGET_STATUS = "attrition_exceeds_budget"
_ATTRITION_IMBALANCE_STATUS = "golfer_imbalance_exceeds_budget"
_WORK_STATUSES = ("resolved", "below_resolution_floor", "closure_violation")
_CLOSURE_BUDGET = PREREGISTERED_CF_CP_TOLERANCES["closure_relative_residual"]
_WORK_FLOOR_J = PREREGISTERED_CF_CP_TOLERANCES["work_floor_j"]

#: Slack allowed when re-deriving a declared summary from the record's own
#: primitives. Fabricated summaries miss by orders of magnitude, while the
#: shipped builders accumulate in float64, so this only ever catches a lie.
_DERIVATION_RTOL: Final[float] = 1e-9
_DERIVATION_ATOL: Final[float] = 1e-12


def _finite(name: str, value: float) -> float:
    """Return ``value`` as a float, refusing non-numbers and non-finite numbers."""
    if isinstance(value, bool | str | bytes):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a real number") from exc
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _require_derived(name: str, declared: float, derived: float) -> float:
    """Refuse a declared summary that disagrees with the value it summarises.

    Postcondition: the result equals ``derived``. A verdict computed from a
    caller-supplied summary instead of this value can be laundered by the caller.
    """
    value = _finite(name, declared)
    if not np.isclose(value, derived, rtol=_DERIVATION_RTOL, atol=_DERIVATION_ATOL):
        raise ValueError(
            f"{name} must equal the value derived from this record's own fields "
            f"({derived!r}), got {value!r}"
        )
    return value


def _registered(name: str, value: float, *, positive: bool = True) -> float:
    """Return the preregistered budget, refusing a deviating caller override."""
    expected = PREREGISTERED_CF_CP_TOLERANCES[name]
    checked = _validate_finite(name, value, positive=positive)
    if not np.isclose(checked, expected, rtol=0.0, atol=1e-12):
        raise ValueError(
            f"{name} must stay at the preregistered value {expected}, got {checked}"
        )
    return float(expected)


def _validate_finite(name: str, value: float, *, positive: bool = False) -> float:
    """Validate that a numeric parameter is finite and satisfies lower bound.

    Coerces through ``_finite`` so a non-number is refused with ``ValueError``
    like every other boundary in this module; handing the raw value to
    ``np.isfinite`` let a string or ``None`` escape as a numpy ``TypeError``.
    """
    number = _finite(name, value)
    below = number <= 0.0 if positive else number < 0.0
    if below:
        raise ValueError(f"{name} must be finite and {'>' if positive else '>='} 0")
    return number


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
    """Empirical summary of one propagated observable over Monte Carlo draws."""

    mean: float
    std: float
    draw_low_quantile: float
    draw_high_quantile: float
    n_valid_draws: int

    def __post_init__(self) -> None:
        """Refuse a summary that ``_summarize_samples`` could not have produced.

        No verdict on this record reads these fields, but the report publishes
        them to the wave's plots and gates, so a negative spread, an inverted
        quantile bracket or a mean over zero draws is still a false record — the
        standard ``reason_counts`` and ``TrialOutcomeRecord`` are already held to.
        This was the last published record in the module with no guard at all.
        """
        for attr in ("mean", "std", "draw_low_quantile", "draw_high_quantile"):
            object.__setattr__(self, attr, _finite(attr, getattr(self, attr)))
        draws = _count("n_valid_draws", self.n_valid_draws)
        if draws < 1:
            raise ValueError(
                "n_valid_draws must report at least one valid draw; an empty "
                "bucket has no mean, spread or quantile"
            )
        object.__setattr__(self, "n_valid_draws", draws)
        if self.std < 0.0:
            raise ValueError(
                f"std is a spread over draws and cannot be negative, got {self.std!r}"
            )
        if self.draw_low_quantile > self.draw_high_quantile:
            raise ValueError(
                "draw_low_quantile must not exceed draw_high_quantile: the 2.5th "
                "percentile of one sample set always sits below the 97.5th, got "
                f"{self.draw_low_quantile!r} > {self.draw_high_quantile!r}"
            )
        if draws == 1 and (
            self.std != 0.0 or self.draw_low_quantile != self.draw_high_quantile
        ):
            raise ValueError(
                "a single valid draw has zero spread and a degenerate bracket, so "
                "one n_valid_draws must carry std 0.0 with equal quantiles, got "
                f"std={self.std!r} and [{self.draw_low_quantile!r}, "
                f"{self.draw_high_quantile!r}]"
            )


@dataclass(frozen=True)
class PropagatedUncertaintyReport:
    """Propagated uncertainty summaries for CF/CP kinematic observables."""

    kappa_h: ObservableUncertaintySummary
    psi_hub: ObservableUncertaintySummary
    shaft_rate: ObservableUncertaintySummary
    hub_rate: ObservableUncertaintySummary

    def __post_init__(self) -> None:
        """Require the four observables to report the same surviving draw count.

        ``propagate_observable_uncertainty`` appends one value per accepted draw
        to every bucket, so the count belongs to the run rather than to the
        observable; four different counts describe a run that cannot have
        happened.
        """
        counts = {f.name: getattr(self, f.name).n_valid_draws for f in fields(self)}
        if len(set(counts.values())) > 1:
            raise ValueError(
                "each observable must report the same n_valid_draws because one "
                f"draw loop produces all four, got {counts}"
            )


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
    """Compute SO(3)-invariant (kappa_h, psi_hub, shaft_rate, hub_rate) means.

    The conventions are WP-1's ``compute_release_observables`` verbatim:
    ``edge_order=2`` gradients, samples below the hub-speed floor zero-filled
    rather than masked away, and the mean over the full array — so "the"
    kappa_h is one number across the wave (#16029 review, finding 4). A draw
    whose shaft collapses or whose hub never moves returns ``None`` so Monte
    Carlo can drop it; WP-1 rejects such *inputs* outright, which is right
    for validation but wrong for a perturbation stream.
    """
    floor = _HUB_SPEED_FLOOR_MPS
    vel_hub = np.gradient(hub_pos_m - hub_pos_m[0:1], times_s, axis=0, edge_order=2)
    acc_hub = np.gradient(vel_hub, times_s, axis=0, edge_order=2)
    speed_hub = np.linalg.norm(vel_hub, axis=1)
    shaft_vec = head_pos_m - hub_pos_m
    shaft_len = np.linalg.norm(shaft_vec, axis=1)
    if np.any(shaft_len <= floor) or not np.any(speed_hub > floor):
        return None
    shaft_dir = shaft_vec / shaft_len[:, None]
    shaft_dot = np.gradient(shaft_dir, times_s, axis=0, edge_order=2)
    cross_norm = np.linalg.norm(np.cross(vel_hub, acc_hub), axis=1)
    moving = speed_hub > floor
    safe_speed = np.where(moving, speed_hub, 1.0)
    kappa_h = float(np.mean(np.where(moving, cross_norm / safe_speed**3, 0.0)))
    hub_rate = float(np.mean(np.where(moving, cross_norm / safe_speed**2, 0.0)))
    shaft_rate = float(np.mean(np.linalg.norm(shaft_dot, axis=1)))
    v_hat = np.where(moving[:, None], vel_hub / safe_speed[:, None], 0.0)
    cos_psi = np.clip(np.sum(v_hat * shaft_dir, axis=1), -1.0, 1.0)
    psi_hub = float(np.mean(np.where(moving, np.arccos(cos_psi), 0.0)))
    vals = (kappa_h, psi_hub, shaft_rate, hub_rate)
    return vals if all(np.isfinite(v) for v in vals) else None


def _summarize_samples(samples: list[float]) -> ObservableUncertaintySummary:
    """Build an ObservableUncertaintySummary from valid Monte Carlo draws.

    The bracket is the 2.5/97.5 percentile of the draws themselves — the
    predictive spread of the perturbation — not an interval estimate on the
    observable, so it is named as a draw quantile (#16012 review).
    """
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
    lost = 1.0 - len(buckets[0]) / config.n_draws
    if lost > PREREGISTERED_CF_CP_TOLERANCES["max_draw_loss_fraction"]:
        raise ValueError(
            f"Monte Carlo draw loss {len(buckets[0])}/{config.n_draws} exceeds the "
            f"preregistered maximum draw loss fraction "
            f"{PREREGISTERED_CF_CP_TOLERANCES['max_draw_loss_fraction']:g}"
        )
    return PropagatedUncertaintyReport(*(_summarize_samples(b) for b in buckets))


def _work_status(
    denominator_j: float,
    residual_j: float,
    delta_kinetic_energy_j: float,
    floor_j: float,
) -> str:
    """Return the preregistered work-ledger verdict for these audited numbers.

    Shared by the builder and the record's guard so the two cannot drift into
    two different definitions of the audited quantity, and so a hand-built
    audit cannot mask a resolvable closure failure as ``below_resolution_floor``.
    """
    denom = _validate_finite("denominator_j", denominator_j, positive=False)
    res = _validate_finite("power_balance_residual_j", residual_j, positive=False)
    dke = _finite("delta_kinetic_energy_j", delta_kinetic_energy_j)
    floor = _validate_finite("floor_j", floor_j, positive=True)
    if denom >= floor:
        return "closure_violation" if (res / denom) > _CLOSURE_BUDGET else "resolved"
    abs_dke = abs(dke)
    if res >= floor or (abs_dke >= floor and (res / abs_dke) > _CLOSURE_BUDGET):
        return "closure_violation"
    return "below_resolution_floor"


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
        if self.status not in _WORK_STATUSES:
            raise ValueError(f"Unsupported audit status: {self.status!r}")
        for attr in ("w_hub_j", "w_wrist_j", "delta_kinetic_energy_j"):
            _finite(attr, getattr(self, attr))
        # The closure verdict reads residual_fraction, so that fraction must come
        # from the work primitives rather than the caller's own summary; a small
        # declared residual used to launder any ledger into "resolved".
        derived_residual = abs(
            (self.w_hub_j + self.w_wrist_j) - self.delta_kinetic_energy_j
        )
        derived_denominator = abs(self.w_hub_j) + abs(self.w_wrist_j)
        _require_derived(
            "power_balance_residual_j",
            self.power_balance_residual_j,
            derived_residual,
        )
        _require_derived(
            "denominator_j",
            self.denominator_j,
            derived_denominator,
        )
        # The verdict uses that derived pair rather than the stored summaries: a
        # declaration only has to agree with the derived value to
        # ``_DERIVATION_RTOL``, which is enough to straddle the resolution floor.
        fraction = (
            derived_residual / derived_denominator if derived_denominator > 0.0 else 1.0
        )
        expected = _work_status(
            derived_denominator,
            derived_residual,
            self.delta_kinetic_energy_j,
            _WORK_FLOOR_J,
        )
        if self.status != expected:
            raise ValueError(
                f"audit status must be {expected!r} for a ledger closing at "
                f"fraction {fraction:g} on a denominator of "
                f"{derived_denominator:g} J, not {self.status!r}"
            )
        if self.status == "below_resolution_floor":
            if self.work_share_hub is not None:
                raise ValueError("work_share_hub must be None below resolution floor")
        else:
            if self.work_share_hub is None:
                raise ValueError(f"{self.status} audits require a work_share_hub")
            _require_derived(
                "work_share_hub", self.work_share_hub, self._derived_work_share_hub()
            )

    def _derived_work_share_hub(self) -> float:
        """Hub share of total |work|; 0.0 when the ledger carries no work."""
        denominator = abs(self.w_hub_j) + abs(self.w_wrist_j)
        if denominator <= 0.0:
            return 0.0
        return float(self.w_hub_j / denominator)

    @property
    def residual_fraction(self) -> float:
        """Closure residual relative to total |work|; 1.0 when work is nil."""
        if self.denominator_j <= 0.0:
            return 1.0
        return float(abs(self.power_balance_residual_j) / self.denominator_j)

    @property
    def qualifies(self) -> bool:
        """Only a closed ledger qualifies; a floor case is not a verdict."""
        return self.status == "resolved"


def audit_inverse_dynamics_work_ledger(
    times_s: Any,
    power_hub_w: Any,
    power_wrist_w: Any,
    kinetic_energy_j: Any,
    *,
    work_floor_j: float = PREREGISTERED_CF_CP_TOLERANCES["work_floor_j"],
) -> InverseDynamicsWorkAudit:
    """Integrate hub/wrist powers and audit kinetic-energy work closure.

    The resolution floor is preregistered, so raising it cannot launder an
    unresolved ledger into a reportable status, and a residual outside the
    registered closure budget is a ``closure_violation``, never ``resolved``.
    """
    floor = _registered("work_floor_j", work_floor_j)
    times = _validate_time_axis(times_s, min_samples=2)
    p_hub = _validate_array("power_hub_w", power_hub_w, (times.size,))
    p_wrist = _validate_array("power_wrist_w", power_wrist_w, (times.size,))
    ke = _validate_array("kinetic_energy_j", kinetic_energy_j, (times.size,))
    dt = np.diff(times)
    wh = float(np.sum(0.5 * (p_hub[:-1] + p_hub[1:]) * dt))
    ww = float(np.sum(0.5 * (p_wrist[:-1] + p_wrist[1:]) * dt))
    dke = float(ke[-1] - ke[0])
    res, denom = float(abs((wh + ww) - dke)), float(abs(wh) + abs(ww))
    status = _work_status(denom, res, dke, floor)
    share = (
        None
        if status == "below_resolution_floor"
        else (float(wh / denom) if denom > 0.0 else 0.0)
    )
    return InverseDynamicsWorkAudit(
        wh, ww, dke, res, denom, share, status, "unavailable"
    )


@dataclass(frozen=True)
class TrialOutcomeRecord:
    """Single trial outcome record for FAILED attrition auditing.

    A record that both passed and names a failure reason describes an outcome
    that cannot have happened, so the pair is refused here rather than by one
    caller: ``audit_failed_attrition`` was the only path that checked, leaving
    every hand-built record free to carry it.
    """

    trial_id: str
    golfer_id: str
    passed: bool
    failure_reason: str | None = None

    def __post_init__(self) -> None:
        """Validate identifier strings and failure_reason formatting."""
        for attr in ("trial_id", "golfer_id"):
            value = getattr(self, attr)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{attr} must be a non-empty string")
        if not isinstance(self.passed, bool):
            raise ValueError("passed must be a bool")
        if self.failure_reason is not None and (
            not isinstance(self.failure_reason, str) or not self.failure_reason.strip()
        ):
            raise ValueError("failure_reason must be non-empty when provided")
        if self.passed and self.failure_reason is not None:
            raise ValueError(
                f"trial {self.trial_id!r} passed, so failure_reason must be None, "
                f"got {self.failure_reason!r}"
            )


@dataclass(frozen=True)
class FailedAttritionReport:
    """Cohort-level FAILED trial attrition breakdown and golfer imbalance.

    The per-golfer allocation is carried as integer trial and failure counts. The
    rates the imbalance verdict reads are derived from those counts, never handed
    over as a map, so a report cannot publish a distribution that contradicts the
    totals on the same record.
    """

    total_trials: int
    passed_trials: int
    failed_trials: int
    attrition_rate: float
    per_golfer_trials: Mapping[str, int]
    per_golfer_failures: Mapping[str, int]
    reason_counts: Mapping[str, int] = field(
        default_factory=lambda: MappingProxyType({})
    )
    max_golfer_imbalance: float = 0.0
    status: str = _ATTRITION_BUDGET_STATUS

    def __post_init__(self) -> None:
        """Freeze mapping fields and refuse a verdict the counts do not support."""
        object.__setattr__(
            self,
            "per_golfer_trials",
            MappingProxyType(dict(self.per_golfer_trials)),
        )
        object.__setattr__(
            self,
            "per_golfer_failures",
            MappingProxyType(dict(self.per_golfer_failures)),
        )
        if (
            self.total_trials <= 0
            or self.passed_trials < 0
            or self.failed_trials < 0
            or self.passed_trials + self.failed_trials != self.total_trials
        ):
            raise ValueError(
                "attrition counts must be a non-negative passed/failed split of "
                f"{self.total_trials} trials"
            )
        derived_rates = _per_golfer_allocation_of(
            self.per_golfer_trials,
            self.per_golfer_failures,
            self.total_trials,
            self.failed_trials,
        )
        # _attrition_status is computed from these two, so trusting a caller's
        # declaration of them made that guard circular: a rate of 0.0 beside 9
        # failed trials of 10 still produced a "qualified" report.
        derived_rate = self.failed_trials / self.total_trials
        derived_imbalance = _imbalance_of(derived_rates)
        _require_derived("attrition_rate", self.attrition_rate, derived_rate)
        _require_derived(
            "max_golfer_imbalance",
            self.max_golfer_imbalance,
            derived_imbalance,
        )
        object.__setattr__(
            self,
            "reason_counts",
            MappingProxyType(
                _reason_partition_of(self.reason_counts, self.failed_trials)
            ),
        )
        # The verdict reads that derived pair rather than the stored summaries: a
        # declaration only has to agree with the derived value to
        # ``_DERIVATION_RTOL``, which is enough to straddle the imbalance budget.
        expected = _attrition_status(derived_rate, derived_imbalance)
        if self.status != expected:
            raise ValueError(
                f"attrition status must be {expected!r} for rate "
                f"{derived_rate:g} and imbalance "
                f"{derived_imbalance:g}, not {self.status!r}"
            )

    @property
    def per_golfer_attrition(self) -> Mapping[str, float]:
        """Each golfer's failed-trial fraction, derived from the stored counts."""
        return MappingProxyType(
            {
                golfer: self.per_golfer_failures[golfer] / trials
                for golfer, trials in self.per_golfer_trials.items()
            }
        )

    @property
    def qualifies(self) -> bool:
        """True only when attrition is within both registered budgets."""
        return self.status == _ATTRITION_QUALIFIED


def _imbalance_of(per_golfer_attrition: Mapping[str, float]) -> float:
    """Spread between the best and worst golfer attrition rate.

    Shared by the builder and the record's guard so the two cannot drift into
    two different definitions of the audited quantity. Its input is always the
    output of ``_per_golfer_allocation_of``, whose ``0 <= failures <= trials``
    bounds already confine every rate to the unit interval, so no separate range
    check lives here. An empty allocation is refused by ``max`` itself, keeping
    the helper fail-closed if that precondition is ever broken.
    """
    rates = [_finite(golfer, value) for golfer, value in per_golfer_attrition.items()]
    return float(max(rates) - min(rates))


def _count(name: str, value: object) -> int:
    """Return an integer count, refusing bools, fractions and non-numbers.

    A float count means the allocation was back-computed from a rate, which is
    precisely the path that let a declared rate map carry its own verdict.
    """
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise ValueError(f"{name} must be a non-negative integer count, got {value!r}")
    number = int(value)
    if number < 0:
        raise ValueError(f"{name} must be a non-negative integer count, got {number}")
    return number


def _golfer_counts(name: str, mapping: Mapping[str, int]) -> dict[str, int]:
    """Return ``mapping`` as validated per-golfer integer counts.

    An empty mapping is not special-cased here: the caller's sum and key-set
    guards already refuse it, and a guard whose removal changes no verdict would
    be the unfailable assertion review finding 3 objects to.
    """
    counts: dict[str, int] = {}
    for golfer, value in mapping.items():
        if not isinstance(golfer, str) or not golfer.strip():
            raise ValueError(f"{name} keys must be non-empty golfer identifiers")
        counts[golfer] = _count(f"{name}[{golfer!r}]", value)
    return counts


def _per_golfer_allocation_of(
    per_golfer_trials: Mapping[str, int],
    per_golfer_failures: Mapping[str, int],
    total_trials: int,
    failed_trials: int,
) -> dict[str, float]:
    """Return each golfer's attrition rate from the counts that produced it.

    Shared by the builder and the record's guard, following ``_imbalance_of``.
    ``max_golfer_imbalance`` is the spread of these rates, so taking the map on
    trust left the imbalance verdict self-referential: a hand-built report stated
    five failed trials beside a 0.0 rate for every golfer and still read
    ``qualified`` where the builder reported ``golfer_imbalance_exceeds_budget``
    (#16029 repair round).
    """
    trials = _golfer_counts("per_golfer_trials", per_golfer_trials)
    failures = _golfer_counts("per_golfer_failures", per_golfer_failures)
    if set(trials) != set(failures):
        raise ValueError(
            "per_golfer_trials and per_golfer_failures must describe the same "
            f"golfers, got {sorted(trials)} and {sorted(failures)}"
        )
    if sum(trials.values()) != total_trials:
        raise ValueError(
            f"per_golfer_trials must sum to total_trials {total_trials}, "
            f"got {sum(trials.values())}"
        )
    if sum(failures.values()) != failed_trials:
        raise ValueError(
            f"per_golfer_failures must sum to failed_trials {failed_trials}, "
            f"got {sum(failures.values())}"
        )
    rates: dict[str, float] = {}
    for golfer, n in trials.items():
        if n <= 0:
            raise ValueError(
                f"per_golfer_trials[{golfer!r}] must hold at least one trial for a "
                "golfer the report allocates outcomes to"
            )
        bad = failures[golfer]
        if bad > n:
            raise ValueError(
                f"per_golfer_failures[{golfer!r}] cannot exceed that golfer's "
                f"{n} trials, got {bad}"
            )
        rates[golfer] = bad / n
    return rates


def _reason_partition_of(
    reason_counts: Mapping[str, int], failed_trials: int
) -> dict[str, int]:
    """Return the reason ledger, refusing one that is not a partition.

    ``qualifies`` does not read these counts, but the report publishes them and
    the wave's downstream gate displays them, so a record claiming causes the
    cohort never recorded is still a false record: a qualified report used to be
    able to state 500 invented failures beside ``failed_trials=0``. Shared by the
    builder and the record's guard, following ``_imbalance_of``.
    """
    total = 0
    partition: dict[str, int] = {}
    for reason, count in reason_counts.items():
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason_counts keys must be non-empty strings")
        partition[reason] = _count(f"reason_counts[{reason!r}]", count)
        total += partition[reason]
    if total != failed_trials:
        raise ValueError(
            f"reason_counts must partition failed_trials, expected {failed_trials} "
            f"attributed failures, got {total}"
        )
    return partition


def _attrition_status(rate: float, imbalance: float) -> str:
    """Return the preregistered attrition verdict for these observed rates."""
    if rate > PREREGISTERED_CF_CP_TOLERANCES["max_attrition_rate"]:
        return _ATTRITION_BUDGET_STATUS
    if imbalance > PREREGISTERED_CF_CP_TOLERANCES["max_golfer_imbalance"]:
        return _ATTRITION_IMBALANCE_STATUS
    return _ATTRITION_QUALIFIED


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
    seen: set[str] = set()
    for rec in outcomes:
        if rec.trial_id in seen:
            raise ValueError(
                f"Duplicate trial_id {rec.trial_id!r}: the cohort already counts "
                "this trial, and repeating it dilutes both the attrition rate and "
                "the per-golfer rates the imbalance verdict reads"
            )
        seen.add(rec.trial_id)
        totals[rec.golfer_id] += 1
        if rec.passed:
            passed_count += 1
        else:
            failures[rec.golfer_id] += 1
            reasons[rec.failure_reason or "unspecified"] += 1
    n, ok = len(outcomes), passed_count
    bad = n - ok
    trial_counts = dict(sorted(totals.items()))
    failure_counts = {golfer: failures.get(golfer, 0) for golfer in trial_counts}
    rates = _per_golfer_allocation_of(trial_counts, failure_counts, n, bad)
    imb = _imbalance_of(rates)
    rate = bad / n
    return FailedAttritionReport(
        total_trials=n,
        passed_trials=ok,
        failed_trials=bad,
        attrition_rate=rate,
        per_golfer_trials=trial_counts,
        per_golfer_failures=failure_counts,
        reason_counts=dict(sorted(reasons.items())),
        max_golfer_imbalance=imb,
        status=_attrition_status(rate, imb),
    )
