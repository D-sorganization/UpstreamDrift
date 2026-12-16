"""Noise-floor lock and acceptance protocol for Verification Runs 2, 4, 5.

Panel ``th_2bfb9bb4448c`` (tracking #16735, queued runs #16738). Pure protocol
contracts for real-MuJoCo runs: no simulation, no mocks.

Calculation reference (SI unless named):
- ``noise_floor(q) = max(repeat_control_bound(q), timestep_refinement_delta(q))``;
  repeat bound is ``2*pstdev(q_rep)`` (``N_rep >= 10``) else
  ``max|q_rep - mean(q_rep)|`` (``N_rep >= 5``); timestep delta is
  ``|q(dt) - q(dt/2)|``. Acceptance needs ``locked_before_sweep=True`` and
  ``sweep_inspected=False``.
- Run 2: ``t_impulse_ms in (-100,-50,-10)``, ``ground_mode in
  ("free","mu_0.4","mu_0.8")``, ``grip_pulse_n in (+10,-10)``,
  ``pulse_duration_ms == 5``, ``|corr(plane_offset_m, force_line_offset_m)| < 1e-6``,
  ``friction_utilization = ||F_t||/(mu*F_n)`` (None if free or F_n<=0), and
  ``max|Q_trial - Q_control| > max(0.05*|Q_scale|, noise_floor(Q))``.
- Run 4: ``|closure_error_j|/w_positive_input_j <= 0.01`` for ideal (c_gear=0)
  and damped (c_gear>0); damped ``w_dissipated_j > noise_floor``, ideal
  ``w_dissipated_j <= noise_floor``; power/work fields and metabolic
  isometric/eccentric cost report separately, outside mechanical closure.
- Run 5: over >= 2 distinct finite positive cutoffs (default
  ``(8, 12, 16, 20) Hz``), emit ``peak_order_claim`` only when every signed
  ``omega_FSP`` agreement is ``>= 0.95``, else None; ``|omega|`` is context
  only, never a fallback; emit both paired timing maps.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from src.shared.python.core.contracts import ensure, require

IMPULSE_TIMES_MS = (-100.0, -50.0, -10.0)
GROUND_MODES = ("free", "mu_0.4", "mu_0.8")
GRIP_PULSES_N = (10.0, -10.0)
CUTOFFS_HZ = (8.0, 12.0, 16.0, 20.0)


@dataclass(frozen=True)
class NoiseFloorLock:
    """Serialized noise-floor lock; must be locked before any sweep inspection."""

    repeat_control_bound: Mapping[str, float]
    timestep_refinement_delta: Mapping[str, float]
    locked_before_sweep: bool
    sweep_inspected: bool
    n_repeats: int = 5

    def __post_init__(self) -> None:
        repeat_bounds = MappingProxyType(dict(self.repeat_control_bound))
        refinement_deltas = MappingProxyType(dict(self.timestep_refinement_delta))
        object.__setattr__(self, "repeat_control_bound", repeat_bounds)
        object.__setattr__(self, "timestep_refinement_delta", refinement_deltas)
        require(self.n_repeats >= 5, "Need >= 5 repeat controls", self.n_repeats)
        require(
            bool(repeat_bounds) and set(repeat_bounds) == set(refinement_deltas),
            "noise-floor observable keys must be non-empty and identical",
        )
        for source in (repeat_bounds, refinement_deltas):
            for name, value in source.items():
                require(
                    math.isfinite(value) and value >= 0.0,
                    f"{name} noise-floor bound must be finite and >= 0",
                    value,
                )

    def noise_floor(self, observable: str) -> float:
        """Return max(repeat bound, timestep refinement delta) for an observable."""
        require(
            observable in self.repeat_control_bound,
            f"observable {observable!r} missing from noise-floor lock",
            observable,
        )
        return max(
            self.repeat_control_bound[observable],
            self.timestep_refinement_delta[observable],
        )


def _require_locked(lock: NoiseFloorLock) -> None:
    require(lock.locked_before_sweep is True, "requires locked_before_sweep=True")
    require(lock.sweep_inspected is False, "requires sweep_inspected=False")


@dataclass(frozen=True)
class Run2TrialRecord:
    """One Run 2 grounded impulse/mobility trial and its observables."""

    t_impulse_ms: float
    ground_mode: str
    plane_offset_m: float
    force_line_offset_m: float
    grip_pulse_n: float
    directional_mobility: float
    per_foot_cop_margin_m: tuple[float, float]
    friction_utilization: float | None
    clubhead_speed_shares_mps: Mapping[str, float]
    pulse_duration_ms: float = 5.0

    def __post_init__(self) -> None:
        shares = MappingProxyType(dict(self.clubhead_speed_shares_mps))
        object.__setattr__(self, "clubhead_speed_shares_mps", shares)
        require(
            any(math.isclose(self.t_impulse_ms, t) for t in IMPULSE_TIMES_MS),
            "t_impulse_ms must be prespecified",
        )
        require(
            self.ground_mode in GROUND_MODES, "invalid ground_mode", self.ground_mode
        )
        require(self.grip_pulse_n in GRIP_PULSES_N, "grip_pulse_n must be +10 or -10 N")
        require(self.pulse_duration_ms == 5.0, "pulse_duration_ms must equal 5.0 ms")
        require(
            len(self.per_foot_cop_margin_m) == 2,
            "per_foot_cop_margin_m needs 2 margins",
        )
        require(bool(shares), "clubhead shares must be non-empty")
        if self.ground_mode == "free":
            require(
                self.friction_utilization is None, "friction_utilization must be None"
            )
        elif self.friction_utilization is not None:
            require(
                math.isfinite(self.friction_utilization)
                and self.friction_utilization >= 0.0,
                "friction_utilization must be finite and >= 0",
                self.friction_utilization,
            )
        numbers = (
            self.plane_offset_m,
            self.force_line_offset_m,
            self.directional_mobility,
            *self.per_foot_cop_margin_m,
            *shares.values(),
        )
        require(all(math.isfinite(v) for v in numbers), "observables must be finite")


def plane_force_offset_correlation(trials: Sequence[Run2TrialRecord]) -> float:
    """Pearson correlation of plane and force-line offsets (0 if constant/one point)."""
    require(bool(trials), "Need at least 1 trial for offset correlation")
    xs = [t.plane_offset_m for t in trials]
    ys = [t.force_line_offset_m for t in trials]
    if len(trials) < 2 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return 0.0
    return statistics.correlation(xs, ys)


def _flatten_run2(trial: Run2TrialRecord) -> dict[str, float]:
    values = {
        "directional_mobility": trial.directional_mobility,
        "per_foot_cop_margin_m.left": trial.per_foot_cop_margin_m[0],
        "per_foot_cop_margin_m.right": trial.per_foot_cop_margin_m[1],
    }
    if trial.friction_utilization is not None:
        values["friction_utilization"] = trial.friction_utilization
    for seg, share in trial.clubhead_speed_shares_mps.items():
        values[f"clubhead_speed_shares_mps.{seg}"] = share
    return values


def validate_run2_acceptance(
    trials: Sequence[Run2TrialRecord],
    lock: NoiseFloorLock,
    *,
    control: Run2TrialRecord | None = None,
    observable_scales: Mapping[str, float] | None = None,
) -> bool:
    """Check Run 2 grid orthogonality and per-observable effect criterion."""
    _require_locked(lock)
    require(bool(trials), "Run 2 needs at least one trial")
    require(
        abs(plane_force_offset_correlation(trials)) < 1e-6,
        "Run 2 plane_offset_m and force_line_offset_m must be orthogonal",
    )
    require(control is not None, "control trial is required")
    assert control is not None
    controls = _flatten_run2(control)
    trial_values = [_flatten_run2(trial) for trial in trials]
    scales = dict(observable_scales or {})
    for scale_name, scale_value in scales.items():
        require(
            math.isfinite(scale_value),
            f"observable scale {scale_name!r} must be finite",
            scale_value,
        )
    passed = True
    for name in sorted(lock.repeat_control_bound):
        require(name in controls, f"observable {name!r} missing from control trial")
        base = controls[name]
        trial_obs = [v[name] for v in trial_values if name in v]
        require(
            bool(trial_obs),
            f"observable {name!r} missing from all trials",
            name,
        )
        mags = [abs(base), *(abs(val) for val in trial_obs)]
        scale = abs(scales[name]) if name in scales else max(mags)
        threshold = max(0.05 * scale, lock.noise_floor(name))
        effects = [abs(val - base) for val in trial_obs]
        passed = passed and max(effects) > threshold
    return passed


@dataclass(frozen=True)
class Run4TransferRecord:
    """One Run 4 ideal or damped 0-90 deg transfer record; metabolic cost is
    non-mechanical and never enters ``closure_rel_error`` or the closure gate.
    """

    mode: str
    w_positive_input_j: float
    closure_error_j: float
    w_dissipated_j: float
    ground_frame_receiving_power_w: float
    joint_actuator_power_w: float
    w_ground_recv_j: float
    w_actuator_j: float
    metabolic_isometric_eccentric_cost_j: float

    def __post_init__(self) -> None:
        require(self.mode in ("ideal", "damped"), "mode must be ideal or damped")
        for name, value in vars(self).items():
            if name != "mode":
                require(math.isfinite(float(value)), f"{name} must be finite", value)
        require(self.w_positive_input_j > 0.0, "w_positive_input_j must be > 0")
        require(self.w_dissipated_j >= 0.0, "w_dissipated_j must be >= 0")
        require(self.metabolic_isometric_eccentric_cost_j >= 0.0, "metabolic cost >= 0")

    @property
    def closure_rel_error(self) -> float:
        """Mechanical closure error relative to positive input work."""
        return abs(self.closure_error_j) / self.w_positive_input_j

    @property
    def closure_passed(self) -> bool:
        """Mechanical closure gate: relative error <= 1%."""
        return self.closure_rel_error <= 0.01


def validate_run4_acceptance(
    ideal: Run4TransferRecord, damped: Run4TransferRecord, lock: NoiseFloorLock
) -> bool:
    """Validate Run 4 closure, dissipation separation and noise-floor bound."""
    _require_locked(lock)
    require(ideal.mode == "ideal", "ideal record must have mode='ideal'", ideal.mode)
    require(damped.mode == "damped", "bad damped mode", damped.mode)
    noise = lock.noise_floor("w_dissipated_j")
    return (
        ideal.closure_passed
        and damped.closure_passed
        and damped.w_dissipated_j > noise
        and ideal.w_dissipated_j <= noise
    )


@dataclass(frozen=True)
class Run5PairedRobustnessResult:
    """Paired |omega| vs signed FSP-normal sequencing robustness verdict."""

    gate_passed: bool
    peak_order_claim: tuple[str, ...] | None
    abs_omega_context_order: tuple[str, ...] | None
    fsp_timing_intervals_s: Mapping[str, tuple[float, float]]
    abs_omega_timing_intervals_s: Mapping[str, tuple[float, float]]
    abs_omega_context_only: bool = True

    def __post_init__(self) -> None:
        fsp_intervals = MappingProxyType(dict(self.fsp_timing_intervals_s))
        abs_omega_intervals = MappingProxyType(dict(self.abs_omega_timing_intervals_s))
        object.__setattr__(self, "fsp_timing_intervals_s", fsp_intervals)
        object.__setattr__(self, "abs_omega_timing_intervals_s", abs_omega_intervals)
        require(self.abs_omega_context_only is True, "abs omega order is context only")
        if self.gate_passed:
            ensure(self.peak_order_claim is not None, "passing gate needs claim")
        else:
            ensure(self.peak_order_claim is None, "failing gate emits no claim")
        require(bool(fsp_intervals), "FSP timing intervals are required")
        require(
            set(fsp_intervals) == set(abs_omega_intervals),
            "paired timing intervals must cover identical segments",
        )
        pairs = (*fsp_intervals.values(), *abs_omega_intervals.values())
        require(
            all(
                math.isfinite(lo) and math.isfinite(hi) and lo <= hi for lo, hi in pairs
            ),
            "timing intervals need finite lo <= hi",
            pairs,
        )


def validate_run5_paired_robustness(
    *,
    fsp_agreement_by_cutoff: Mapping[float, float],
    abs_omega_agreement_by_cutoff: Mapping[float, float],
    candidate_fsp_order: tuple[str, ...],
    abs_omega_order: tuple[str, ...] | None,
    fsp_timing_intervals_s: Mapping[str, tuple[float, float]],
    abs_omega_timing_intervals_s: Mapping[str, tuple[float, float]],
    prespecified_cutoffs_hz: tuple[float, ...] = CUTOFFS_HZ,
    gate_threshold: float = 0.95,
) -> Run5PairedRobustnessResult:
    """Evaluate the paired Run 5 gate; |omega| order is never a fallback."""
    require(
        all(math.isfinite(c) and c > 0.0 for c in prespecified_cutoffs_hz),
        "prespecified cutoffs must be finite and positive",
        prespecified_cutoffs_hz,
    )
    require(
        len(set(prespecified_cutoffs_hz)) == len(prespecified_cutoffs_hz)
        and len(prespecified_cutoffs_hz) >= 2,
        "Need at least 2 distinct prespecified cutoffs",
        prespecified_cutoffs_hz,
    )
    require(0.95 <= gate_threshold <= 1.0, "gate_threshold must be >= 0.95")
    require(bool(candidate_fsp_order), "candidate_fsp_order must be non-empty")
    if abs_omega_order is not None:
        require(bool(abs_omega_order), "abs_omega_order must be non-empty")
    cutoffs = prespecified_cutoffs_hz
    for cutoff in cutoffs:
        require(
            cutoff in fsp_agreement_by_cutoff, f"cutoff {cutoff} Hz missing from FSP"
        )
        require(
            cutoff in abs_omega_agreement_by_cutoff,
            f"cutoff {cutoff} Hz missing from |omega|",
        )
    agreements = (
        *fsp_agreement_by_cutoff.values(),
        *abs_omega_agreement_by_cutoff.values(),
    )
    require(
        all(0.0 <= a <= 1.0 for a in agreements),
        "bootstrap agreement must lie in [0, 1]",
        agreements,
    )
    gate_passed = all(fsp_agreement_by_cutoff[c] >= gate_threshold for c in cutoffs)
    claim = tuple(candidate_fsp_order) if gate_passed else None
    result = Run5PairedRobustnessResult(
        gate_passed=gate_passed,
        peak_order_claim=claim,
        abs_omega_context_order=tuple(abs_omega_order) if abs_omega_order else None,
        fsp_timing_intervals_s=dict(fsp_timing_intervals_s),
        abs_omega_timing_intervals_s=dict(abs_omega_timing_intervals_s),
    )
    ensure(result.peak_order_claim == claim, "FSP gate prevents |omega| fallback")
    return result
