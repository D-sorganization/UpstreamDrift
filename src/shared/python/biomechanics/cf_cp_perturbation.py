"""Gated H2 radius-lock matched-phase perturbation sweep (CF/CP WP-4, #16014).

Simulates hypothetical matched-phase H2 radius-lock constraint perturbations
strictly gated by WP-2 qualification criteria. Every exported payload carries
``provenance_tag="model_scenario"`` and ``observational_claim=False``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Final, Literal

MODEL_SCENARIO_PROVENANCE: Final[Literal["model_scenario"]] = "model_scenario"
VALID_SWEEP_PHASES: Final[tuple[str, ...]] = (
    "early_downswing",
    "mid_downswing",
    "late_release",
)
GateStatus = Literal["qualified", "blocked_unqualified"]

__all__ = [
    "MODEL_SCENARIO_PROVENANCE",
    "VALID_SWEEP_PHASES",
    "H2PerturbationSweepReport",
    "H2PhaseSweepSample",
    "PhaseLockCondition",
    "QualificationBounds",
    "QualificationGateResult",
    "QualificationInput",
    "evaluate_wp2_qualification_gate",
    "export_model_scenario_dict",
    "run_gated_h2_radius_lock_sweep",
]


def _require_finite(value: float, label: str) -> float:
    """Validate that a numeric value is finite and return it as float."""
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return numeric


def _validate_phase_and_lock(phase_name: str, lock_strength: float) -> float:
    """Validate phase membership and lock_strength in [0, 1]."""
    if phase_name not in VALID_SWEEP_PHASES:
        raise ValueError(f"Unsupported phase_name {phase_name!r}")
    strength = _require_finite(lock_strength, "lock_strength")
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"lock_strength must be in [0, 1], got {strength}")
    return strength


@dataclass(frozen=True)
class QualificationBounds:
    """Thresholds governing WP-2 qualification before H2 scenario sweeps."""

    max_power_residual_j: float = 15.0
    max_attrition_rate: float = 0.15
    max_kappa_cv: float = 0.25
    min_work_denominator_j: float = 10.0

    def __post_init__(self) -> None:
        """Validate that qualification bounds are finite and physically valid."""
        res = _require_finite(self.max_power_residual_j, "max_power_residual_j")
        attr = _require_finite(self.max_attrition_rate, "max_attrition_rate")
        cv = _require_finite(self.max_kappa_cv, "max_kappa_cv")
        denom = _require_finite(self.min_work_denominator_j, "min_work_denominator_j")
        if res < 0.0 or cv < 0.0 or not 0.0 <= attr <= 1.0 or denom <= 0.0:
            raise ValueError("Invalid qualification bounds")


@dataclass(frozen=True)
class QualificationInput:
    """WP-2 qualification telemetry evaluated fail-closed before sweeping."""

    power_balance_residual_j: float
    attrition_rate: float
    kappa_cv: float
    work_denominator_j: float
    work_ledger_status: str = "resolved"


@dataclass(frozen=True)
class QualificationGateResult:
    """Outcome of the WP-2 qualification gate."""

    passed: bool
    gate_status: GateStatus
    violations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Enforce consistency between passed flag, gate_status, and violations."""
        expected: GateStatus = "qualified" if self.passed else "blocked_unqualified"
        if self.gate_status != expected:
            raise ValueError(f"gate_status {self.gate_status!r} inconsistent")
        if self.passed and self.violations:
            raise ValueError("qualified gate cannot carry violations")
        if not self.passed and not self.violations:
            raise ValueError("blocked_unqualified gate must record violations")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the qualification gate outcome to a JSON-safe dictionary."""
        return {
            "passed": self.passed,
            "gate_status": self.gate_status,
            "violations": list(self.violations),
        }


@dataclass(frozen=True)
class PhaseLockCondition:
    """Baseline kinematics and H2 radius-lock coupling parameters for one phase."""

    phase_name: str
    lock_strength: float = 1.0
    baseline_clubhead_speed_mps: float = 42.0
    baseline_radius_m: float = 0.85
    contraction_ratio: float = 0.08
    speed_exponent: float = 1.0
    release_lag_gain_deg: float = 5.5

    def __post_init__(self) -> None:
        """Validate phase name, lock strength bounds, and kinematic parameters."""
        _validate_phase_and_lock(self.phase_name, self.lock_strength)
        speed = _require_finite(self.baseline_clubhead_speed_mps, "baseline_speed")
        radius = _require_finite(self.baseline_radius_m, "baseline_radius_m")
        ratio = _require_finite(self.contraction_ratio, "contraction_ratio")
        _require_finite(self.speed_exponent, "speed_exponent")
        _require_finite(self.release_lag_gain_deg, "release_lag_gain_deg")
        if speed <= 0.0 or radius <= 0.0 or not 0.0 < ratio < 0.9:
            raise ValueError("Invalid phase kinematic parameters")


@dataclass(frozen=True)
class H2PhaseSweepSample:
    """Single deterministic sample from an H2 matched-phase radius-lock sweep."""

    phase_name: str
    lock_strength: float
    baseline_clubhead_speed_mps: float
    perturbed_clubhead_speed_mps: float
    speed_delta_mps: float
    release_angle_delta_deg: float
    curvature_delta_inv_m: float

    def __post_init__(self) -> None:
        """Validate finiteness, lock bounds, and speed delta consistency."""
        _validate_phase_and_lock(self.phase_name, self.lock_strength)
        base = _require_finite(self.baseline_clubhead_speed_mps, "baseline_speed")
        pert = _require_finite(self.perturbed_clubhead_speed_mps, "perturbed_speed")
        delta = _require_finite(self.speed_delta_mps, "speed_delta_mps")
        _require_finite(self.release_angle_delta_deg, "release_angle_delta_deg")
        _require_finite(self.curvature_delta_inv_m, "curvature_delta_inv_m")
        if (
            base <= 0.0
            or pert < 0.0
            or not math.isclose(delta, pert - base, abs_tol=1e-9)
        ):
            raise ValueError("Invalid speed values or speed_delta_mps mismatch")

    def to_dict(self) -> dict[str, Any]:
        """Serialize this sweep sample to a plain dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class H2PerturbationSweepReport:
    """Report returned by the gated H2 radius-lock matched-phase sweep."""

    provenance_tag: Literal["model_scenario"]
    gate: QualificationGateResult
    samples: tuple[H2PhaseSweepSample, ...] = ()

    def __post_init__(self) -> None:
        """Enforce model_scenario provenance and blocked-sweep emptiness."""
        if self.provenance_tag != MODEL_SCENARIO_PROVENANCE:
            raise ValueError(f"provenance_tag must be {MODEL_SCENARIO_PROVENANCE!r}")
        if not self.gate.passed and self.samples:
            raise ValueError("blocked sweep report must not contain samples")

    def to_dict(self) -> dict[str, Any]:
        """Export the report using strict model-scenario provenance tagging."""
        return export_model_scenario_dict(self)


_DEFAULT_PHASE_CONDITIONS: Final[dict[str, PhaseLockCondition]] = {
    name: PhaseLockCondition(name, 1.0, spd, rad, ratio, exp, lag)
    for name, spd, rad, ratio, exp, lag in (
        ("early_downswing", 24.0, 0.72, 0.04, 0.85, 3.0),
        ("mid_downswing", 35.0, 0.82, 0.08, 1.00, 5.5),
        ("late_release", 44.0, 0.94, 0.14, 1.15, 9.0),
    )
}


def evaluate_wp2_qualification_gate(
    q_input: QualificationInput, bounds: QualificationBounds | None = None
) -> QualificationGateResult:
    """Evaluate WP-2 qualification criteria fail-closed."""
    active = bounds if bounds is not None else QualificationBounds()
    violations: list[str] = []
    checks = (
        (
            "power_balance_residual_j",
            q_input.power_balance_residual_j,
            active.max_power_residual_j,
        ),
        ("attrition_rate", q_input.attrition_rate, active.max_attrition_rate),
        ("kappa_cv", q_input.kappa_cv, active.max_kappa_cv),
    )
    for name, raw_val, max_val in checks:
        val = float(raw_val)
        if not math.isfinite(val):
            violations.append(f"{name} is non-finite: {raw_val!r}")
        elif val < 0.0:
            violations.append(f"{name} is negative: {val}")
        elif val > max_val:
            violations.append(f"{name} ({val}) exceeds max ({max_val})")

    denom = float(q_input.work_denominator_j)
    if not math.isfinite(denom):
        violations.append(
            f"work_denominator_j is non-finite: {q_input.work_denominator_j!r}"
        )
    elif denom < active.min_work_denominator_j:
        violations.append(
            f"work_denominator_j ({denom}) < min ({active.min_work_denominator_j})"
        )
    if q_input.work_ledger_status != "resolved":
        violations.append(
            f"work_ledger_status must be 'resolved', got {q_input.work_ledger_status!r}"
        )

    passed = not violations
    status: GateStatus = "qualified" if passed else "blocked_unqualified"
    return QualificationGateResult(
        passed=passed, gate_status=status, violations=tuple(violations)
    )


def _simulate_phase_lock_sample(
    condition: PhaseLockCondition, lock_strength: float
) -> H2PhaseSweepSample:
    """Compute deterministic H2 radius-lock response for one phase and strength."""
    strength = _require_finite(lock_strength, "lock_strength")
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"lock_strength must be in [0, 1], got {strength}")
    eff_strength = strength * condition.lock_strength
    base_r = condition.baseline_radius_m
    eff_r = base_r * (1.0 - condition.contraction_ratio * eff_strength)
    base_v = condition.baseline_clubhead_speed_mps
    pert_v = base_v * ((eff_r / base_r) ** condition.speed_exponent)
    return H2PhaseSweepSample(
        phase_name=condition.phase_name,
        lock_strength=strength,
        baseline_clubhead_speed_mps=base_v,
        perturbed_clubhead_speed_mps=pert_v,
        speed_delta_mps=pert_v - base_v,
        release_angle_delta_deg=-condition.release_lag_gain_deg
        * eff_strength
        * (base_r / eff_r),
        curvature_delta_inv_m=(1.0 / eff_r) - (1.0 / base_r),
    )


def run_gated_h2_radius_lock_sweep(
    q_input: QualificationInput,
    bounds: QualificationBounds | None = None,
    phases: Sequence[str] = VALID_SWEEP_PHASES,
    lock_strengths: Sequence[float] = (0.25, 0.5, 1.0),
    phase_conditions: Mapping[str, PhaseLockCondition] | None = None,
) -> H2PerturbationSweepReport:
    """Run deterministic H2 radius-lock sweep only when WP-2 gate passes."""
    gate = evaluate_wp2_qualification_gate(q_input, bounds)
    if not gate.passed:
        return H2PerturbationSweepReport(MODEL_SCENARIO_PROVENANCE, gate, ())
    if not phases or not lock_strengths:
        raise ValueError("phases and lock_strengths must be non-empty")

    conditions = {**_DEFAULT_PHASE_CONDITIONS, **(phase_conditions or {})}
    samples: list[H2PhaseSweepSample] = []
    for phase in phases:
        if phase not in VALID_SWEEP_PHASES:
            raise ValueError(f"Unsupported phase {phase!r}")
        condition = conditions[phase]
        if condition.phase_name != phase:
            raise ValueError(
                f"phase_conditions[{phase!r}] mismatch: {condition.phase_name!r}"
            )
        for strength in lock_strengths:
            samples.append(_simulate_phase_lock_sample(condition, strength))

    return H2PerturbationSweepReport(MODEL_SCENARIO_PROVENANCE, gate, tuple(samples))


def export_model_scenario_dict(report: H2PerturbationSweepReport) -> dict[str, Any]:
    """Serialize an H2 perturbation sweep report with strict non-observational tags."""
    if not isinstance(report, H2PerturbationSweepReport):
        raise TypeError("report must be an H2PerturbationSweepReport")
    if report.provenance_tag != MODEL_SCENARIO_PROVENANCE:
        raise ValueError("report provenance_tag must be 'model_scenario'")
    return {
        "provenance_tag": MODEL_SCENARIO_PROVENANCE,
        "observational_claim": False,
        "sweep_executed": report.gate.passed,
        "gate": report.gate.to_dict(),
        "samples": [sample.to_dict() for sample in report.samples],
    }
