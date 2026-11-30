"""Staged torque-driven forward dynamics parity gate for OpenSim Track A4 (#15793).

Pure Python + NumPy (no ``import opensim`` required).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from typing import Any, Final

import numpy as np
import numpy.typing as npt
from numpy.typing import NDArray

from src.config.parity_tolerances_loader import require_within_registered_budget

STAGE_ORDER: Final[tuple[str, ...]] = (
    "free_motion",
    "two_hand_closed_grip",
    "flexible_shaft",
    "ground_contact",
)
STATUS_PASSED, STATUS_FAILED, STATUS_BLOCKED = "passed", "failed", "blocked_by_upstream"
IMPULSE_REF_FLOOR_NS: Final[float] = 1e-12

#: The A4 thresholds that have a record in ``parity_tolerances.yaml``, as
#: ``(budget, bound, unit_scale)``, where ``unit_scale`` moves the recorded
#: unit into the one this gate holds (millimetres and milliradians into metres
#: and radians). ``free_motion_qd_rms_rad_s`` is unrecorded, so it stays
#: caller-adjustable instead of borrowing an unrelated budget.
_REGISTERED_BUDGETS: Final[dict[str, tuple[str, str, float]]] = {
    "free_motion_q_rms_rad": ("prescribed_kinematics", "angular_error_mrad", 1e-3),
    "grip_closure_m": ("grip_flexible_shaft", "loop_closure_mm", 1e-3),
    "shaft_tip_deflection_m": ("grip_flexible_shaft", "tip_deflection_mm", 1e-3),
    "modal_frequency_rel_error": (
        "grip_flexible_shaft",
        "modal_frequency_relative_error",
        1.0,
    ),
    "foot_impulse_rel_error": ("ground_contact", "net_impulse_relative_error", 1.0),
    "cop_rms_m": ("ground_contact", "cop_rms_mm", 1e-3),
    "vertical_load_threshold_n": ("ground_contact", "vertical_load_threshold_n", 1.0),
}


@dataclass(frozen=True)
class ForwardDynamicsTolerances:
    """Acceptance thresholds for the four sequenced Track A4 parity stages."""

    free_motion_q_rms_rad: float = 1e-3
    free_motion_qd_rms_rad_s: float = 1e-2
    grip_closure_m: float = 1e-3
    shaft_tip_deflection_m: float = 2e-3
    modal_frequency_rel_error: float = 0.01
    foot_impulse_rel_error: float = 0.03
    cop_rms_m: float = 1e-2
    vertical_load_threshold_n: float = 20.0

    def __post_init__(self) -> None:
        """Require every threshold finite, positive, and inside its record."""
        for f in fields(self):
            val = getattr(self, f.name)
            bad = isinstance(val, bool) or not isinstance(val, (int, float))
            if bad or not math.isfinite(float(val)) or float(val) <= 0.0:
                raise ValueError(f"{f.name} must be finite and > 0, got {val!r}")
            if f.name in _REGISTERED_BUDGETS:
                budget, bound, unit_scale = _REGISTERED_BUDGETS[f.name]
                require_within_registered_budget(
                    val,
                    budget,
                    bound,
                    unit_scale=unit_scale,
                    parameter=f.name,
                )


@dataclass(frozen=True)
class StageParityOutcome:
    """Parity result for one stage of the Track A4 forward-dynamics sequence."""

    stage: str
    status: str
    passed: bool
    metrics: dict[str, float] = field(default_factory=dict)
    violations: tuple[str, ...] = ()


@dataclass(frozen=True)
class ForwardDynamicsStageInputs:
    """Aligned MuJoCo reference and OpenSim forward-dynamics outputs for A4."""

    ref_q: npt.ArrayLike
    sim_q: npt.ArrayLike
    ref_qd: npt.ArrayLike
    sim_qd: npt.ArrayLike
    grip_closure_residuals_m: npt.ArrayLike
    ref_tip_deflection_m: npt.ArrayLike
    sim_tip_deflection_m: npt.ArrayLike
    ref_modal_frequencies_hz: npt.ArrayLike
    sim_modal_frequencies_hz: npt.ArrayLike
    dt_s: float
    ref_foot_vertical_forces_n: Mapping[str, npt.ArrayLike]
    sim_foot_vertical_forces_n: Mapping[str, npt.ArrayLike]
    ref_cop_m: npt.ArrayLike
    sim_cop_m: npt.ArrayLike


@dataclass(frozen=True)
class ForwardDynamicsParityReport:
    """Fail-closed sequenced parity report across all four Track A4 stages."""

    passed: bool
    stages: tuple[StageParityOutcome, ...]
    stage_map: dict[str, StageParityOutcome] = field(default_factory=dict)
    failed_stage: str | None = None
    violations: tuple[str, ...] = ()


_StageFn = Callable[
    [ForwardDynamicsStageInputs, ForwardDynamicsTolerances], StageParityOutcome
]


def _coerce_pair(
    ref_data: Any, sim_data: Any, label: str
) -> tuple[NDArray[np.float64], NDArray[np.float64], str | None]:
    """Convert paired reference and simulated inputs into aligned float64 arrays."""
    empty = np.empty(0, dtype=np.float64)
    r_a, s_a = (
        np.asarray(ref_data, dtype=np.float64),
        np.asarray(sim_data, dtype=np.float64),
    )
    if r_a.shape != s_a.shape or r_a.size == 0:
        return empty, empty, f"shape_mismatch:{label}"
    if not (np.all(np.isfinite(r_a)) and np.all(np.isfinite(s_a))):
        return empty, empty, f"non_finite_values:{label}"
    return r_a, s_a, None


def _rms(values: NDArray[np.float64]) -> float:
    """Return the root-mean-square magnitude of ``values``."""
    return float(np.sqrt(np.mean(values * values)))


def _max_norm(arr: NDArray[np.float64]) -> float:
    """Return max Euclidean norm for 3-vector arrays or max absolute value."""
    norms = (
        np.linalg.norm(arr, axis=-1) if arr.ndim >= 2 and arr.shape[-1] == 3 else arr
    )
    return float(np.max(np.abs(norms)))


def _make_outcome(
    stage: str, metrics: dict[str, float], violations: list[str]
) -> StageParityOutcome:
    """Build a pass/fail ``StageParityOutcome`` from metrics and violation codes."""
    v_tup = tuple(violations)
    passed = not v_tup
    return StageParityOutcome(
        stage, STATUS_PASSED if passed else STATUS_FAILED, passed, metrics, v_tup
    )


def _eval_free_motion(
    inputs: ForwardDynamicsStageInputs, tol: ForwardDynamicsTolerances
) -> StageParityOutcome:
    """Stage 1: evaluate unconstrained free-motion q and qd RMS parity."""
    ref_q, sim_q, err_q = _coerce_pair(inputs.ref_q, inputs.sim_q, "q")
    ref_qd, sim_qd, err_qd = _coerce_pair(inputs.ref_qd, inputs.sim_qd, "qd")
    viols = [e for e in (err_q, err_qd) if e is not None]
    if viols:
        return _make_outcome("free_motion", {}, viols)
    q_rms, qd_rms = _rms(sim_q - ref_q), _rms(sim_qd - ref_qd)
    if q_rms > tol.free_motion_q_rms_rad:
        viols.append("q_rms_exceeded")
    if qd_rms > tol.free_motion_qd_rms_rad_s:
        viols.append("qd_rms_exceeded")
    return _make_outcome(
        "free_motion", {"q_rms_rad": q_rms, "qd_rms_rad_s": qd_rms}, viols
    )


def _eval_two_hand_grip(
    inputs: ForwardDynamicsStageInputs, tol: ForwardDynamicsTolerances
) -> StageParityOutcome:
    """Stage 2: evaluate two-hand closed-grip closure error <= 1 mm."""
    arr = np.asarray(inputs.grip_closure_residuals_m, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return _make_outcome(
            "two_hand_closed_grip", {}, ["non_finite_values:grip_closure"]
        )
    max_err = _max_norm(arr)
    viols = ["grip_closure_exceeded"] if max_err > tol.grip_closure_m else []
    return _make_outcome("two_hand_closed_grip", {"max_grip_closure_m": max_err}, viols)


def _validate_modal_freqs(
    ref_f: NDArray[np.float64], sim_f: NDArray[np.float64]
) -> str | None:
    """Validate that the first two modal frequencies exist, are finite, and > 0."""
    if ref_f.ndim != 1 or sim_f.ndim != 1 or ref_f.size < 2 or sim_f.size < 2:
        return "insufficient_modal_frequencies"
    if not (np.all(np.isfinite(ref_f[:2])) and np.all(np.isfinite(sim_f[:2]))):
        return "non_finite_values:modal_frequencies"
    if np.any(ref_f[:2] <= 0.0):
        return "non_positive_reference_modal_frequency"
    if np.any(sim_f[:2] <= 0.0):
        return "non_positive_simulated_modal_frequency"
    return None


def _eval_flexible_shaft(
    inputs: ForwardDynamicsStageInputs, tol: ForwardDynamicsTolerances
) -> StageParityOutcome:
    """Stage 3: evaluate flexible-shaft tip deflection and first-two-mode parity."""
    ref_tip, sim_tip, err_tip = _coerce_pair(
        inputs.ref_tip_deflection_m, inputs.sim_tip_deflection_m, "tip_deflection"
    )
    ref_f = np.asarray(inputs.ref_modal_frequencies_hz, dtype=np.float64)
    sim_f = np.asarray(inputs.sim_modal_frequencies_hz, dtype=np.float64)
    err_freq = _validate_modal_freqs(ref_f, sim_f)
    viols = [e for e in (err_tip, err_freq) if e is not None]
    if viols:
        return _make_outcome("flexible_shaft", {}, viols)

    max_tip = _max_norm(sim_tip - ref_tip)
    max_freq_rel = float(np.max(np.abs(sim_f[:2] - ref_f[:2]) / ref_f[:2]))
    if max_tip > tol.shaft_tip_deflection_m:
        viols.append("tip_deflection_exceeded")
    if max_freq_rel > tol.modal_frequency_rel_error:
        viols.append("modal_frequency_exceeded")
    metrics = {
        "max_tip_deflection_error_m": max_tip,
        "max_modal_freq_rel_error": max_freq_rel,
    }
    return _make_outcome("flexible_shaft", metrics, viols)


def _compute_foot_impulses(
    inputs: ForwardDynamicsStageInputs, dt_s: float
) -> tuple[float, NDArray[np.float64] | None, list[str]]:
    """Compute max per-foot net impulse relative error and total reference Fz."""
    ref_map, sim_map = (
        inputs.ref_foot_vertical_forces_n,
        inputs.sim_foot_vertical_forces_n,
    )
    keys = tuple(sorted(ref_map))
    if not keys or keys != tuple(sorted(sim_map)):
        return math.nan, None, ["foot_key_mismatch:ground_contact"]

    viols: list[str] = []
    max_rel = 0.0
    ref_total_fz: NDArray[np.float64] | None = None
    for foot in keys:
        r_f, s_f, err = _coerce_pair(ref_map[foot], sim_map[foot], f"foot_fz:{foot}")
        if err is not None or r_f.ndim != 1:
            viols.append(err or f"shape_mismatch:foot_fz:{foot}")
            continue
        if ref_total_fz is None:
            ref_total_fz = np.zeros_like(r_f)
        elif r_f.shape != ref_total_fz.shape:
            viols.append(f"shape_mismatch:foot_fz:{foot}")
            continue
        ref_total_fz += r_f
        ref_imp, sim_imp = float(np.sum(r_f) * dt_s), float(np.sum(s_f) * dt_s)
        if abs(ref_imp) <= IMPULSE_REF_FLOOR_NS:
            viols.append(f"zero_reference_impulse:{foot}")
            continue
        max_rel = max(max_rel, abs(sim_imp - ref_imp) / abs(ref_imp))
    return max_rel, ref_total_fz, viols


def _eval_ground_contact(
    inputs: ForwardDynamicsStageInputs, tol: ForwardDynamicsTolerances
) -> StageParityOutcome:
    """Stage 4: evaluate per-foot net impulse and loaded CoP RMS parity."""
    dt_raw = inputs.dt_s
    bad_dt = isinstance(dt_raw, bool) or not isinstance(dt_raw, (int, float))
    if bad_dt or not math.isfinite(float(dt_raw)) or float(dt_raw) <= 0.0:
        return _make_outcome("ground_contact", {}, ["invalid_dt_s"])

    max_imp_rel, ref_total_fz, viols = _compute_foot_impulses(inputs, float(dt_raw))
    ref_cop, sim_cop, err_cop = _coerce_pair(inputs.ref_cop_m, inputs.sim_cop_m, "cop")
    if err_cop is not None:
        viols.append(err_cop)
    if viols or ref_total_fz is None:
        return _make_outcome("ground_contact", {}, viols)
    bad_cop = ref_cop.ndim != 2 or ref_cop.shape[0] != ref_total_fz.shape[0]
    if bad_cop or ref_cop.shape[1] not in (2, 3):
        return _make_outcome("ground_contact", {}, ["shape_mismatch:cop"])

    loaded = ref_total_fz >= tol.vertical_load_threshold_n
    if not np.any(loaded):
        return _make_outcome("ground_contact", {}, ["no_loaded_cop_samples"])
    cop_rms = _rms(np.linalg.norm(sim_cop[loaded] - ref_cop[loaded], axis=-1))
    if max_imp_rel > tol.foot_impulse_rel_error:
        viols.append("foot_impulse_exceeded")
    if cop_rms > tol.cop_rms_m:
        viols.append("cop_rms_exceeded")
    metrics = {"max_foot_impulse_rel_error": max_imp_rel, "cop_rms_m": cop_rms}
    return _make_outcome("ground_contact", metrics, viols)


_STAGE_EVALUATORS: Final[tuple[tuple[str, _StageFn], ...]] = (
    ("free_motion", _eval_free_motion),
    ("two_hand_closed_grip", _eval_two_hand_grip),
    ("flexible_shaft", _eval_flexible_shaft),
    ("ground_contact", _eval_ground_contact),
)


def evaluate_forward_dynamics_parity(
    inputs: ForwardDynamicsStageInputs,
    *,
    tolerances: ForwardDynamicsTolerances | None = None,
) -> ForwardDynamicsParityReport:
    """Evaluate all four Track A4 stages in strict sequence, failing closed."""
    tol = tolerances or ForwardDynamicsTolerances()
    outcomes: list[StageParityOutcome] = []
    failed_stage: str | None = None

    for stage_name, evaluator in _STAGE_EVALUATORS:
        if failed_stage is not None:
            blk = (f"blocked_by:{failed_stage}",)
            outcomes.append(
                StageParityOutcome(stage_name, STATUS_BLOCKED, False, {}, blk)
            )
            continue
        outcome = evaluator(inputs, tol)
        outcomes.append(outcome)
        if not outcome.passed:
            failed_stage = stage_name

    stage_map = {out.stage: out for out in outcomes}
    all_violations = tuple(v for out in outcomes for v in out.violations)
    return ForwardDynamicsParityReport(
        failed_stage is None, tuple(outcomes), stage_map, failed_stage, all_violations
    )
