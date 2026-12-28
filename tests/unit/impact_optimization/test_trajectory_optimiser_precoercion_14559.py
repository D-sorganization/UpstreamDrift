"""SHOW-C3 (#14559): pre-coercion contracts for the trajectory optimiser.

Bools, strings, complex values and float-valued ints must fail closed at
construction/entry -- before any rollout -- instead of being silently
coerced (``True`` -> 1.0 torque, ``5.0`` knots, NaN warm start).  The
solution must also report its speed error against the matched-speed
target so "hold speed near the matched value" is auditable, not implied.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from scripts.ci.check_architecture_budget import (
    DEFAULT_CONFIG_PATH,
    analyze_python_file,
)
from src.shared.python.contracts import ContractViolationError
from src.shared.python.impact_optimization.impact_target import ImpactTarget
from src.shared.python.impact_optimization.physiological_envelope import (
    PhysiologicalEnvelope,
)
from src.shared.python.impact_optimization.trajectory_optimiser import (
    ImpactTolerance,
    OptimiserConfig,
    RolloutOutcome,
    solve_impact_trajectory,
)
from src.shared.python.impact_optimization.trust_region import TrustRegion

pytestmark = pytest.mark.unit

TIMES = np.linspace(0.0, 0.4, 11)
N = 2
BASE = np.stack([10.0 * TIMES, 5.0 * np.ones_like(TIMES)], axis=1)
ENVELOPE = PhysiologicalEnvelope(
    names=("J0", "J1"),
    tau_max_negative_nm=np.full(N, 5000.0),
    tau_max_positive_nm=np.full(N, 5000.0),
    rom_deg=np.tile([-np.inf, np.inf], (N, 1)),
    vel_max_deg_s=np.full(N, 2000.0),
    assumed_torque_slots=(),
    assumed_velocity_slots=(),
)


@dataclass(frozen=True)
class _Impact:
    face_deg: float | None
    path_deg: float | None
    aoa_deg: float
    speed_mph: float
    strike_offset_x_m: float | None = 0.0
    strike_offset_y_m: float | None = 0.0


class _CountingRollout:
    def __init__(self, speed_mph: float = 102.5) -> None:
        self.calls = 0
        self.speed_mph = speed_mph

    def __call__(self, tau: np.ndarray) -> RolloutOutcome:
        self.calls += 1
        return RolloutOutcome(
            impact=_Impact(0.1, -0.2, 0.3, self.speed_mph),
            torque_nm=tau,
            trajectory=np.cumsum(tau, axis=0) * 0.01,
        )


def _trust() -> TrustRegion:
    return TrustRegion(
        reference=np.zeros((TIMES.size, N)), weights=np.ones(N), radius=2000.0
    )


def _solve(rollout, **overrides):
    kwargs = {
        "rollout": rollout,
        "baseline_torque_nm": BASE,
        "times_s": TIMES,
        "target": ImpactTarget(speed_mph=100.0),
        "envelope": ENVELOPE,
        "trust_region": _trust(),
        "config": OptimiserConfig(n_knots=3, max_iterations=1),
    }
    kwargs.update(overrides)
    return solve_impact_trajectory(**kwargs)


@pytest.mark.parametrize("bad", [True, "0.5", 1 + 2j, None, float("nan")])
def test_tolerance_rejects_bool_and_wrong_types(bad) -> None:
    with pytest.raises((ValueError, ContractViolationError)):
        ImpactTolerance(face_deg=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "build",
    [
        lambda: OptimiserConfig(n_knots=True),
        lambda: OptimiserConfig(n_knots=5.0),
        lambda: OptimiserConfig(n_knots="5"),
        lambda: OptimiserConfig(seed=True),
        lambda: OptimiserConfig(seed=-1),
        lambda: OptimiserConfig(seed=1.5),
        lambda: OptimiserConfig(max_iterations=0),
        lambda: OptimiserConfig(max_iterations=2.0),
        lambda: OptimiserConfig(restarts=False),
        lambda: OptimiserConfig(restart_scale_nm=True),
        lambda: OptimiserConfig(trust_penalty_weight="1"),
        lambda: OptimiserConfig(tolerance=object()),
    ],
)
def test_config_rejects_bool_float_and_wrong_types(build) -> None:
    with pytest.raises((ValueError, ContractViolationError)):
        build()


def test_config_coerces_int_to_float_fields() -> None:
    cfg = OptimiserConfig(restart_scale_nm=0, trust_penalty_weight=1)
    assert isinstance(cfg.restart_scale_nm, float)
    assert isinstance(cfg.trust_penalty_weight, float)


@pytest.mark.parametrize(
    "overrides",
    [
        {"baseline_torque_nm": BASE.astype(bool)},
        {"baseline_torque_nm": BASE.astype(complex)},
        {"baseline_torque_nm": np.array([["x"] * N] * TIMES.size)},
        {"times_s": TIMES.astype(bool)},
        {"times_s": TIMES[:1]},
        {"times_s": np.array(1.0)},
        {"initial_knots": np.full((3, N), np.nan)},
        {"initial_knots": np.full((3, N), True)},
        {"rollout": 42},
        {"target": object()},
        {"envelope": object()},
        {"trust_region": object()},
        {"config": object()},
    ],
)
def test_solve_rejects_bad_inputs_before_rollout(overrides) -> None:
    rollout = _CountingRollout()
    with pytest.raises((ValueError, ContractViolationError)):
        _solve(rollout, **overrides) if "rollout" not in overrides else _solve(42)
    assert rollout.calls == 0


def test_solution_reports_speed_error_against_matched_target() -> None:
    sol = _solve(_CountingRollout(speed_mph=102.5))
    assert sol.speed_error_mph == pytest.approx(2.5)
    assert sol.tolerances_met is True


def test_solution_speed_error_is_nan_without_speed_target() -> None:
    sol = _solve(_CountingRollout(), target=ImpactTarget())
    assert math.isnan(sol.speed_error_mph)


def test_optimiser_module_stays_within_architecture_budget() -> None:
    """The entry guards must not push the solver past the repo's size budget."""
    root = Path(__file__).resolve().parents[3]
    budget = json.loads((root / DEFAULT_CONFIG_PATH).read_text(encoding="utf-8"))
    findings = analyze_python_file(
        root / "src/shared/python/impact_optimization/trajectory_optimiser.py",
        max_function_lines=budget["max_function_lines"],
        max_parameters=budget["max_parameters"],
    )
    assert [finding.format(root) for finding in findings] == []


def test_solve_rejects_a_wrong_type_before_a_bad_array() -> None:
    with pytest.raises(ContractViolationError, match="target must be an ImpactTarget"):
        _solve(_CountingRollout(), target=object(), times_s=TIMES[:1])
