"""Integration schedules retain the engine clock at its native precision."""

import math
from types import SimpleNamespace

import pytest

from src.shared.python.engine_core.simulation_timing import compute_simulation_timing


@pytest.mark.unit
@pytest.mark.parametrize(
    ("duration", "dt", "variable", "count", "remainder"),
    [
        (1 / 60, 1 / 240, True, 4, False),
        (0.02, 1 / 240, False, 4, False),
        (1 / 60, 0.005, True, 4, True),
        (2.75e-13, 1e-13, True, 3, True),
        (2.75e-13, 1e-13, False, 2, False),
        (0.29, 0.01, False, 29, False),
    ],
)
def test_horizon_follows_executed_steps(
    duration: float, dt: float, variable: bool, count: int, remainder: bool
) -> None:
    engine = SimpleNamespace(
        capabilities=SimpleNamespace(supports_variable_step=variable)
    )
    plan = compute_simulation_timing(duration, dt, engine=engine)

    assert plan.step_count == len(plan.step_sizes) == count
    assert plan.retained_samples == count + 1
    assert plan.has_remainder_step is remainder
    assert plan.integrated_duration == math.fsum(plan.step_sizes)
    assert plan.integrated_duration > 0
    if remainder:
        assert plan.remainder_dt == plan.step_sizes[-1]
        assert 0 < plan.step_sizes[-1] < dt
    else:
        assert plan.remainder_dt is None
        assert plan.step_sizes == (dt,) * count
    if variable or plan.is_divisible:
        assert abs(plan.integrated_duration - duration) <= math.ulp(duration)
    else:
        assert 0 < duration - plan.integrated_duration < dt


@pytest.mark.unit
@pytest.mark.parametrize(
    ("duration", "dt"),
    [
        (True, 0.5),
        (2, True),
        (10**400, 1),
        (1, 10**400),
        (1, 5e-324),
        (1, 1e-30),
        (math.inf, 1),
        (1, math.nan),
    ],
)
def test_invalid_or_unrepresentable_clock_is_a_value_error(
    duration: float, dt: float
) -> None:
    with pytest.raises(ValueError):
        compute_simulation_timing(duration, dt)
