"""Simulation timing policy and step schedule planning (R11).

Defines unified endpoint-inclusive sampling, step schedules, remainder step
handling, and truthful horizon calculation across REST and WebSocket simulations.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Any

from src.shared.python.logging_pkg.logging_config import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class SimulationTimingPlan:
    """Immutable plan for simulation integration steps and sampling clocks.

    Attributes:
        requested_duration: Horizon in seconds requested by caller.
        timestep: Base integration timestep in seconds.
        step_count: Total number of discrete integration steps to execute.
        step_sizes: Sequence of timestep sizes (dt) for each integration step.
        integrated_duration: Truthful total simulated time (sum of step_sizes).
        retained_samples: Total state samples retained (step_count + 1 for endpoint-inclusive).
        has_remainder_step: True if a fractional final step is executed.
        remainder_dt: Size of fractional final step in seconds, if applicable.
        is_divisible: True if requested_duration is an integer multiple of timestep.
        sampling_policy: Identifier for sampling convention ('endpoint_inclusive').
    """

    requested_duration: float
    timestep: float
    step_count: int
    step_sizes: tuple[float, ...]
    integrated_duration: float
    retained_samples: int
    has_remainder_step: bool
    remainder_dt: float | None
    is_divisible: bool
    sampling_policy: str = "endpoint_inclusive"

    def __iter__(self):
        yield self.timestep
        yield self.step_count
        yield self.retained_samples


def engine_supports_variable_step(engine: Any) -> bool:
    """Return whether a physics engine or backend supports variable-sized integration steps.

    Args:
        engine: Physics engine, backend, or adapter instance.

    Returns:
        True if the engine can accept variable dt in step(dt), False otherwise.
    """
    if engine is None:
        return True

    # Check explicit attribute on engine
    if hasattr(engine, "supports_variable_step"):
        return bool(engine.supports_variable_step)

    # Check backend capabilities
    caps = getattr(engine, "capabilities", None)
    if caps is not None and hasattr(caps, "supports_variable_step"):
        return bool(caps.supports_variable_step)

    # Default to True for known dynamic engines
    return True


def _positive_seconds(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be finite and numeric")
    try:
        seconds = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(seconds):
        raise ValueError(f"{name} must be finite, got {seconds!r}")
    if seconds <= 0:
        raise ValueError(f"{name} must be positive, got {seconds!r}")
    return seconds


def compute_simulation_timing(
    duration: float,
    timestep: float,
    allow_remainder_step: bool = True,
    engine: Any = None,
) -> SimulationTimingPlan:
    """Compute an exact, truthful step schedule for a simulation horizon.

    Handles floating-point boundaries, non-divisible durations, sub-step horizons,
    and engine step capabilities without silently relabeling state times.

    Args:
        duration: Requested simulation horizon in seconds (> 0).
        timestep: Base integration step size in seconds (> 0).
        allow_remainder_step: Whether fractional remainder steps are permitted.
        engine: Optional physics engine to probe for variable step support.

    Returns:
        SimulationTimingPlan containing exact step sizes, truthful integrated horizon,
        and sample counts.

    Raises:
        ValueError: If duration or timestep are non-positive or non-finite.
    """
    duration = _positive_seconds(duration, "Duration")
    timestep = _positive_seconds(timestep, "Timestep")
    if timestep > duration:
        raise ValueError(f"Timestep ({timestep}) must not exceed duration ({duration})")

    ratio = duration / timestep
    if not math.isfinite(ratio) or ratio >= sys.maxsize:
        raise ValueError("Step count exceeds the representable schedule length")

    # Use a relative comparison so changing the clock scale cannot erase
    # a genuine fractional step. Round only the candidate number of steps.
    nearest = round(ratio)
    divisible = math.isclose(nearest * timestep, duration, rel_tol=1e-9)
    full_steps = nearest if divisible else math.floor(ratio)
    step_sizes = (timestep,) * full_steps
    remainder = None
    if not divisible and allow_remainder_step and engine_supports_variable_step(engine):
        remainder = duration - full_steps * timestep
        step_sizes += (remainder,)

    return SimulationTimingPlan(
        requested_duration=duration,
        timestep=timestep,
        step_count=len(step_sizes),
        step_sizes=step_sizes,
        integrated_duration=math.fsum(step_sizes),
        retained_samples=len(step_sizes) + 1,
        has_remainder_step=remainder is not None,
        remainder_dt=remainder,
        is_divisible=divisible,
    )
