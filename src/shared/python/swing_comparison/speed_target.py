"""Bracketed tempo search for a flexible-shaft replay (#17875)."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isclose, isfinite
from typing import Annotated

from pydantic import ConfigDict, Field, validate_call
from scipy.optimize import brentq

from src.shared.python.swing_comparison.variation import (
    MAX_CHS_MPH,
    SwingVariationBundle,
    ValidityStatus,
)

SPEED_TOLERANCE_MPH = 0.1
_Positive = Annotated[float, Field(gt=0)]
Replay = Callable[[float, float], SwingVariationBundle]


@dataclass(frozen=True)
class SpeedTargetResult:
    """Accepted tempo, coarse check and the unmodified refined replay record."""

    tempo_scale: float
    coarse_chs_mph: float
    timestep_s: float
    bundle: SwingVariationBundle


def _checked_trial(bundle: SwingVariationBundle) -> tuple[float, SwingVariationBundle]:
    """Validate the entire v1 solution, including copies made without validation."""
    if not isinstance(bundle, SwingVariationBundle):
        raise ValueError("Replay must return a swing variation bundle")
    checked = SwingVariationBundle.model_validate(bundle.model_dump(warnings=False))
    if checked.validity == ValidityStatus.SOLVER_FAILED:
        raise ValueError(f"Replay failed: {checked.failure_reason}")
    if checked.source == "measured" or checked.achieved_chs_mph is None:
        raise ValueError("Expected a replay with solved pre-contact speed")
    return checked.achieved_chs_mph, checked


@validate_call(config=ConfigDict(strict=True, allow_inf_nan=False))
def target_speed(
    replay: Replay,
    *,
    bracket: tuple[_Positive, _Positive],
    timestep_s: _Positive,
    target_chs_mph: Annotated[float, Field(gt=0, le=MAX_CHS_MPH)] = 125.0,
) -> SpeedTargetResult:
    """Find a tempo whose measured pre-contact speed survives timestep halving.

    replay(tempo_scale, timestep_s) must solve the same flexible-shaft path
    from consistent initial conditions, detecting impact on every call.
    A synthetic replay retains fixture provenance. Exceptions abort the search.
    """
    low, high = bracket
    refined_step = timestep_s / 2
    if low >= high or refined_step == 0:
        raise ValueError("Expected an increasing tempo bracket and a refinable step")

    reference: SwingVariationBundle | None = None
    clock: tuple[float, ...] = ()

    def trial(alpha: float, dt: float) -> tuple[float, SwingVariationBundle]:
        nonlocal reference, clock
        speed, bundle = _checked_trial(replay(alpha, dt))
        elapsed = tuple(
            (s.time_s - bundle.samples[0].time_s) * alpha for s in bundle.samples
        )
        if not all(isfinite(t) for t in elapsed) or elapsed[1] <= 0:
            raise ValueError("Invalid tempo-normalized clock")
        if reference is None:
            reference, clock = bundle, elapsed
        elif (
            bundle.baseline_id != reference.baseline_id
            or bundle.shaft_model_id != reference.shaft_model_id
            or bundle.arc_length_scale != reference.arc_length_scale
            or bundle.source != reference.source
            or bundle.top_index != reference.top_index
            or bundle.samples[0].dimensions()[1] != reference.samples[0].dimensions()[1]
            or len(bundle.samples) != len(reference.samples)
            or any(
                new.phase != old.phase or new.body_q != old.body_q
                for new, old in zip(bundle.samples, reference.samples, strict=True)
            )
        ):
            raise ValueError("Replay changed baseline, shaft, path, arc or source")
        elif any(
            not isclose(t, base, rel_tol=1e-12)
            for t, base in zip(elapsed, clock, strict=True)
        ):
            raise ValueError("Replay clock does not follow the requested tempo")
        return speed, bundle

    speeds: dict[float, float] = {}

    def residual(alpha: float) -> float:
        if alpha not in speeds:
            speeds[alpha] = trial(alpha, timestep_s)[0]
        return speeds[alpha] - target_chs_mph

    left, right = residual(low), residual(high)
    if (left < 0 and right < 0) or (left > 0 and right > 0):
        raise ValueError("Tempo bracket does not straddle the target speed")
    alpha = float(brentq(residual, low, high))
    coarse = speeds[alpha]
    if abs(coarse - target_chs_mph) > SPEED_TOLERANCE_MPH:
        raise ValueError("Tempo search converged without reaching the target speed")

    fine, bundle = trial(alpha, refined_step)
    if max(abs(fine - coarse), abs(fine - target_chs_mph)) > SPEED_TOLERANCE_MPH:
        raise ValueError("Speed missed the target or drifted under timestep refinement")
    return SpeedTargetResult(alpha, coarse, refined_step, bundle)
