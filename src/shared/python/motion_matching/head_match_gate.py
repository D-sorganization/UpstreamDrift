"""Head-orientation gates for a fit to an estimated-joint-centre capture.

Position gates miss a head that turns with the trunk: the skull is small, so a
40 degree yaw error moves each face point only a few centimetres. Two gates see
it. ``head_fit`` limits the angle between the model head and the best rigid
rotation of the capture's own head points. ``head_turn`` asks whether the model
reproduces the head's turn relative to the shoulders between swing events.

All limits are provisional screening values (#18192). The head points are
themselves an estimate and are also fitted, so a pass means the head follows the
capture, never that it matches the golfer. Angles are in degrees.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.shared.python.motion_matching.capture_match_gates import Verdict

Array = NDArray[np.float64]


@dataclass(frozen=True)
class HeadLimits:
    """Provisional screening limits; see the module docstring."""

    rms_deg: float = 6.0
    p95_deg: float = 12.0
    gain_tolerance: float = 0.25
    gain_tolerance_cap: float = 0.40
    judged_turn_deg: float = 20.0
    small_turn_deg: float = 10.0
    small_turn_min_gain: float = 0.5

    def __post_init__(self) -> None:
        if min(vars(self).values()) <= 0:
            raise ValueError("Head limits must be positive")
        if self.small_turn_deg > self.judged_turn_deg:
            raise ValueError("The small-turn limit must not exceed the judged turn")


@dataclass(frozen=True)
class TurnCheck:
    """Head-against-shoulder turn between two events, capture against model."""

    start: str
    stop: str
    capture_deg: float
    model_deg: float
    uncertainty_deg: float
    verdict: Verdict | None  # None: too small a turn to judge

    @property
    def gain(self) -> float:
        """Share of the capture's turn that the model reproduces."""
        return self.model_deg / self.capture_deg


def rms(values: Array) -> float:
    """Root mean square."""
    return float(np.sqrt(np.mean(np.square(values))))


def head_fit_verdict(error_deg: Array, limits: HeadLimits | None = None) -> Verdict:
    """Pass when the orientation error meets both the RMS and the P95 limit."""
    limits = limits or HeadLimits()
    error = np.asarray(error_deg, dtype=float)
    if error.ndim != 1 or not len(error) or not np.isfinite(error).all():
        raise ValueError("Need one finite head error per frame")
    ok = rms(error) <= limits.rms_deg and np.percentile(error, 95) <= limits.p95_deg
    return Verdict.PASS if ok else Verdict.FAIL


def _judge(
    change: float, model: float, spread: float, limits: HeadLimits
) -> Verdict | None:
    size = abs(change)
    if size < limits.small_turn_deg:
        return None
    if spread > size / 2:
        return Verdict.INCONCLUSIVE
    gain = model / change
    if size < limits.judged_turn_deg:
        return Verdict.PASS if gain >= limits.small_turn_min_gain else Verdict.FAIL
    slack = min(max(limits.gain_tolerance, spread / size), limits.gain_tolerance_cap)
    return Verdict.PASS if abs(gain - 1.0) <= slack else Verdict.FAIL


def turn_checks(
    capture_deg: Array,
    model_deg: Array,
    events: Mapping[str, int],
    uncertainty_deg: float,
    spans: Sequence[tuple[str, str]] = (("P1", "P4"), ("P4", "P7"), ("P7", "P9")),
    limits: HeadLimits | None = None,
) -> list[TurnCheck]:
    """Compare head-minus-shoulder yaw changes over ``spans`` of events.

    ``uncertainty_deg`` is the 95 % uncertainty of one such change in the
    capture. It widens the tolerance up to a cap, and makes the verdict
    inconclusive once it exceeds half the observed change.
    """
    limits = limits or HeadLimits()
    capture, model = (np.asarray(x, dtype=float) for x in (capture_deg, model_deg))
    if capture.shape != model.shape or capture.ndim != 1:
        raise ValueError("Capture and model turns must be equal-length series")
    if not np.isfinite(uncertainty_deg) or uncertainty_deg < 0:
        raise ValueError("Uncertainty must be finite and non-negative")
    out = []
    for a, b in spans:
        if a not in events or b not in events:
            continue
        i, j = events[a], events[b]
        c, m = float(capture[j] - capture[i]), float(model[j] - model[i])
        out.append(
            TurnCheck(
                a, b, c, m, uncertainty_deg, _judge(c, m, uncertainty_deg, limits)
            )
        )
    return out


def turn_verdict(checks: Sequence[TurnCheck]) -> Verdict:
    """Fail if any judged turn fails; inconclusive if none can be judged."""
    judged = [c.verdict for c in checks if c.verdict is not None]
    if Verdict.FAIL in judged:
        return Verdict.FAIL
    if not judged or Verdict.INCONCLUSIVE in judged:
        return Verdict.INCONCLUSIVE
    return Verdict.PASS
