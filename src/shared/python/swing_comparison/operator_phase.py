"""Shared event grid and quintic windows for the swing family operators."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]
TARGET_LINE = (0.0, -1.0, 0.0)  # ADR-0041, world Z up


def finite_array(values: ArrayLike, shape: tuple[int, ...]) -> Array:
    """Require real finite channels with the exact sample and coordinate axes."""
    raw = np.asarray(values)
    if raw.dtype.kind not in "fiu" or raw.shape != shape:
        raise ValueError(f"Expected real data of shape {shape}")
    result = np.asarray(raw, dtype=float)
    if not np.isfinite(result).all():
        raise ValueError("All coordinates must be finite")
    return result


def unit_axis(target_line: ArrayLike) -> Array:
    """Normalize a direction without squaring large components."""
    axis = finite_array(target_line, (3,))
    scale = float(np.max(np.abs(axis)))
    if not scale:
        raise ValueError("The target line must have a direction")
    scaled = axis / scale
    return scaled / math.hypot(*scaled)


def ramp(t: Array, start: float, end: float) -> Array:
    """Clamped quintic with zero first and second derivatives at both ends."""
    if not 0 <= start < end <= 1:
        raise ValueError("Expected increasing boundaries in normalized phase")
    u = (np.clip(t, start, end) - start) / (end - start)
    # Evaluate near the closest endpoint to avoid cancellation.
    x = np.minimum(u, 1 - u)
    y = x**3 * (10 + x * (6 * x - 15))
    return np.where(u <= 0.5, y, 1 - y)


@dataclass(frozen=True, slots=True)
class SwingPhases:
    """One normalized sample grid with address at zero and finish at one."""

    phase: Array
    top: int
    impact: int

    def __post_init__(self) -> None:
        t = finite_array(self.phase, (np.size(self.phase),)).copy()
        if (
            any(
                isinstance(i, bool) or not isinstance(i, int)
                for i in (self.top, self.impact)
            )
            or not 0 < self.top < self.impact < t.size
            or t[0] != 0
            or t[-1] != 1
            or np.any(np.diff(t) <= 0)
        ):
            raise ValueError(
                "Expected ordered address, top and impact on a strict [0,1] grid"
            )
        t.flags.writeable = False
        object.__setattr__(self, "phase", t)

    def window(self) -> Array:
        """Rise to one at the top, then return to zero at impact."""
        t = self.phase
        top, impact = t[self.top], t[self.impact]
        return np.where(t <= top, ramp(t, 0, top), ramp(impact - t, 0, impact - top))
