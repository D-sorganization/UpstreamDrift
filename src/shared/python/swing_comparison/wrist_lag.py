"""Local wrist lag, release clock and measured diagnostics (#17883)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import CubicSpline

from .operator_phase import Array, SwingPhases, finite_array, ramp
from .swing_family import AchievedParams

# Kinematic preset: 12 degrees of extra lag delays the source by at most
# one tenth of the downswing. A measured timing prescription can override it.
_SHIFT_PER_DEG = 0.1 / 12
_MAX_WINDOW_SLOPE = 2 * 1.875  # two half-interval quintics


@dataclass(frozen=True, slots=True)
class WristLag:
    """A modified hinge channel and the source phases sampled for that channel."""

    ulnar_deviation_rad: Array
    source_phase: Array


def apply_wrist_lag(
    phases: SwingPhases,
    ulnar_deviation_rad: ArrayLike,
    *,
    lag_delta_deg: float,
    release_shift_fraction: float | None = None,
) -> WristLag:
    """Increase radial cock for positive lag and delay release locally.

    Ulnar deviation is positive per the ISB wrist interface. A positive shift
    samples earlier wrist motion. All other channels retain the original clock.
    """
    t = phases.phase
    hinge = finite_array(ulnar_deviation_rad, t.shape)
    delta = float(finite_array(lag_delta_deg, ()))
    fraction = (
        _SHIFT_PER_DEG * delta
        if release_shift_fraction is None
        else float(finite_array(release_shift_fraction, ()))
    )
    if abs(fraction) * _MAX_WINDOW_SLOPE >= 1:
        raise ValueError("Release warp must have strictly positive phase derivative")

    source, result = t.copy(), hinge.copy()
    if fraction:
        if phases.impact - phases.top < 2:
            raise ValueError("Release warp requires an interior downswing sample")
        a, b = t[phases.top], t[phases.impact]
        active = slice(phases.top + 1, phases.impact)
        u = (t[active] - a) / (b - a)
        bump = ramp(np.minimum(u, 1 - u), 0, 0.5)
        source[active] -= fraction * (b - a) * bump
        if np.any(np.diff(source) <= 0):
            raise ValueError("Release warp lost phase ordering")
        result[active] = CubicSpline(t, hinge, extrapolate=False)(source[active])
    if delta:
        result -= np.deg2rad(delta) * phases.window()
    if not np.isfinite(result).all():
        raise ValueError("Non-finite warped wrist angle")
    return WristLag(result, source)


def measure_lag(
    phases: SwingPhases,
    baseline_rad: ArrayLike,
    achieved_rad: ArrayLike,
    *,
    wrist_torque_nm: ArrayLike | None = None,
) -> AchievedParams:
    """Measure the actual downswing peak and first half-release after that peak.

    Pass the projected channel when available. Torque requires a separate
    dynamics result synchronized to the same grid. Never infer it from kinematics.
    """
    t = phases.phase
    base = finite_array(baseline_rad, t.shape)
    hinge = finite_array(achieved_rad, t.shape)
    span = slice(phases.top, phases.impact + 1)
    peak = phases.top + int(np.argmin(hinge[span]))
    low, finish = hinge[peak], hinge[phases.impact]
    peak_phase = release = None
    if low < finish:
        peak_phase = float(t[peak])
        halfway = low / 2 + finish / 2
        i = (
            peak
            + 1
            + int(np.flatnonzero(hinge[peak + 1 : phases.impact + 1] >= halfway)[0])
        )
        release = float(np.interp(halfway, hinge[i - 1 : i + 1], t[i - 1 : i + 1]))
    torque = None
    if wrist_torque_nm is not None:
        torque = float(np.max(np.abs(finite_array(wrist_torque_nm, t.shape))))
    return AchievedParams(
        lag_delta_deg=float(np.rad2deg(np.min(base[span]) - low)),
        achieved_peak_lag_phase=peak_phase,
        achieved_release_phase=release,
        peak_wrist_torque_nm=torque,
    )
