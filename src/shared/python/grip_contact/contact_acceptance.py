"""Amplitude-thresholded chatter gate for unilateral compliant contact (#16112).

The epic's chatter gate is amplitude-thresholded: during settled hold, the
oscillation amplitude is measured as a fraction of the static hold force.
:func:`~src.shared.python.grip_contact.topology_contact.evaluate_pair_chatter`
answers a different question by counting contact on/off transitions; a pair can
flicker between two large forces without ever separating, or swing by most of
its hold force without crossing zero. This module is the amplitude gate, kept
separate so both readings are reported side by side.

The input is one pair's normal force sampled at a fixed timestep. The settled
window is the tail of the record after the transient; the hold force is its
mean and the amplitude is half its peak-to-peak range. A constant preload has
zero amplitude and passes, which is why it must be paired with the transition
metric to tell preload from dynamic contact. A trace with no contact
(non-positive hold force) cannot pass and reports NaN rather than a fabricated
zero.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

#: Fraction of the record treated as transient and discarded: half the record.
DEFAULT_SETTLE_FRACTION: Final[float] = 0.5
#: Amplitude fraction of the hold force allowed during settled hold.
DEFAULT_AMPLITUDE_TOLERANCE: Final[float] = 0.05
#: Hold forces at or below this [N] carry no contact to normalise against.
MIN_HOLD_FORCE_N: Final[float] = 1.0e-12
#: Status of a trace whose settled hold force is non-positive.
NO_CONTACT_CHATTER_STATUS: Final[str] = "no contact (non-positive hold force)"

__all__ = [
    "DEFAULT_AMPLITUDE_TOLERANCE",
    "DEFAULT_SETTLE_FRACTION",
    "MIN_HOLD_FORCE_N",
    "NO_CONTACT_CHATTER_STATUS",
    "SettledHoldChatter",
    "amplitude_chatter_fraction",
    "evaluate_settled_hold_chatter",
    "oscillation_amplitude_n",
    "settled_hold_force_n",
]


@dataclass(frozen=True)
class SettledHoldChatter:
    """Amplitude chatter verdict for one contact pair's normal-force trace."""

    settled_from_sample: int
    static_hold_force_n: float
    oscillation_amplitude_n: float
    amplitude_fraction: float
    tolerance: float
    passes: bool
    status: str

    def to_dict(self) -> dict[str, float | int | bool | str | None]:
        """Return a JSON-safe dict (a NaN fraction becomes ``None``)."""
        return {
            "settled_from_sample": self.settled_from_sample,
            "static_hold_force_n": self.static_hold_force_n,
            "oscillation_amplitude_n": self.oscillation_amplitude_n,
            "amplitude_fraction": (
                None if math.isnan(self.amplitude_fraction) else self.amplitude_fraction
            ),
            "tolerance": self.tolerance,
            "passes": self.passes,
            "chatter_status": self.status,
        }


def _trace(normal_force_n: Any) -> np.ndarray:
    try:
        arr = np.asarray(normal_force_n, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"normal_force_n must be a sequence of numbers, got {normal_force_n!r}"
        ) from exc
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError("normal_force_n must be a 1-D array with at least 2 samples")
    if not np.all(np.isfinite(arr)):
        raise ValueError("normal_force_n must be finite")
    return arr


def _settle_fraction(settle_fraction: Any) -> float:
    if isinstance(settle_fraction, bool) or not isinstance(
        settle_fraction, (int, float)
    ):
        raise TypeError(f"settle_fraction must be a number, got {settle_fraction!r}")
    value = float(settle_fraction)
    if not math.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError(f"settle_fraction must be in (0, 1), got {value}")
    return value


def _tolerance(tolerance: Any) -> float:
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
        raise TypeError(f"tolerance must be a number, got {tolerance!r}")
    value = float(tolerance)
    if not math.isfinite(value) or not 0.0 < value <= 1.0:
        raise ValueError(f"tolerance must be in (0, 1], got {value}")
    return value


def _settled_from_sample(sample_count: int, settle_fraction: float) -> int:
    index = min(
        max(int(math.floor(settle_fraction * sample_count)), 1), sample_count - 1
    )
    if sample_count - index < 2:
        raise ValueError(
            "normal_force_n is too short for the settled window; "
            f"{sample_count} samples leave {sample_count - index} after the transient"
        )
    return index


def settled_hold_force_n(
    normal_force_n: Any, *, settle_fraction: float = DEFAULT_SETTLE_FRACTION
) -> float:
    """Mean normal force over the settled tail of the trace [N].

    Preconditions: a finite 1-D trace with at least 2 samples, a settle fraction
    in ``(0, 1)``, and at least 2 samples left after the transient.
    """
    arr = _trace(normal_force_n)
    fraction = _settle_fraction(settle_fraction)
    start = _settled_from_sample(arr.size, fraction)
    return float(np.mean(arr[start:]))


def oscillation_amplitude_n(
    normal_force_n: Any, *, settle_fraction: float = DEFAULT_SETTLE_FRACTION
) -> float:
    """Half the peak-to-peak normal force over the settled tail [N].

    Same preconditions as :func:`settled_hold_force_n`. Zero for a constant hold.
    """
    arr = _trace(normal_force_n)
    fraction = _settle_fraction(settle_fraction)
    start = _settled_from_sample(arr.size, fraction)
    return 0.5 * float(np.ptp(arr[start:]))


def amplitude_chatter_fraction(
    normal_force_n: Any, *, settle_fraction: float = DEFAULT_SETTLE_FRACTION
) -> float:
    """Settled oscillation amplitude as a fraction of the hold force [-].

    Returns ``NaN`` when the hold force is non-positive (no contact to
    normalise against), never a fabricated zero.
    """
    hold = settled_hold_force_n(normal_force_n, settle_fraction=settle_fraction)
    if hold <= MIN_HOLD_FORCE_N:
        return float("nan")
    amplitude = oscillation_amplitude_n(normal_force_n, settle_fraction=settle_fraction)
    return amplitude / hold


def evaluate_settled_hold_chatter(
    normal_force_n: Any,
    *,
    settle_fraction: float = DEFAULT_SETTLE_FRACTION,
    tolerance: float = DEFAULT_AMPLITUDE_TOLERANCE,
) -> SettledHoldChatter:
    """Decide whether a pair's settled hold is free of amplitude chatter.

    Postconditions: ``passes`` is true exactly when the hold force is positive
    and ``amplitude_fraction <= tolerance``; a no-contact trace reports ``NaN``
    fraction and never passes.
    """
    arr = _trace(normal_force_n)
    fraction = _settle_fraction(settle_fraction)
    limit = _tolerance(tolerance)
    start = _settled_from_sample(arr.size, fraction)
    tail = arr[start:]
    hold = float(np.mean(tail))
    amplitude = 0.5 * float(np.ptp(tail))
    if hold <= MIN_HOLD_FORCE_N:
        return SettledHoldChatter(
            settled_from_sample=start,
            static_hold_force_n=hold,
            oscillation_amplitude_n=amplitude,
            amplitude_fraction=float("nan"),
            tolerance=limit,
            passes=False,
            status=NO_CONTACT_CHATTER_STATUS,
        )
    chatter = amplitude / hold
    passes = bool(chatter <= limit)
    return SettledHoldChatter(
        settled_from_sample=start,
        static_hold_force_n=hold,
        oscillation_amplitude_n=amplitude,
        amplitude_fraction=chatter,
        tolerance=limit,
        passes=passes,
        status="pass" if passes else "fail",
    )
