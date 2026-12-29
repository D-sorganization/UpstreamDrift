"""Recorded threshold spans around a marked swing sample (Issue #17745).

How far before and after a marked sample did consecutive recorded samples stay at or
above a fraction of that sample's own reading? A rolling mean answers a different
question, and the highest sample alone cannot show how narrow a peak was.

This module is the Python counterpart to the shipped browser **Event Bands** model
(``ui/src/components/analysis/traceReview/bands/model.ts``, merged in #17746 for
#17745), sharing its default fractions, default interval limit, and inclusive
floating-point boundary tolerances.

A band is ``fraction * marked reading`` for a fraction in (0, 1], so measuring each
recording separately puts both on one shared scale at any amplitude or sample rate. The
marked reading is never assumed to be the peak, so taller neighbours stay inside. Spans
use the real timestamps only; a side that ran out of record stays unresolved rather than
published as a width, and a lone qualifying sample carries no duration.
"""

from __future__ import annotations

import math
import numbers
import sys
from dataclasses import dataclass
from typing import Any, Sequence

from src.shared.python.contracts import ensure, require

# Band detail levels; STANDARD_FRACTIONS and MAX_SAMPLE_INTERVAL_S match the shipped
# browser Event Bands panel (EventBands.tsx / bands/model.ts). NARROW is a subset for
# narrow displays. Defaults bound the +/- window and widest accepted stamp gap.
STANDARD_FRACTIONS: tuple[float, ...] = (0.50, 0.75, 0.90, 0.95)
NARROW_FRACTIONS: tuple[float, ...] = (0.50, 0.90)
MAX_SPAN_S = 0.25
MAX_SAMPLE_INTERVAL_S = 0.01

# Match bands/model.ts inclusive floating-point tolerances (1e-9 ms == 1e-12 s for
# subtracted timestamps, and 2 * epsilon * level for the cutoff product).
_TIME_EPSILON_S = 1e-12
_LEVEL_EPSILON = 2.0 * sys.float_info.epsilon

# Why a side walk stopped. Only STOP_CROSSING proves a below-threshold sample.
STOP_CROSSING = "crossing"
STOP_NULL = "missing_value"
STOP_START = "recording_start"
STOP_END = "recording_end"
STOP_GAP = "sample_interval"
STOP_WINDOW = "window_limit"


@dataclass(frozen=True)
class SpanSide:
    """One direction away from the marked sample inside one threshold band.

    ``samples`` counts consecutive flanking samples at or above the band and is zero
    when the marked sample stood alone, in which case ``duration_s`` is None: a single
    sample is not a measured duration. ``flank_index`` names the below-threshold sample
    that ended the walk, or None when the record ran out first.
    """

    samples: int
    duration_s: float | None
    stop_reason: str
    flank_index: int | None

    def __post_init__(self) -> None:
        """Keep count, duration, flank and stop reason telling one story."""
        coherent = (
            self.samples >= 0
            and (self.samples > 0) == (self.duration_s is not None)
            and (self.flank_index is not None) == (self.stop_reason == STOP_CROSSING)
        )
        ensure(coherent, "SpanSide must pair count, duration and stop reason")

    @property
    def resolved(self) -> bool:
        """True when a recorded below-threshold sample ended this side."""
        return self.stop_reason == STOP_CROSSING


@dataclass(frozen=True)
class ThresholdBand:
    """Observed spans for one fraction of the marked reading."""

    fraction: float
    level: float
    before: SpanSide
    after: SpanSide

    @property
    def single_sample(self) -> bool:
        """True when only the marked sample reaches this band."""
        return self.before.samples == 0 and self.after.samples == 0

    @property
    def total_duration_s(self) -> float | None:
        """Observed width across the marked sample, None for a lone sample."""
        if self.single_sample:
            return None
        return (self.before.duration_s or 0.0) + (self.after.duration_s or 0.0)


def _real_number(entry: Any) -> float | None:
    """Return *entry* as a float, or None unless it is a plain real number. Text such as
    ``"2.0"`` is refused rather than coerced into a recorded reading."""
    if isinstance(entry, bool) or not isinstance(entry, numbers.Real):
        return None
    return float(entry)


def _length(container: Any) -> int:
    """Return ``len(container)``, or -1 when the object is not sized."""
    try:
        return len(container)
    except TypeError:
        return -1


def _checked_limit(name: str, limit: Any, fallback: float) -> float:
    """Return *limit* as seconds that can bound a search, else fail the precondition."""
    number = _real_number(limit)
    require(
        number is not None and math.isfinite(number) and number > 0.0,
        f"{name} must be positive finite seconds",
        limit,
    )
    return float(number) if number is not None else fallback


def _sample_at(values: Sequence[Any], position: int) -> float | None:
    """Return one reading, folding NaN into an explicit missing sample."""
    entry = values[position]
    if entry is None:
        return None
    number = _real_number(entry)
    require(number is not None and not math.isinf(number), "values must be real")
    return None if number is None or math.isnan(number) else number


def _stamps_in_order(times: Sequence[Any]) -> list[float]:
    """Return the recording's timestamps as strictly increasing finite seconds."""
    stamps: list[float] = []
    for entry in times:
        number = _real_number(entry)
        require(number is not None and math.isfinite(number), "stamps must be finite")
        if number is not None:
            require(not stamps or number > stamps[-1], "stamps must increase")
            stamps.append(number)
    return stamps


def _checked_fractions(fractions: Sequence[float]) -> tuple[float, ...]:
    """Return the requested bands, each a unique fraction in (0, 1]."""
    require(_length(fractions) > 0, "fractions must hold at least one band")
    checked: list[float] = []
    for entry in fractions:
        number = _real_number(entry)
        require(
            number is not None and 0.0 < number <= 1.0,
            "fraction must be in (0, 1]",
            entry,
        )
        if number is not None:
            require(number not in checked, "fractions must be unique", number)
            checked.append(number)
    return tuple(checked)


def _exceeds(delta_s: float, limit_s: float) -> bool:
    """Return True when *delta_s* exceeds *limit_s* beyond timestamp rounding noise."""
    return delta_s - limit_s > _TIME_EPSILON_S


def _below_level(value: float, level: float) -> bool:
    """Return True when *value* falls below *level* beyond cutoff rounding noise."""
    return level - value > _LEVEL_EPSILON * level


def _walk_side(
    values: Sequence[float | None],
    times: Sequence[float],
    event_index: int,
    level: float,
    step: int,
    max_span_s: float,
    max_interval_s: float,
) -> SpanSide:
    """Walk one direction (``step`` is -1 or +1) while samples stay at or above *level*,
    stopping at the window, a dropped interval or a missing sample."""
    marked_time = times[event_index]
    index = event_index + step
    samples = 0
    outer = event_index

    def stop(reason: str, flank: int | None) -> SpanSide:
        """Freeze the walk's current state as a side result."""
        return SpanSide(
            samples=samples,
            duration_s=abs(times[outer] - marked_time) if samples else None,
            stop_reason=reason,
            flank_index=flank,
        )

    while 0 <= index < len(values):
        if _exceeds(abs(times[index] - marked_time), max_span_s):
            return stop(STOP_WINDOW, None)
        if _exceeds(abs(times[index] - times[index - step]), max_interval_s):
            return stop(STOP_GAP, None)
        value = values[index]
        if value is None:
            return stop(STOP_NULL, None)
        if _below_level(value, level):
            return stop(STOP_CROSSING, index)
        samples += 1
        outer = index
        index += step
    return stop(STOP_END if step > 0 else STOP_START, None)


def _measure_band(
    values: Sequence[float | None],
    times: Sequence[float],
    event_index: int,
    marked_value: float,
    fraction: float,
    max_span_s: float,
    max_interval_s: float,
) -> ThresholdBand:
    """Measure both sides of one band and bound them by the selected window."""
    level = fraction * marked_value
    require(level > 0.0, "the marked sample reading is too small to resolve", fraction)
    sides = [
        _walk_side(values, times, event_index, level, step, max_span_s, max_interval_s)
        for step in (-1, 1)
    ]
    widths = [side.duration_s for side in sides]
    bounded = all(width is None or not _exceeds(width, max_span_s) for width in widths)
    ensure(bounded, "a measured span must stay inside the selected window")
    return ThresholdBand(fraction, level, sides[0], sides[1])


def measure_threshold_spans(
    values: Sequence[Any],
    times: Sequence[Any],
    event_index: int,
    fractions: Sequence[float] = STANDARD_FRACTIONS,
    max_span_s: float = MAX_SPAN_S,
    max_sample_interval_s: float = MAX_SAMPLE_INTERVAL_S,
) -> tuple[ThresholdBand, ...]:
    """Measure how long a recording stayed at or above each threshold band.

    ``values`` are nonnegative readings with ``None`` or NaN for an observation that was
    not recorded; ``times`` are their actual strictly increasing stamps in seconds;
    ``event_index`` marks the sample whose positive reading scales every band;
    ``fractions`` are the unique bands in (0, 1]; the two limits bound the search.

    Returns one :class:`ThresholdBand` per requested fraction, in the caller's order.

    Raises:
        PreconditionError: when the signal is empty, ragged, negative or holds a
            non-numeric entry or a non-increasing clock; when the marked sample is out
            of range or lacks a positive reading; or when a fraction or limit is bad.
    """
    count = _length(values)
    require(count > 0, "values must hold at least one sample", count)
    require(count == _length(times), "values and times must be equally long")
    require(
        isinstance(event_index, int) and not isinstance(event_index, bool),
        "event_index must be an int",
        event_index,
    )
    require(0 <= event_index < count, "event_index is out of range", event_index)
    span = _checked_limit("max_span_s", max_span_s, MAX_SPAN_S)
    interval = _checked_limit(
        "max_sample_interval_s", max_sample_interval_s, MAX_SAMPLE_INTERVAL_S
    )
    samples = [_sample_at(values, position) for position in range(count)]
    require(
        all(value is None or value >= 0.0 for value in samples),
        "values must be nonnegative",
    )
    stamps = _stamps_in_order(times)
    marked = samples[event_index]
    require(marked is not None, "the marked sample must carry a reading")
    marked_value = 0.0 if marked is None else float(marked)
    require(marked_value > 0.0, "the marked sample reading must be positive")
    return tuple(
        _measure_band(
            samples, stamps, event_index, marked_value, fraction, span, interval
        )
        for fraction in _checked_fractions(fractions)
    )
