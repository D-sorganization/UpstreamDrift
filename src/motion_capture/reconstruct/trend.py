"""Within-golfer metric trend tracking for the WP-2 coaching seed (#16390).

The coaching seed reports one golfer's metrics clip after clip; a coach cares
whether a metric is moving, not whether one clip differs from another golfer's.
This module fits a robust trend over the ordered clips of a single golfer:

* the slope is Theil-Sen (the median of all pairwise slopes), so one mishit or
  one bad detector frame cannot dominate it;
* the residual scale is the median absolute deviation of the fit residuals,
  scaled to a Gaussian-equivalent sigma;
* a direction is claimed only when the fitted change across the clips exceeds
  ``stable_band`` residual sigmas -- otherwise the honest answer is
  ``no_clear_trend``, never a slope through noise.

Everything here is a ``model_scenario`` (ADR 0041) within-golfer trend: a
coaching signal for WP-2, never an absolute measurement, a cross-golfer
comparison, or an inverse-dynamics claim.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from src.shared.python.core.contracts import require

from ..markerless_output_contract import WP2_COACHING, ModelScenarioClaim

Array = npt.NDArray[np.float64]
PROVENANCE_TAG = "model_scenario"
UNITS = "metric units per clip"
DIRECTIONS = ("increasing", "decreasing", "no_clear_trend")
DEFAULT_MIN_SAMPLES = 3
DEFAULT_STABLE_BAND = 1.0
#: Median absolute deviation of a Gaussian is this multiple of its sigma.
MAD_TO_SIGMA = 1.4826


@dataclass(frozen=True)
class MetricSample:
    """One clip's value for one coaching metric.

    Attributes:
        clip_id: Stable identifier of the clip; unique inside one trend.
        value: The metric's value for that clip, in the metric's own units.
    """

    clip_id: str
    value: float

    def __post_init__(self) -> None:
        """Require an identified clip and a finite value."""
        require(bool(self.clip_id), "clip_id must be non-empty", self.clip_id)
        require(
            isinstance(self.value, (int, float, np.number))
            and bool(np.isfinite(self.value)),
            "sample value must be finite",
            self.value,
        )


@dataclass(frozen=True)
class MetricTrend:
    """Robust within-golfer trend for one metric, badged non-authoritative.

    Attributes:
        metric: Metric name the samples were measured in.
        samples: Number of clips in the fit.
        slope_per_clip: Theil-Sen slope in metric units per clip.
        intercept: Median intercept of the fit, in metric units.
        direction: ``increasing``, ``decreasing`` or ``no_clear_trend`` --
            descriptive, not a judgement that a change is good or bad.
        total_change: Fitted change across the whole sample span.
        residual_scale: Gaussian-equivalent sigma of the residuals.
        provenance_tag: Always :data:`PROVENANCE_TAG` for WP-2 output.
        authoritative: Always ``False``; a trend is not a measurement.
        units: What the slope and change are expressed in.
    """

    metric: str
    samples: int
    slope_per_clip: float
    intercept: float
    direction: str
    total_change: float
    residual_scale: float
    provenance_tag: str = PROVENANCE_TAG
    authoritative: bool = False
    units: str = UNITS

    def __post_init__(self) -> None:
        """Enforce the WP-2 authority badge and the trend's internal contract."""
        ModelScenarioClaim(
            WP2_COACHING,
            "within_golfer_trend",
            self.provenance_tag,
            self.authoritative,
        )
        require(bool(self.metric), "metric must be named", self.metric)
        require(self.samples >= 2, "a trend needs at least two samples", self.samples)
        require(
            bool(np.isfinite(self.slope_per_clip))
            and bool(np.isfinite(self.intercept))
            and bool(np.isfinite(self.residual_scale)),
            "trend parameters must be finite",
            (self.slope_per_clip, self.intercept, self.residual_scale),
        )
        require(
            self.residual_scale >= 0,
            "residual scale is a sigma, never negative",
            self.residual_scale,
        )
        require(self.direction in DIRECTIONS, "unknown trend direction", self.direction)
        require(
            bool(
                np.isclose(
                    self.total_change, abs(self.slope_per_clip) * (self.samples - 1)
                )
            ),
            "total_change must span the fitted slope across every clip",
            self.total_change,
        )


def _pairwise_slopes(values: Array) -> Array:
    """Slope between every pair of equally spaced clips."""
    i, j = np.triu_indices(values.size, k=1)
    return (values[j] - values[i]) / (j - i)


def track_metric_trend(
    metric: str,
    samples: Sequence[MetricSample],
    *,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    stable_band: float = DEFAULT_STABLE_BAND,
) -> MetricTrend:
    """Fit a robust within-golfer trend over one metric's ordered clips.

    Preconditions: ``metric`` is named; ``samples`` are in capture order with
    unique non-empty clip ids and finite values; there are at least
    ``min_samples >= 2`` of them; ``stable_band`` is positive and finite.
    Postconditions: the slope is the median pairwise slope, and a direction is
    claimed only when the fitted change exceeds ``stable_band`` residual
    sigmas -- a noiseless line is always claimed because its scale is zero.
    """
    require(bool(metric), "metric must be named", metric)
    require(min_samples >= 2, "min_samples must be at least 2", min_samples)
    require(len(samples) >= min_samples, "not enough samples for a trend", len(samples))
    require(
        isinstance(stable_band, (int, float, np.number))
        and bool(np.isfinite(stable_band))
        and stable_band > 0,
        "stable_band must be positive and finite",
        stable_band,
    )
    clip_ids = [sample.clip_id for sample in samples]
    require(
        len(set(clip_ids)) == len(clip_ids),
        "clip ids must be unique inside one golfer's trend",
        clip_ids,
    )

    values = np.asarray([sample.value for sample in samples], dtype=float)
    positions = np.arange(values.size, dtype=float)
    slope = float(np.median(_pairwise_slopes(values)))
    intercept = float(np.median(values - slope * positions))
    residuals = values - (intercept + slope * positions)
    residual_scale = MAD_TO_SIGMA * float(np.median(np.abs(residuals)))
    total_change = abs(slope) * (values.size - 1)

    if total_change <= stable_band * residual_scale:
        direction = "no_clear_trend"
    else:
        direction = "increasing" if slope > 0 else "decreasing"

    return MetricTrend(
        metric=metric,
        samples=int(values.size),
        slope_per_clip=slope,
        intercept=intercept,
        direction=direction,
        total_change=total_change,
        residual_scale=residual_scale,
    )
