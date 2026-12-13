"""Within-golfer metric trend tracking for the WP-2 coaching seed (#16390).

The trend is a robust (Theil-Sen) fit over one golfer's per-clip metric
values: it is a ``model_scenario`` (ADR 0041) within-golfer trend, never an
absolute measurement and never a cross-golfer comparison.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.motion_capture.markerless_output_contract import OutputAuthorityError
from src.motion_capture.reconstruct.trend import (
    MetricSample,
    MetricTrend,
    track_metric_trend,
)

pytestmark = pytest.mark.unit


def _samples(*values: float) -> list[MetricSample]:
    return [
        MetricSample(clip_id=f"clip-{i:02d}", value=v) for i, v in enumerate(values)
    ]


def test_exact_increasing_line_recovers_slope_and_intercept() -> None:
    trend = track_metric_trend("tempo_ratio", _samples(2.4, 2.6, 2.8, 3.0))
    assert isinstance(trend, MetricTrend)
    assert trend.samples == 4
    assert trend.slope_per_clip == pytest.approx(0.2)
    assert trend.intercept == pytest.approx(2.4)
    assert trend.total_change == pytest.approx(0.6)
    assert trend.residual_scale == pytest.approx(0.0)
    assert trend.direction == "increasing"


def test_exact_decreasing_line_reports_decreasing() -> None:
    trend = track_metric_trend("head_speed_px_s", _samples(120.0, 110.0, 100.0))
    assert trend.slope_per_clip == pytest.approx(-10.0)
    assert trend.direction == "decreasing"


def test_noisy_flat_series_claims_no_trend() -> None:
    trend = track_metric_trend("tempo_ratio", _samples(3.0, 3.2, 2.8, 3.1, 2.9))
    assert trend.direction == "no_clear_trend"
    assert abs(trend.slope_per_clip) < 0.05


def test_single_outlier_does_not_flip_a_clean_trend() -> None:
    trend = track_metric_trend("tempo_ratio", _samples(2.4, 2.5, 2.6, 2.7, 9.9))
    assert trend.slope_per_clip == pytest.approx(0.1)
    assert trend.direction == "increasing"


def test_noisy_but_consistent_trend_is_still_claimed() -> None:
    rng = np.random.default_rng(7)
    values = 3.0 + 0.1 * np.arange(12) + rng.normal(0.0, 0.02, 12)
    trend = track_metric_trend("tempo_ratio", _samples(*values))
    assert trend.direction == "increasing"
    assert trend.slope_per_clip == pytest.approx(0.1, abs=0.02)


def test_stable_band_can_suppress_a_weak_noisy_trend() -> None:
    values = _samples(3.00, 3.03, 3.01, 3.04)
    claimed = track_metric_trend("tempo_ratio", values, stable_band=0.5)
    suppressed = track_metric_trend("tempo_ratio", values, stable_band=1000.0)
    assert claimed.direction == "increasing"
    assert suppressed.direction == "no_clear_trend"


def test_too_few_samples_are_refused() -> None:
    with pytest.raises(Exception, match="samples"):
        track_metric_trend("tempo_ratio", _samples(3.0, 3.2))
    with pytest.raises(Exception, match="samples"):
        track_metric_trend("tempo_ratio", _samples(3.0, 3.2, 3.4), min_samples=4)


def test_duplicate_clip_ids_are_refused() -> None:
    duplicated = [
        MetricSample(clip_id="clip-01", value=3.0),
        MetricSample(clip_id="clip-01", value=3.2),
        MetricSample(clip_id="clip-02", value=3.4),
    ]
    with pytest.raises(Exception, match="unique"):
        track_metric_trend("tempo_ratio", duplicated)


def test_unnamed_metric_is_refused() -> None:
    with pytest.raises(Exception, match="metric"):
        track_metric_trend("", _samples(3.0, 3.2, 3.4))


def test_non_positive_stable_band_is_refused() -> None:
    with pytest.raises(Exception, match="stable_band"):
        track_metric_trend("tempo_ratio", _samples(3.0, 3.2, 3.4), stable_band=0.0)
    with pytest.raises(Exception, match="stable_band"):
        track_metric_trend(
            "tempo_ratio", _samples(3.0, 3.2, 3.4), stable_band=float("nan")
        )


def test_non_finite_sample_value_is_refused() -> None:
    with pytest.raises(Exception, match="finite"):
        MetricSample(clip_id="clip-01", value=float("nan"))


def test_output_is_badged_wp2_within_golfer_trend() -> None:
    trend = track_metric_trend("tempo_ratio", _samples(2.4, 2.6, 2.8))
    assert trend.provenance_tag == "model_scenario"
    assert trend.authoritative is False
    assert "per clip" in trend.units


def test_trend_cannot_claim_authority() -> None:
    with pytest.raises(OutputAuthorityError):
        MetricTrend(
            metric="tempo_ratio",
            samples=3,
            slope_per_clip=0.1,
            intercept=3.0,
            direction="increasing",
            total_change=0.2,
            residual_scale=0.01,
            authoritative=True,
        )
