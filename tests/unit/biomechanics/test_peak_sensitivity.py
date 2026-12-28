"""Clock, support and peak contracts for a smoothing sensitivity study."""

from __future__ import annotations

import csv
from dataclasses import replace
from io import StringIO

import numpy as np
import pytest

from src.shared.python.biomechanics.golf_trajectory import GolfMetrics, MetricChannel
from src.shared.python.biomechanics.peak_sensitivity import peak_sensitivity

pytestmark = pytest.mark.unit


def clip(values, *, event=3, clock=None, unit="rad/s") -> GolfMetrics:
    """Construct an independent event and a scalar or vector speed channel."""
    times = np.arange(len(values)) * 0.01 if clock is None else np.array(clock)
    return GolfMetrics(
        np.asarray(times + 23.75, dtype=np.float64),
        {
            "w": MetricChannel(
                np.asarray(values, dtype=float), unit, "Angular velocity", label="Wrist"
            )
        },
        {},
        {},
        "test session",
        "world",
        {"anchor": event},
    )


def study(data, *windows, limits=(-100.0, 100.0)):
    return peak_sensitivity(
        data, ["w"], event="anchor", window_ms=limits, smoothing_ms=windows
    )


def test_centered_time_average_uses_actual_intervals_and_does_not_shift_the_anchor():
    """Integrate a triangular pulse exactly, including fractional endpoints."""
    result = study(clip([0, 0, 0, 8, 0, 0, 0]), 10.0, 20.0, 25.0)
    np.testing.assert_allclose(
        result.time_ms, [-30, -20, -10, 0, 10, 20, 30], atol=1e-9
    )
    assert result.widths_ms == (0.0, 10.0, 20.0, 25.0)
    assert result.unit == "rad/s"
    traces = result.channels[0].traces
    assert [t.peak.first_ms for t in traces] == [0.0] * 4
    np.testing.assert_allclose([t.peak.value for t in traces], [8.0, 6.0, 4.0, 3.2])
    assert np.isnan(traces[2].values[[0, -1]]).all()
    assert not result.time_ms.flags.writeable
    assert all(not t.values.flags.writeable for t in traces)


def test_spike_and_broad_peak_exchange_order_without_realigning_time():
    data = clip([0, 0, 9, 0, 0, 5, 7, 5, 0, 0, 0], event=4)
    raw, smooth = study(data, 20.0).channels[0].traces
    assert raw.peak.first_ms == pytest.approx(-20.0)
    assert smooth.peak.first_ms == pytest.approx(20.0)
    assert smooth.peak.value == pytest.approx(6.0)
    assert smooth.peak.support == 9
    assert not smooth.peak.boundary


@pytest.mark.parametrize("rate", [120, 240, 360])
def test_symmetric_speed_profiles_keep_the_same_event_across_rates(rate):
    t = np.arange(-30, 31) / rate
    speed = 2 - 3 * np.abs(t)
    data = clip(np.stack((speed, -speed, np.zeros_like(t)), axis=1), event=30, clock=t)
    raw, smooth = study(data, 25.0).channels[0].traces
    assert raw.peak.value == pytest.approx(np.sqrt(2) * 2)
    assert smooth.peak.value == pytest.approx(np.sqrt(2) * (2 - 3 * 0.025 / 4))
    assert smooth.peak.first_ms == pytest.approx(0.0)


def test_nonuniform_times_do_not_give_dense_samples_extra_weight():
    t = np.array([0.0, 0.01, 0.018, 0.025, 0.035, 0.045, 0.055])
    data = clip(3 + 4 * t, clock=t)
    smoothed = study(data, 20.0).channels[0].traces[1].values
    np.testing.assert_allclose(smoothed[1:-1], 3 + 4 * t[1:-1], atol=1e-10)
    assert np.isnan(smoothed[[0, -1]]).all()


def test_smoothing_stops_at_invalid_samples_and_omitted_time_intervals():
    data = clip(
        [1, 2, 3, np.nan, 5, 6, 7, 8, 9, 10],
        clock=[0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.11, 0.12, 0.13],
        event=4,
    )
    result = study(data, 20.0)
    raw, smooth = result.channels[0].traces
    np.testing.assert_array_equal(np.flatnonzero(np.isfinite(smooth.values)), [1, 5, 8])
    assert result.breaks == (7,)
    assert smooth.peak.boundary
    assert raw.peak.support == 9
    assert raw.peak.boundary


def test_ties_bounds_and_missing_peaks_stay_explicit_in_csv():
    result = study(clip([0, -3, 1, 0, -3, 2, 0]), 100.0)
    raw, smooth = result.channels[0].traces
    assert raw.peak.ties == 2
    assert raw.peak.first_ms == pytest.approx(-20)
    assert raw.peak.last_ms == pytest.approx(10)
    assert smooth.peak.first_ms is None
    assert smooth.peak.value is None
    rows = list(csv.DictReader(StringIO(result.to_csv())))
    assert rows[0]["ties"] == "2"
    assert rows[1]["first_ms"] == ""
    assert rows[1]["support"] == "0"
    assert rows[1]["peak"] == ""
    assert rows[0]["unit"] == "rad/s"


def test_search_window_limits_candidates_but_allows_observed_support_outside():
    data = clip([1, 2, 3, 4, 5, 6, 7])
    result = study(data, 20.0, limits=(-10.0, 10.0))
    np.testing.assert_allclose(result.channels[0].traces[1].values, [3, 4, 5])
    assert result.channels[0].traces[1].peak.boundary
    assert study(clip([0] * 7), 20.0).channels[0].traces[1].peak.first_ms is None


def test_rejects_unusable_measurements_and_bad_time_contracts():
    a = clip([1, 2, 3, 4, 5, 6, 7])
    for bad in [
        replace(a, events={}),
        replace(a, events={"anchor": True}),
        replace(a, events={"anchor": 8}),
        replace(a, times=a.times[::-1]),
        replace(a, times=a.times * np.nan),
        clip([1, 2, 3, 4], unit="rad"),
        clip([[1, 2]] * 6),
        clip([0, 1]),
    ]:
        with pytest.raises(ValueError):
            study(bad, 20.0)
    for windows in [(0.0,), (-1.0,), (25.0, 25.0), (np.nan,), (np.inf,)]:
        with pytest.raises(ValueError):
            study(a, *windows)
    for limits in [(-1.0, -0.1), (-0.2, 0.3), (1.0, 10.0), (5.0, -5.0)]:
        with pytest.raises(ValueError):
            study(a, 10.0, limits=limits)
    for names in [[], ["w", "w"], ["missing"]]:
        with pytest.raises(ValueError):
            peak_sensitivity(a, names, event="anchor", window_ms=(-100, 100))


def test_plot_shares_times_preserves_clock_jumps_and_prints_without_math_text():
    """A literal sensor label cannot introduce formula markup into printed output."""
    from io import BytesIO

    from src.shared.python.biomechanics.peak_sensitivity_plot import (
        plot_peak_sensitivity,
    )

    data = clip(
        [0, 1, 4, 1, 2, 3, 4, 5, 6],
        clock=[0, 0.01, 0.02, 0.03, 0.04, 0.09, 0.1, 0.11, 0.12],
        event=4,
    )
    data = replace(
        data, channels={"w": replace(data.channels["w"], label=r"Bad $\evil$ label")}
    )
    result = study(data, 20.0, 40.0)
    figure = plot_peak_sensitivity(result)
    assert len(figure.axes) == 2
    timeline, detail = figure.axes
    assert timeline.get_xlim() == detail.get_xlim()
    assert "ms" in detail.get_xlabel()
    raw = next(line for line in detail.lines if line.get_label() == "Raw")
    assert np.isnan(np.asarray(raw.get_xdata())[5])
    assert np.isnan(np.asarray(raw.get_ydata())[5])
    assert not any(str(line.get_label()) == "Interpolated" for line in detail.lines)
    for extension in ["pdf", "png"]:
        stream = BytesIO()
        figure.savefig(stream, format=extension)
        assert stream.tell() > 1000


def test_plot_marks_ambiguous_missing_and_boundary_maxima():
    from src.shared.python.biomechanics.peak_sensitivity_plot import (
        plot_peak_sensitivity,
    )

    a = clip([0, 2, 0, 1, 0, 2, 0])
    data = replace(
        a,
        channels={
            "w": a.channels["w"],
            "other": replace(
                a.channels["w"], values=np.arange(7, dtype=np.float64), label="Club"
            ),
        },
    )
    result = peak_sensitivity(
        data,
        ["w", "other"],
        event="anchor",
        window_ms=(-50.0, 50.0),
        smoothing_ms=(100.0,),
    )
    figure = plot_peak_sensitivity(result)
    text = " ".join(item.get_text() for axis in figure.axes for item in axis.texts)
    assert "Tie" in text
    assert "Edge" in text
    assert "—" in text
    assert "Club" in text
    assert "Wrist" in text


def test_printing_preserves_the_end_of_long_cautions_and_titles():
    """A warning at the end of a note cannot disappear silently."""
    from src.shared.python.biomechanics.peak_sensitivity_plot import (
        plot_peak_sensitivity,
    )

    result = study(clip([0, 2, 1, 4, 2, 1, 0]), 20.0, 25.0, 30.0)
    note = (
        " ".join(["Calibrated sensor placement requires verification."] * 4)
        + " Contact remains unknown."
    )
    title = "Comparing speed magnitudes across processing settings in one session"
    figure = plot_peak_sensitivity(result, title=title, note=note)
    text = " ".join(" ".join(item.get_text().split()) for item in figure.texts)
    assert note in text
    assert title in text
