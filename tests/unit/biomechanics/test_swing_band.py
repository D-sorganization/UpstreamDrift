"""Alignment, coverage, units and export contracts for repeated swing comparisons."""

from __future__ import annotations

import csv
from dataclasses import replace
from io import StringIO
from typing import cast

import numpy as np
import pytest

from src.shared.python.biomechanics.golf_trajectory import GolfMetrics, MetricChannel
from src.shared.python.biomechanics.swing_band import swing_band

pytestmark = pytest.mark.unit


def clip(
    values: tuple[float, ...] = (0, 2, 4, 6, 8),
    times: tuple[float, ...] = (-0.2, -0.1, 0, 0.1, 0.2),
    event: int = 2,
    offset: float = 0,
) -> GolfMetrics:
    channel = MetricChannel(
        np.array(values, dtype=float), "rad/s", "Signed rotation", "world", "Rotation"
    )
    return GolfMetrics(
        np.array(times, dtype=float) + offset,
        {"omega": channel},
        {},
        {},
        "Test",
        "Z-up",
        {"top": event},
        "calibration",
    )


def test_quantiles_use_the_player_group_only_on_independent_clocks() -> None:
    """Time offsets disappear. Reference values do not enter quartiles."""
    players = [
        clip((0, 0, v, 0, 0), offset=i * 11.5) for i, v in enumerate((10, 4, 2, 0))
    ]
    band = swing_band(
        clip((0, 0, 900, 0, 0)),
        players,
        channel="omega",
        event="top",
        window_ms=(-100, 100),
    )
    np.testing.assert_allclose(band.time_ms, [-100, 0, 100])
    np.testing.assert_allclose(band.reference, [0, 900, 0])
    np.testing.assert_allclose(band.lower, [0, 1.5, 0])
    np.testing.assert_allclose(band.median, [0, 3, 0])
    np.testing.assert_allclose(band.upper, [0, 5.5, 0])
    assert band.count.tolist() == [4, 4, 4]
    assert band.channel == "omega" and band.unit == "rad/s"
    assert not band.median.flags.writeable


def test_nearest_sample_uses_earlier_ties_without_extrapolating() -> None:
    """Measurements land within half a normal interval including a tie."""
    ref = clip((0,) * 5, (-0.11, -0.05, 0, 0.05, 0.11))
    slower = clip((1, 2, 3), (-0.1, 0, 0.1), event=1, offset=12)
    band = swing_band(ref, [slower] * 3, channel="omega", event="top")
    np.testing.assert_allclose(band.median, [np.nan, 1, 2, 2, np.nan], equal_nan=True)
    np.testing.assert_allclose(band.max_skew_ms[1:4], [50, 0, 50], atol=1e-9)
    assert band.count.tolist() == [0, 3, 3, 3, 0]


def test_missing_values_and_large_clock_gaps_reduce_coverage() -> None:
    """There is no interpolation over a missing value or jump in time."""
    broken = clip((0, 2, np.nan, 6, 8))
    jump = clip((0, 2, 4, 6, 8), (-0.2, -0.1, 0, 0.40, 0.5))
    players = [clip(), clip(), broken, jump]
    strict = swing_band(clip(), players, channel="omega", event="top")
    assert strict.count.tolist() == [4, 4, 3, 3, 3]
    assert np.isnan(strict.median[2:]).all()
    relaxed = swing_band(clip(), players, channel="omega", event="top", min_count=3)
    np.testing.assert_allclose(relaxed.median, [0, 2, 4, 6, 8])
    assert relaxed.min_count == 3
    assert relaxed.size == 4


def test_csv_keeps_support_and_leaves_unavailable_numbers_blank() -> None:
    """Use fixed column names. Never export a raw filename or a NaN sentinel."""
    invalid = clip((0, np.nan, np.nan, 6, 8))
    band = swing_band(invalid, [clip(), clip(), invalid], channel="omega", event="top")
    rows = list(csv.DictReader(StringIO(band.to_csv())))
    assert len(rows) == 5
    assert rows[1]["count"] == "2"
    assert rows[1]["median"] == rows[1]["reference"] == ""
    assert float(rows[-1]["time_ms"]) == 200
    assert float(rows[0]["median"]) == 0
    assert "nan" not in band.to_csv().lower()


@pytest.mark.parametrize("field", ["unit", "frame", "definition"])
def test_rejects_mismatched_scientific_metadata(field: str) -> None:
    """Distinct scientific quantities cannot share an axis."""
    original = clip()
    source = original.channels["omega"]
    modified = {
        "unit": replace(source, unit="m"),
        "frame": replace(source, frame="pelvis"),
        "definition": replace(source, definition="Unsigned speed"),
    }[field]
    changed = replace(original, channels={"omega": modified})
    with pytest.raises(ValueError, match="compatible"):
        swing_band(
            original, [original, original, changed], channel="omega", event="top"
        )


def test_rejects_bad_channels_events_clocks_and_windows() -> None:
    """Every supplied trial needs a finite increasing clock and an indexed event."""
    a = clip()
    ch = a.channels["omega"]
    for bad in [
        replace(a, world_frame="Y-up"),
        replace(a, events={}),
        replace(a, events={"top": 5}),
        replace(a, events={"top": True}),
        replace(a, events={"top": cast(int, 1.2)}),
        replace(a, times=np.array([0.0, 0.0, 1.0, 2.0, 3.0])),
        replace(a, channels={}),
        replace(a, channels={"omega": replace(ch, values=np.zeros((5, 3)))}),
        replace(a, times=np.array([0.0, 0.1, 0.2, np.nan, 0.4])),
    ]:
        with pytest.raises(ValueError):
            swing_band(a, [a, a, bad], channel="omega", event="top")
    for window in [(-1.0, -0.5), (0.0, 0.0), (1.0, -1.0), (-1.0, np.inf)]:
        with pytest.raises(ValueError):
            swing_band(a, [a] * 3, channel="omega", event="top", window_ms=window)
    for count in [1, 2, 4, 1.5]:
        with pytest.raises(ValueError):
            swing_band(
                a, [a] * 3, channel="omega", event="top", min_count=cast(int, count)
            )
    with pytest.raises(ValueError):
        swing_band(a, [a] * 2, channel="omega", event="top")


def test_band_polygons_stop_at_missing_values_and_reference_clock_jumps() -> None:
    """Never draw a ribbon across unsupported times or an omitted reference block."""
    from src.shared.python.biomechanics.swing_band_plot import band_patches

    data = clip((1, 2, 3, 4, 5, 6, 7), (0, 0.1, 0.2, 0.3, 0.4, 0.8, 0.9), event=3)
    trial = clip((1, 2, np.nan, 4, 5, 6, 7), (0, 0.1, 0.2, 0.3, 0.4, 0.8, 0.9), event=3)
    band = swing_band(data, [trial] * 3, channel="omega", event="top")
    xs, ys = band_patches(band)
    assert len(xs) == len(ys) == 3
    np.testing.assert_allclose(xs[0], [-300, -200, -200, -300])
    np.testing.assert_allclose(xs[1], [0, 100, 100, 0])
    np.testing.assert_allclose(xs[2], [500, 600, 600, 500])
    np.testing.assert_allclose(ys[1], [4, 5, 5, 4])


def test_offline_chart_escapes_text_and_omits_trial_identifiers() -> None:
    """Untrusted labels never become executable markup or expose a filename."""
    pytest.importorskip("bokeh")
    from src.shared.python.biomechanics.swing_band_plot import band_html

    raw = clip()
    payload = "</script><img src=x onerror=alert(1)>"
    unsafe = replace(
        raw,
        source="private_trial_name",
        channels={"omega": replace(raw.channels["omega"], label=payload)},
    )
    band = swing_band(raw, [unsafe] * 3, channel="omega", event="top")
    result = band_html(band, reference_label=payload, note=payload)
    assert payload not in result
    assert "private_trial_name" not in result
    assert "Middle 50%" in result
    assert "Contributing Swings" in result
    assert '<script src="' not in result


def test_disjoint_groups_show_missing_coverage_instead_of_misleading_zeros() -> None:
    """The coverage panel should still work when quartiles are entirely missing."""
    pytest.importorskip("bokeh")
    from src.shared.python.biomechanics.swing_band_plot import band_html

    a = clip()
    band = swing_band(a, [a, a, clip((np.nan,) * 5)], channel="omega", event="top")
    assert np.isnan(band.median).all()
    assert "No sample meets the coverage requirement" in band_html(band)


def test_inspection_regions_meet_at_midpoints_and_stop_at_clock_gaps() -> None:
    """A hover must inspect one observed sample and never reach into a long gap."""
    from src.shared.python.biomechanics.swing_band_plot import _regions

    left, right = _regions(np.asarray([0.0, 10.0, 22.0, 30.0, 100.0, 110.0]))
    np.testing.assert_allclose(left, [-5.0, 5.0, 16.0, 26.0, 95.0, 105.0])
    np.testing.assert_allclose(right, [5.0, 16.0, 26.0, 35.0, 105.0, 115.0])
