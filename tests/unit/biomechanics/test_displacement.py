"""Endpoint shift checks on recorded clocks (#17808)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.biomechanics.displacement import Window, compare_position
from src.shared.python.biomechanics.golf_trajectory import GolfMetrics, MetricChannel

pytestmark = pytest.mark.unit


def trial(step: float = 0.001, shift: float = 0.0) -> GolfMetrics:
    positions = np.zeros((9, 3))
    positions[:, 0] = np.arange(9) * step
    path = MetricChannel(positions, "m", "Measured point", "world", "Sensitive label")
    return GolfMetrics(
        np.asarray(np.arange(9) * 0.025 + shift, dtype=np.float64),
        {"xyz": path},
        {},
        {},
        "private file",
        "X right",
        {"impact": 6},
        "private tag",
    )


def test_independent_endpoints_include_the_cross_combinations() -> None:
    result = compare_position(trial(), trial(0.004, 12.0), "xyz", Window("impact", 100))
    assert result.reference.duration_ms == 100
    assert result.reference.value_mm == pytest.approx(4)
    assert result.reference.limits_mm == pytest.approx((2, 6))
    assert result.player.limits_mm == pytest.approx((8, 24))
    assert result.player.intervals_ms == (50, 150)
    assert result.verdict == "B larger throughout"
    assert (
        compare_position(trial(0.004), trial(), "xyz", Window("impact", 100)).verdict
        == "A larger throughout"
    )


@pytest.mark.parametrize("step", [0.003, 0.003001, 0.0025])
def test_touching_or_rounding_to_a_shared_display_value_is_not_a_separation(
    step: float,
) -> None:
    result = compare_position(trial(), trial(step), "xyz", Window("impact", 100))
    assert result.verdict == "Ranges overlap at 0.1 mm"


def test_uses_all_three_axes_and_allows_missing_intermediate_samples() -> None:
    a = trial()
    x = a.channels["xyz"].values
    x[4] = np.nan
    x[6] = x[2] + [0.003, 0.004, 0.012]
    result = compare_position(a, trial(), "xyz", Window("impact", 100))
    assert result.reference.value_mm == pytest.approx(13)
    assert result.reference.limits_mm is not None


def test_incomplete_neighbourhood_keeps_only_a_supported_nominal_reading() -> None:
    a = trial()
    a.channels["xyz"].values[1, 1] = np.nan
    result = compare_position(a, trial(), "xyz", Window("impact", 100))
    assert result.reference.value_mm == pytest.approx(4)
    assert result.reference.limits_mm is None
    assert result.verdict == "Incomplete"
    a.channels["xyz"].values[2, 0] = np.nan
    assert (
        compare_position(a, trial(), "xyz", Window("impact", 100)).reference.value_mm
        is None
    )


def test_nearest_time_prefers_earlier_on_ties_and_enforces_the_tolerance() -> None:
    a = trial(shift=2.7)
    result = compare_position(
        a, trial(), "xyz", Window("impact", 87.5, tolerance_ms=12.5)
    )
    assert result.reference.duration_ms == 100
    for w in [
        Window("impact", 87.5, tolerance_ms=12.499),
        Window("impact", 175, tolerance_ms=30),
    ]:
        assert compare_position(a, trial(), "xyz", w).reference.value_mm is None


def test_out_of_bounds_and_crossing_endpoint_shifts_never_count_as_complete() -> None:
    for w in [
        Window("impact", 150),
        Window("impact", 50),
        Window("impact", 100, radius=3),
    ]:
        result = compare_position(trial(), trial(), "xyz", w)
        assert result.reference.value_mm is not None
        assert result.reference.limits_mm is None
        assert result.verdict == "Incomplete"


@pytest.mark.parametrize(
    "change",
    [
        {"frame": "local"},
        {"definition": "Other"},
        {"unit": "cm"},
        {"values": np.zeros((9, 2))},
        {"values": np.zeros((8, 3))},
        {"values": np.full((9, 3), np.inf)},
    ],
)
def test_rejects_incompatible_or_invalid_channels(change: dict) -> None:
    b = trial()
    point = replace(b.channels["xyz"], **change)
    with pytest.raises(ValueError):
        compare_position(
            trial(), replace(b, channels={"xyz": point}), "xyz", Window("impact", 100)
        )


@pytest.mark.parametrize(
    "change",
    [
        {"world_frame": "Y left"},
        {"events": {}},
        {"events": {"impact": -1}},
        {"events": {"impact": False}},
        {"times": np.arange(9) * 1e-13},
        {"times": np.zeros(9)},
        {"channels": {}},
    ],
)
def test_rejects_bad_frame_clock_or_event(change: dict) -> None:
    with pytest.raises(ValueError):
        compare_position(
            trial(), replace(trial(), **change), "xyz", Window("impact", 100)
        )


@pytest.mark.parametrize(
    "change",
    [
        {"event": "  "},
        {"before_ms": 0},
        {"before_ms": float("inf")},
        {"radius": False},
        {"radius": 0},
        {"radius": 4},
        {"tolerance_ms": -1},
        {"tolerance_ms": float("nan")},
    ],
)
def test_rejects_unsupported_window_settings(change: dict) -> None:
    with pytest.raises(ValueError):
        replace(Window("impact", 100), **change)


def test_uneven_clocks_preserve_duration_and_zero_based_indices() -> None:
    a = replace(
        trial(),
        times=np.array([0, 0.019, 0.051, 0.075, 0.103, 0.135, 0.15, 0.177, 0.208]),
    )
    reading = compare_position(a, trial(), "xyz", Window("impact", 100)).reference
    assert reading.indices == (2, 6)
    assert reading.duration_ms == 99
    assert reading.intervals_ms == (60, 158)


def test_local_sheet_uses_mm_and_shows_true_interval_ranges_without_source_data() -> (
    None
):
    from src.shared.python.biomechanics.displacement_sheet import displacement_sheet

    html = displacement_sheet(
        trial(), trial(0.004), Window("impact", 100), {"xyz": "Clubhead"}
    )
    for phrase in [
        "Clubhead",
        "4.0 mm",
        "8.0–24.0 mm",
        "50–150 ms",
        "81 pairings",
        "B larger throughout",
        "2 → 6",
        "@media print",
    ]:
        assert phrase in html
    for phrase in [
        "private file",
        "private tag",
        "Sensitive label",
        "Measured point",
        "xyz",
        "http:",
        "https:",
        "<script",
        "<img",
    ]:
        assert phrase not in html
    assert html.count('class="scale"') == 2


def test_html_escapes_all_coach_text_and_labels_unsupported_estimates() -> None:
    from src.shared.python.biomechanics.displacement_sheet import displacement_sheet

    name = "<svg/onload=alert(1)>"
    a = replace(trial(), events={name: 6})
    a.channels["xyz"].values[6, 1] = np.nan
    html = displacement_sheet(
        a,
        a,
        Window(name, 100),
        {"xyz": "<script>"},
        labels=("<A>", "B & C"),
        cue="<em>Rotate</em>",
    )
    for phrase in [
        "&lt;script&gt;",
        "&lt;svg/onload=alert(1)&gt;",
        "&lt;A&gt;",
        "B &amp; C",
        "&lt;em&gt;Rotate",
        "Missing endpoint",
        "Incomplete",
    ]:
        assert phrase in html
    assert "<svg" not in html and 'class="scale"' not in html and ">0.0 mm<" not in html


def test_incomplete_sheet_exposes_the_observation_without_an_invented_range() -> None:
    from src.shared.python.biomechanics.displacement_sheet import displacement_sheet

    html = displacement_sheet(trial(), trial(), Window("impact", 50), {"xyz": "Point"})
    assert "2.0 mm" in html
    assert "Shift out of bounds or endpoints meet" in html
    assert 'class="range"' not in html


@pytest.mark.parametrize(
    "channels", [{}, {"xyz": ""}, {"xyz": "x" * 65}, {str(i): str(i) for i in range(7)}]
)
def test_invalid_sheet_choices_are_rejected(channels: dict[str, str]) -> None:
    from src.shared.python.biomechanics.displacement_sheet import displacement_sheet

    with pytest.raises(ValueError):
        displacement_sheet(trial(), trial(), Window("impact", 100), channels)


def test_printed_timing_avoids_false_precision_and_preserves_short_intervals() -> None:
    from src.shared.python.biomechanics.displacement_sheet import displacement_sheet

    a = replace(trial(), times=np.arange(9, dtype=np.float64) / 359)
    page = displacement_sheet(
        a, a, Window("impact", 11.14, tolerance_ms=0.003), {"xyz": "Point"}
    )
    assert "0.003 ms" in page
    assert "11.14 ms · 2 → 6" in page
    assert "5.57–16.71 ms" in page
