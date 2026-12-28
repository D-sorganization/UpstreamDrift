"""Analytical checks for event-relative angular travel and its inverse clock."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.biomechanics.golf_trajectory import GolfMetrics, MetricChannel
from src.shared.python.biomechanics.rotation_timing import rotation_timing, timing_csv

pytestmark = pytest.mark.unit


def trial(values=None, *, clock=None, unit="rad/s", index=2, name="a", label="Club"):
    """Five samples crossing a known central event."""
    time = (
        np.linspace(10.0, 10.2, 5) if clock is None else np.asarray(clock, dtype=float)
    )
    speed = np.ones(len(time)) if values is None else np.asarray(values, dtype=float)
    return GolfMetrics(
        time,
        {"omega": MetricChannel(speed, unit, "rotation magnitude", "world", label)},
        {},
        {},
        name,
        "world",
        {"anchor": index},
        "optical",
    )


def timing(metrics, **kwargs):
    return rotation_timing(metrics, "omega", event="anchor", **kwargs)


def test_clips_to_exact_window_with_nonuniform_samples_and_arbitrary_origin():
    report = timing(trial(clock=[14, 14.04, 14.1, 14.16, 14.21]), window_ms=(-80, 70))
    assert report.reason is None
    assert report.total_deg == pytest.approx(np.degrees(0.15))
    assert report.early_ms == pytest.approx(-42.5)
    assert report.middle_ms == pytest.approx(-5)
    assert report.late_ms == pytest.approx(32.5)
    assert report.span_ms == pytest.approx(75)
    assert report.fraction_at_event == pytest.approx(80 / 150)
    assert report.samples == 3
    assert report.cadence_ms == pytest.approx(55)


def test_inverts_linear_speed_exactly_instead_of_interpolating_area_samples():
    report = timing(trial([0, 1, 2, 3, 4]), window_ms=(-100, 100), central_fraction=0.8)
    assert report.total_deg == pytest.approx(np.degrees(0.4))
    for t, q in zip(
        (report.early_ms, report.middle_ms, report.late_ms),
        (0.1, 0.5, 0.9),
        strict=True,
    ):
        assert t == pytest.approx(200 * np.sqrt(q) - 100, abs=1.0e-9)
    assert report.fraction_at_event == pytest.approx(0.25)


def test_takes_vector_norm_at_samples_and_is_invariant_to_axis_permutations_and_gain():
    speed = np.array([[3, 4, 0], [0, -4, 3], [-3, 4, 0], [4, 0, 3], [0, -4, -3.0]])
    first = timing(trial(speed))
    second = timing(trial(speed[:, ::-1] * 3))
    assert first.total_deg == pytest.approx(np.degrees(1.0))
    assert second.total_deg == pytest.approx(first.total_deg * 3)
    assert first.middle_ms == pytest.approx(second.middle_ms, abs=1.0e-9)
    assert first.span_ms == pytest.approx(100)
    assert first.mode == "vector norm"
    assert first.frame == "world"
    assert first.calibration == "optical"


def test_finds_first_crossing_when_the_middle_falls_on_a_stationary_plateau():
    data = trial([1.0, 0, 0, 0, 1], clock=[0, 0.05, 0.1, 0.15, 0.2])
    assert timing(data).middle_ms == pytest.approx(-50)


@pytest.mark.parametrize(
    ("values", "reason"),
    [
        ([0] * 5, "motion"),
        ([1, 1, np.nan, 1, 1], "missing"),
        ([1, 2, np.inf, 3, 2], "missing"),
        ([0, 1, -0.01, 1, 0], "negative"),
    ],
)
def test_no_surrogate_fraction_on_zero_or_invalid_speed(values, reason):
    result = timing(trial(values))
    assert reason in result.reason.lower()
    assert result.middle_ms is result.early_ms is result.late_ms is None
    assert result.span_ms is result.total_deg is result.fraction_at_event is None


def test_checks_window_support_and_timestamp_gaps_before_clipping():
    short = timing(trial(), window_ms=(-110, 80))
    assert "cover" in short.reason
    result = timing(trial(clock=[0, 0.02, 0.1, 0.12, 0.14]), window_ms=(-5, 30))
    assert "gap" in result.reason
    assert timing(trial([np.nan, 1, 1, 1, np.nan]), window_ms=(-50, 50)).reason is None
    assert (
        "missing"
        in timing(trial([np.nan, 1, 1, 1, np.nan]), window_ms=(-51, 50)).reason
    )


@pytest.mark.parametrize(
    "data",
    [
        trial(index=True),
        trial(index=5),
        trial(clock=[0, 1, 2, 2, 3]),
        trial(clock=[0, np.nan, 2, 3, 4]),
        trial(unit="deg/s"),
        trial([1, 2, 3]),
        trial(np.ones((5, 2))),
    ],
)
def test_refuses_ambiguous_units_events_shapes_or_clocks(data):
    with pytest.raises(ValueError):
        timing(data)


@pytest.mark.parametrize(
    "options",
    [
        {"central_fraction": 0.0},
        {"central_fraction": 1},
        {"central_fraction": np.nan},
        {"window_ms": (30, 40)},
        {"window_ms": (0, 0)},
        {"window_ms": (-50, np.inf)},
        {"max_gap_ms": 0},
        {"max_gap_ms": np.nan},
    ],
)
def test_rejects_bad_parameters(options):
    with pytest.raises(ValueError):
        timing(trial(), **options)


def test_explicit_gap_ceiling_and_absent_channels():
    assert "gap" in timing(trial(), max_gap_ms=48).reason
    with pytest.raises(ValueError, match="anchor"):
        timing(replace(trial(), events={}))
    with pytest.raises(ValueError, match="omega"):
        timing(replace(trial(), channels={}))


def test_csv_includes_definitions_settings_and_missing_explanation_without_free_formula_fields():
    import csv
    import io

    results = [timing(trial(name="=1", label="@label")), timing(trial([0] * 5))]
    result = timing_csv(results)
    rows = list(csv.DictReader(io.StringIO(result)))
    assert len(rows) == 2
    assert rows[0]["source"].endswith("=1")
    assert not rows[0]["source"].startswith("=")
    assert not rows[0]["label"].startswith("@")
    assert float(rows[0]["early_ms"]) == pytest.approx(-50)
    assert float(rows[0]["central_fraction"]) == 0.5
    assert "anchor" in rows[0]["event"]
    assert rows[1]["middle_ms"] == ""
    assert "motion" in rows[1]["reason"]


def test_html_retains_all_traces_and_exposes_coach_selected_windows_without_scripting():
    from src.shared.python.biomechanics.rotation_timing_report import timing_html
    import base64
    import re

    rows = [
        timing(trial(name="<img>", label="A & B")),
        timing(trial([0] * 5)),
        timing(trial(name="<img>"), window_ms=(-50, 50)),
    ]
    html = timing_html(
        rows, title="Speed <A>", note="</style><script>foo()", show_travel=True
    )
    assert "Speed &lt;A&gt;" in html and "&lt;img&gt;" in html and "A &amp; B" in html
    assert "<script" not in html and "<img" not in html
    assert html.count('type="radio"') == 2
    assert html.count('role="img"') == 2
    assert "No rotational motion" in html
    assert "Travel (°)" in html and "Middle 50%" in html
    assert "rad/s" in html and "optical" in html and "50.0 ms" in html
    payload = re.search('base64,([^"]+)', html)
    assert payload
    assert base64.b64decode(payload[1]).decode() == timing_csv(rows)


def test_sheet_hides_optional_totals_and_refuses_mixed_anchors_or_mixed_fractions():
    from src.shared.python.biomechanics.rotation_timing_report import timing_html

    row = timing(trial())
    assert "Travel (°)" not in timing_html([row])
    with pytest.raises(ValueError, match="event"):
        timing_html([row, replace(row, event="contact")])
    with pytest.raises(ValueError, match="fraction"):
        timing_html([row, timing(trial(), central_fraction=0.8)])
    with pytest.raises(ValueError):
        timing_html([])


def test_near_full_window_cannot_cross_before_motion_begins():
    result = timing(trial([0, 0, 0, 0, 1]), central_fraction=np.nextafter(1.0, 0.0))
    assert 50 <= result.early_ms < 51


def test_rounded_zero_has_no_sign_and_print_excludes_actions():
    from src.shared.python.biomechanics.rotation_timing_report import timing_html

    row = timing(trial(), window_ms=(-95.02, 95.0))
    html = timing_html([row])
    assert "−0.0 ms" not in html and "+0.0 ms" not in html
    assert 'class="actions"' in html
    assert "50.00 ms/sample" in html
