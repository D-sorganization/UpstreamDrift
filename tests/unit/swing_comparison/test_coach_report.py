"""Behaviour contracts for the impact-aligned coaching sheet (#17557)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.shared.python.swing_comparison import (
    ComparisonReport,
    SegmentKinematicPeak,
    compare,
    comparison_to_html,
)
from tests.unit.swing_comparison.test_report import _make_test_motion

pytestmark = pytest.mark.unit


@pytest.fixture
def report() -> ComparisonReport:
    motion = _make_test_motion()
    return compare(motion, replace(motion, t=motion.t + 12.0))


def _with_club(
    report: ComparisonReport, offset: float, speed: float
) -> ComparisonReport:
    metrics = report.metrics_b
    time = report.motion_b_events.impact_time + offset
    peak = SegmentKinematicPeak("club", speed, time, 10)
    seq = replace(metrics.kinematic_sequence, club=peak)
    return replace(report, metrics_b=replace(metrics, kinematic_sequence=seq))


def test_separate_time_origins_and_post_impact_peaks(report: ComparisonReport) -> None:
    first = _with_club(report, -0.016, 123.0)
    second = _with_club(report, 0.012, 245.0)
    pair = replace(
        second, metrics_a=first.metrics_b, motion_a_events=first.motion_b_events
    )
    html = comparison_to_html(pair, segments=("club",))
    assert "-16 ms" in html and "+12 ms" in html and "+28 ms" in html
    assert "After Impact" in html
    assert "Lead Arm" not in html
    assert html.count('class="peak ') == 2


def test_report_uses_each_swings_impact(report: ComparisonReport) -> None:
    event = report.motion_a_events
    before = report.metrics_a.peak_time("club") - event.impact_time
    updated = _with_club(report, before, 250)
    html = updated.to_html(segments=("club",))
    assert 'class="difference">0 ms' in html
    assert "12000 ms" not in html and "-0 ms" not in html
    assert "Backswing" in html and "Downswing" in html


@pytest.mark.parametrize("speed", [0.0, -1.0, float("nan"), float("inf")])
def test_flat_or_invalid_speed_has_no_timing_delta(
    report: ComparisonReport, speed: float
) -> None:
    html = comparison_to_html(_with_club(report, 0.012, speed), segments=("club",))
    assert "No Reliable Peak" in html
    assert "+12 ms" not in html
    assert html.count('class="peak ') == 1
    assert "nan ms" not in html.lower()


def test_mixed_proxies_never_draw_a_comparison(report: ComparisonReport) -> None:
    a = report.metrics_a
    seq = replace(a.kinematic_sequence, thorax_proxy="trunk_back_markers")
    result = replace(report, metrics_a=replace(a, kinematic_sequence=seq))
    html = comparison_to_html(result, segments=("thorax",))
    assert "Different Thorax Proxies" in html
    assert "Back Markers" in html and "Shoulder Line" in html
    assert 'class="peak ' not in html


def test_local_only_and_escaped(report: ComparisonReport) -> None:
    html = comparison_to_html(
        report,
        reference="Baseline & retest",
        player="<script>run()</script>",
        note="Hold <finish> & reset",
        segments=("club", "pelvis"),
    )
    assert "Baseline &amp; retest" in html and "&lt;script&gt;" in html
    assert "Hold &lt;finish&gt; &amp; reset" in html
    assert "<script" not in html and "https:" not in html
    assert html.index("Club") < html.index("Pelvis")
    assert "@media print" in html
    assert "prefers-color-scheme" in html


@pytest.mark.parametrize("segments", [(), ("unknown",), ("club", "club")])
def test_invalid_focus_is_rejected(
    report: ComparisonReport, segments: tuple[str, ...]
) -> None:
    with pytest.raises(ValueError, match="segments"):
        comparison_to_html(report, segments=segments)


def test_invalid_labels_and_inputs_are_rejected(report: ComparisonReport) -> None:
    with pytest.raises(ValueError, match="player"):
        comparison_to_html(report, player="  ")
    with pytest.raises(TypeError, match="ComparisonReport"):
        comparison_to_html(object())  # type: ignore[arg-type]


def test_nonfinite_times_and_tempo_do_not_leak_into_the_sheet(
    report: ComparisonReport,
) -> None:
    metrics = report.metrics_b
    tempo = replace(metrics.tempo, tempo_ratio=float("inf"))
    result = replace(report, metrics_b=replace(metrics, tempo=tempo))
    html = _with_club(result, float("nan"), 200).to_html(segments=("club",))
    assert "Tempo Unavailable" in html and "No Reliable Peak" in html
    assert "nan ms" not in html.lower()


def test_unknown_labels_and_oversized_cues(report: ComparisonReport) -> None:
    with pytest.raises(ValueError, match="note"):
        report.to_html(note="x" * 601)
    with pytest.raises(TypeError, match="reference"):
        report.to_html(reference=4)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Unknown"):
        report.to_html(unknown="unused")  # type: ignore[call-arg]
