"""Contracts for event-specific comparisons of projected marker yaw."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.swing_comparison.events import SwingEvents
from src.shared.python.swing_comparison.separation_report import (
    TurnTrial,
    compare_separation,
)
from src.shared.python.swing_comparison.turn import marker_turn_lines

pytestmark = pytest.mark.unit


def trial(name="Reference", trunk=90, shoulders=100, *, rate=240, fill=0):
    """Create two left/right marker lines and a pelvis with known yaw in degrees."""
    times = np.arange(5) / rate
    markers = {}
    for pair, peak in (
        (("WaistLeft", "WaistRight"), 40),
        (("BackLeft", "BackRight"), trunk),
        (("LShoulderBack", "RShoulderBack"), shoulders),
    ):
        if peak is None:
            continue
        angles = np.deg2rad([0, -peak / 2, -peak, peak / 4, peak / 2])
        left = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(5))) * 0.15
        markers[pair[0]], markers[pair[1]] = left, -left
    if fill:
        markers["BackLeft"][1, :] = np.nan
    events = SwingEvents(0, times[0], 2, times[2], 3, times[3], 4, times[4])
    metrics = marker_turn_lines(markers, times, events, max_gap_s=fill)
    return TurnTrial(name, metrics, events)


def test_signed_comparison_changes_direction_across_methods():
    report = compare_separation(trial(rate=360), [trial("A", 80, 110)], event="top")
    row = report.players[0]
    assert row.trunk_deg == pytest.approx(40)
    assert row.shoulder_deg == pytest.approx(70)
    assert row.trunk_delta_deg == pytest.approx(-10)
    assert row.shoulder_delta_deg == pytest.approx(10)
    assert row.method_difference_deg == pytest.approx(30)
    assert row.time_s == pytest.approx(2 / 240)
    assert row.frame_index == 2 and report.reference.time_s == pytest.approx(2 / 360)
    assert report.reversals == 1 and report.paired_count == 1
    assert report.reference.trunk_delta_deg is None


def test_method_difference_is_paired_and_never_a_difference_of_medians():
    rows = [trial("One", 50, 60), trial("Two", 70, 120), trial("Three", 90, 90)]
    report = compare_separation(trial(), rows, event="top")
    assert report.paired_count == 3
    assert report.median_method_difference_deg == pytest.approx(10)
    assert report.median_trunk_deg == pytest.approx(30)
    assert report.median_shoulder_deg == pytest.approx(50)


def test_partial_swings_cannot_change_the_paired_session_medians():
    report = compare_separation(trial(), [trial("A", 80, 110), trial("B", None, 170)])
    assert report.players[1].trunk_deg is None
    assert report.players[1].shoulder_deg == pytest.approx(130)
    assert report.paired_count == 1
    assert report.median_shoulder_deg == pytest.approx(70)
    assert "unavailable" in report.players[1].trunk_note.lower()
    assert json.loads(report.to_json())["players"][1]["trunk_deg"] is None


def test_missing_reference_retains_valid_channel_but_no_pooled_comparison():
    report = compare_separation(trial(trunk=None), [trial("A")])
    assert report.players[0].trunk_deg == pytest.approx(50)
    assert report.players[0].trunk_delta_deg is None
    assert report.players[0].shoulder_delta_deg == pytest.approx(0)
    assert report.median_method_difference_deg is None
    assert report.paired_count == 0


@pytest.mark.parametrize("part", ["shoulder_girdle", "pelvis"])
def test_incompatible_landmarks_never_contribute_to_reference_deltas(part):
    a = trial("A")
    line = replace(getattr(a.turns, part), points=("model_left", "model_right"))
    a = replace(a, turns=replace(a.turns, **{part: line}))
    row = compare_separation(trial(), [a]).players[0]
    assert row.shoulder_delta_deg is None
    assert "mismatch" in row.shoulder_note.lower()
    assert (row.trunk_delta_deg is None) == (part == "pelvis")


def test_export_records_provenance_fills_and_signed_post_top_angles():
    report = compare_separation(
        trial(), [trial('A "quoted"', 80, 110, fill=0.01)], event="impact"
    )
    data = json.loads(report.to_json())
    assert data["event"] == "impact"
    row = data["players"][0]
    assert row["name"] == 'A "quoted"'
    assert row["trunk_deg"] == pytest.approx(-10)
    assert row["trunk_points"] == ["BackLeft", "BackRight"]
    assert row["filled_marker_frames"] == 1
    assert row["pelvis_points"] == ["WaistLeft", "WaistRight"]
    assert "NaN" not in report.to_json()


def test_refuses_unrelated_clocks_events_and_malformed_inputs():
    a = trial("A")
    with pytest.raises(ValueError, match="time|clock"):
        compare_separation(
            trial(), [replace(a, events=replace(a.events, top_time=0.007))]
        )
    wrong = replace(a.turns.upper_trunk, t=a.turns.upper_trunk.t * 2)
    with pytest.raises(ValueError, match="clock"):
        compare_separation(
            trial(), [replace(a, turns=replace(a.turns, upper_trunk=wrong))]
        )
    with pytest.raises(ValueError, match="event"):
        compare_separation(trial(), [a], event="unknown")
    with pytest.raises(ValueError, match="unique"):
        compare_separation(trial(), [a, a])
    with pytest.raises(ValueError, match="player"):
        compare_separation(trial(), [])
    with pytest.raises(ValueError, match="name"):
        compare_separation(trial(), [replace(a, name="   ")])


def test_no_direction_claim_at_exact_equality_or_noise_floor():
    report = compare_separation(
        trial(), [trial("A", 90, 110), trial("B", 89.999999999, 102)]
    )
    assert report.reversals == 0


def _figure_text(figure):
    from matplotlib.text import Text

    return [t.get_text() for t in figure.findobj(Text) if t.get_text()]


def test_figure_labels_data_sources_and_uniquely_numbers_long_names():
    from src.shared.python.swing_comparison.separation_plot import separation_pages
    from io import BytesIO

    a = trial("One very long player name with $unsafe$ punctuation", 80, 110)
    report = compare_separation(trial(rate=360), [a, trial("B", None, 120, fill=0)])
    (page,) = separation_pages(report)
    text = " ".join(_figure_text(page))
    assert "Upper trunk" in text and "Shoulder girdle" in text
    assert "1 of 2" in text and "40.0°" in text and "70.0°" in text
    assert "01" in text and "…" in text
    assert "Unavailable" in text
    assert "Top" in text
    for fmt in ("png", "svg", "pdf"):
        buf = BytesIO()
        page.savefig(buf, format=fmt)
        assert len(buf.getvalue()) > 3000


def test_report_continues_on_a_common_scale_and_repeats_the_reference():
    from src.shared.python.swing_comparison.separation_plot import separation_pages

    report = compare_separation(
        trial(), [trial(f"Swing {i}", i * 12, 80 + i) for i in range(8)]
    )
    pages = list(separation_pages(report, page_size=3))
    assert len(pages) == 3
    assert len({p.axes[0].get_xlim() for p in pages}) == 1
    assert all("Reference" in " ".join(_figure_text(page)) for page in pages)
    assert "Swing 7" in " ".join(_figure_text(pages[-1]))
    assert "Swing 0" not in " ".join(_figure_text(pages[-1]))
    with pytest.raises(ValueError, match="page"):
        list(separation_pages(report, page_size=0))


def test_plot_distinguishes_incompatible_points_missing_values_and_filled_inputs():
    from src.shared.python.swing_comparison.separation_plot import separation_pages

    a = trial("A", fill=0.01)
    other = replace(a.turns.pelvis, points=("HipL", "HipR"))
    report = compare_separation(
        trial(), [replace(a, turns=replace(a.turns, pelvis=other))]
    )
    (page,) = separation_pages(report)
    text = " ".join(_figure_text(page))
    assert "Landmark mismatch" in text
    assert "filled" in text.lower()
    assert "0 of 1" in text


def test_rejects_disagreement_with_an_existing_separation_series():
    a = trial("A")
    wrong = replace(a.turns.x_factor, turn_deg=a.turns.x_factor.turn_deg + 1)
    with pytest.raises(ValueError, match="disagrees"):
        compare_separation(
            trial(), [replace(a, turns=replace(a.turns, x_factor=wrong))]
        )


def test_equal_or_near_equal_turns_are_both_visible_and_keep_true_abscissas():
    from src.shared.python.swing_comparison.separation_plot import separation_pages

    report = compare_separation(
        trial(), [trial("Equal", 84, 84), trial("Near", 84, 84.1)]
    )
    (page,) = separation_pages(report)
    markers = [line for line in page.axes[0].lines if line.get_marker() in {"o", "^"}]
    assert len(markers) == 6
    for i in (2, 4):
        a, b = markers[i : i + 2]
        assert abs(a.get_ydata()[0] - b.get_ydata()[0]) >= 0.3
        assert a.get_xdata()[0] == pytest.approx(44)
        assert b.get_xdata()[0] == pytest.approx(44 if i == 2 else 44.1)
