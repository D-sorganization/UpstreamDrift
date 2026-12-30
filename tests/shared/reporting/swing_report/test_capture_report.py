"""One swing as a portable report: manifest, order and curves (#17825)."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from typing import Any

import numpy as np
import pytest

from src.shared.python.reporting.swing_report.capture_manifest import analyze_capture
from src.shared.python.reporting.swing_report.capture_report import (
    capture_report,
    read_report,
)
from tests.shared.reporting.swing_report import _synthetic_swing as syn

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


@pytest.fixture(scope="module")
def built() -> dict[str, Any]:
    return capture_report(syn.make_capture(shaft=syn.SHAFT), label="Before")


@pytest.fixture
def doc(built: dict[str, Any]) -> dict[str, Any]:
    return deepcopy(built)


def test_report_is_json_and_reads_back_unchanged(doc: dict[str, Any]) -> None:
    text = json.dumps(doc, allow_nan=False)
    assert read_report(json.loads(text)).document == doc
    assert (doc["kind"], doc["label"]) == ("swing", "Before")


def test_event_metrics_are_read_from_the_published_curves(doc: dict[str, Any]) -> None:
    """One definition per quantity: the event value lies on its own curve."""
    curves, manifest = doc["curves"], doc["manifest"]
    checked = 0
    for name, curve in curves["series"].items():
        for event, moment in manifest["events"].items():
            channel = manifest["metrics"].get(f"{name}_{event.lower()}")
            if channel and "value" in channel:
                at = moment["elapsed_ms"], curves["elapsed_ms"]
                assert channel["value"] == pytest.approx(
                    np.interp(*at, curve["values"])
                )
                half = (channel["bounds"][1] - channel["bounds"][0]) / 2
                assert half == pytest.approx(
                    np.interp(*at, curve["limits"]), rel=1e-6, abs=1e-9
                )
                assert channel["units"] == curve["units"]
                checked += 1
    assert checked == 47


def test_curves_cover_every_convention_and_keep_capture_time(
    doc: dict[str, Any],
) -> None:
    curves = doc["curves"]
    np.testing.assert_allclose(curves["elapsed_ms"], (syn.TIMES - 0.5) * 1e3)
    club = np.array(curves["series"]["sequence_fsp_normal_club"]["values"])
    np.testing.assert_allclose(club, np.degrees(syn.rate("club")), atol=8.0)
    assert {
        "sequence_norm_pelvis",
        "sequence_global_z_thorax",
        "axial_roll_club",
        "x_factor_cardan_axial",
        "x_factor_horizontal_projection",
        "lead_flexion",
        "trail_pronation_rate",
        "lead_helical_rate",
    } <= set(curves["series"])


def test_sequence_order_travels_with_the_swing(doc: dict[str, Any]) -> None:
    order = doc["sequence_order"]
    assert order["check"] == "consistent"
    assert order["order"]["fsp_normal"] == list(syn.PEAK_S)
    assert set(order["order"]) == {"norm", "global_z", "fsp_normal"}


def test_missing_frames_are_null_not_zero() -> None:
    capture = syn.make_capture()
    hand = capture.rotations["lead_hand"].copy()
    hand[100:103] = np.nan
    capture.rotations["lead_hand"] = hand
    flexion = capture_report(capture, label="Gap")["curves"]["series"]["lead_flexion"]
    assert flexion["values"][101] is None
    assert flexion["limits"][101] is None
    assert flexion["values"][99] is not None


def test_a_bare_manifest_is_a_swing_without_curves() -> None:
    manifest = analyze_capture(syn.make_capture()).manifest.to_dict()
    reading = read_report(manifest)
    assert reading.kind == "swing"
    assert reading.curves is None
    assert reading.document["curves"] is None
    assert reading.document["sequence_order"] is None
    assert read_report(reading.document).document == reading.document


def _set(doc: dict[str, Any], path: tuple[Any, ...], value: Any) -> None:
    for key in path[:-1]:
        doc = doc[key]
    doc[path[-1]] = value


SERIES = ("curves", "series", "lead_flexion")


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("label",), " "),
        (("label",), 3),
        (("extra",), 1),
        (("schema_version",), "2.0.0"),
        (("kind",), "swings"),
        (("curves", "elapsed_ms", 3), 0.0),
        (("curves", "elapsed_ms", 3), None),
        (("curves", "elapsed_ms"), "0"),
        (("curves", "extra"), 1),
        ((*SERIES, "units"), ""),
        ((*SERIES, "values"), [1.0]),
        ((*SERIES, "values", 0), True),
        ((*SERIES, "values", 0), "1"),
        ((*SERIES, "values", 0), float("nan")),
        ((*SERIES, "limits", 0), -1.0),
        ((*SERIES, "limits", 0), None),
        (("curves", "series"), []),
        (("sequence_order", "check"), "good"),
        (("sequence_order", "order", "norm"), ["pelvis", "pelvis"]),
        (("sequence_order", "order", "norm"), ["pelvis", "club"]),
        (("sequence_order", "order", "axial_roll"), ["pelvis"]),
        (("manifest", "handedness"), "both"),
    ],
)
def test_malformed_reports_are_refused(
    doc: dict[str, Any], path: tuple[Any, ...], value: Any
) -> None:
    _set(doc, path, value)
    with pytest.raises(ValueError):
        read_report(doc)


@pytest.mark.parametrize("bad", [None, [], "swing", {}, {"kind": "capture"}])
def test_other_documents_are_refused(bad: Any) -> None:
    with pytest.raises(ValueError):
        read_report(bad)


def test_averaged_reference_holds_event_values_only() -> None:
    reading = read_report(syn.averaged_reference())
    assert reading.kind == "averaged"
    assert reading.curves is None
    assert reading.sequence_order is None
    assert set(reading.metrics) == {"lead_flexion_top", "x_factor_cardan_axial_top"}


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("sample_count",), 1),
        (("sample_count",), True),
        (("metrics",), {}),
        (("metrics", "lead_flexion_top", "event"), "P6"),
        (("metrics", "lead_flexion_top", "bounds"), [90.0, 95.0]),
        (("metrics", "lead_flexion_top", "units"), None),
        (("events", "Top", "limit_ms"), -1.0),
        (("events", "Impact"), {"from_impact_ms": 1.0, "limit_ms": 0.0}),
        (("sequence_order",), {}),
        (("curves",), None),
    ],
)
def test_malformed_averages_are_refused(path: tuple[Any, ...], value: Any) -> None:
    doc = syn.averaged_reference()
    _set(doc, path, value)
    with pytest.raises(ValueError):
        read_report(doc)


@pytest.mark.parametrize("drop_event", [False, True])
def test_an_average_cannot_claim_a_sequence(drop_event: bool) -> None:
    doc = syn.averaged_reference()
    channel = dict(doc["metrics"]["lead_flexion_top"])
    name = "sequence_fsp_normal_club_peak_speed"
    if drop_event:
        del channel["event"]
        name = "lead_flexion"
    doc["metrics"][name] = channel
    with pytest.raises(ValueError, match="event value"):
        read_report(doc)


def test_playback_carries_the_drawn_lines_in_world_metres(doc: dict[str, Any]) -> None:
    lines = doc["playback"]["lines"]
    assert {len(frames) for frames in lines.values()} == {len(syn.TIMES)}
    head = np.array([frame[-1] for frame in lines["club"]])
    np.testing.assert_allclose(head, syn.make_swing().clubhead_m, atol=1e-4)


def test_playback_shows_missing_points_as_null_and_may_be_absent() -> None:
    capture = syn.make_capture()
    arm = capture.lines_m["lead_arm"].copy()
    arm[50, 0, 2] = np.nan
    lines = {**capture.lines_m, "lead_arm": arm}
    doc = capture_report(replace(capture, lines_m=lines), label="Gap")
    frame = doc["playback"]["lines"]["lead_arm"][50]
    assert frame[0] is None
    assert frame[1] is not None
    assert capture_report(replace(capture, lines_m={}), label="x")["playback"] is None


def test_a_report_saved_without_playback_still_reads(doc: dict[str, Any]) -> None:
    del doc["playback"]
    assert read_report(doc).document["playback"] is None


@pytest.mark.parametrize(
    "lines",
    [
        {},
        [],
        {"club": []},
        {"club": [[[0.0, 0.0, 0.0]]] * 376},
        {"club": [[[0.0, 0.0], None]] * 376},
        {"club": [[[0.0, 0.0, "1"], None]] * 376},
        {"club": [[None, None]] * 375 + [[None] * 3]},
    ],
)
def test_malformed_playback_is_refused(doc: dict[str, Any], lines: Any) -> None:
    doc["playback"]["lines"] = lines
    with pytest.raises(ValueError, match="playback"):
        read_report(doc)


def test_playback_needs_one_frame_per_clock_entry(doc: dict[str, Any]) -> None:
    doc["playback"]["elapsed_ms"] = doc["playback"]["elapsed_ms"][:-1]
    with pytest.raises(ValueError, match="playback"):
        read_report(doc)
