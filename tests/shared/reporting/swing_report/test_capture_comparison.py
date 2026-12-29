"""Impact-aligned comparison of two swings (#17825), synthetic only."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from typing import Any

import numpy as np
import pytest

from src.shared.python.reporting.swing_report.capture_comparison import (
    compare_reports,
)
from src.shared.python.reporting.swing_report.capture_report import capture_report
from tests.shared.reporting.swing_report import _synthetic_swing as syn

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

DELAY_FRAMES = 25
WIDER_DEG = 6.0
LIMIT_RAD = float(np.radians(0.02))


def _report(label: str, *, late: bool = False, flexion_deg: float = 0.0) -> dict:
    """The analytic swing, optionally started late or with a bowed lead wrist."""
    capture = syn.make_capture(rotation_limit_rad=LIMIT_RAD)
    rotations = dict(capture.rotations)
    if flexion_deg:
        angle = np.radians(flexion_deg) * syn.SIDE_SIGN["L"][0]
        bow = syn.Rotation.from_euler("z", angle).as_matrix()
        forearm, hand = rotations["lead_forearm"], rotations["lead_hand"]
        rotations["lead_hand"] = forearm @ bow @ forearm.transpose(0, 2, 1) @ hand
    capture = replace(capture, rotations=rotations)
    if late:
        hold = lambda a: np.concatenate([np.repeat(a[:1], DELAY_FRAMES, axis=0), a])  # noqa: E731
        shift = DELAY_FRAMES * syn.DT
        context = capture.context
        capture = replace(
            capture,
            times_s=syn.TIMES[0] + np.arange(len(syn.TIMES) + DELAY_FRAMES) * syn.DT,
            rotations={k: hold(v) for k, v in rotations.items()},
            clubhead_m=hold(capture.clubhead_m),
            context=replace(
                context,
                address_s=context.address_s + shift,
                impact_s=context.impact_s + shift,
                finish_s=syn.FINISH_S + shift,
                plane_window_s=tuple(t + shift for t in context.plane_window_s),
            ),
        )
    return capture_report(capture, label=label)


@pytest.fixture(scope="module")
def before() -> dict[str, Any]:
    return _report("Before")


@pytest.fixture(scope="module")
def after() -> dict[str, Any]:
    return _report("After", late=True, flexion_deg=WIDER_DEG)


@pytest.fixture(scope="module")
def result(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    return compare_reports(before, after)


def _rows(result: dict[str, Any], table: str) -> dict[str, dict[str, Any]]:
    return {row["name"]: row for row in result[table]}


def test_delta_is_comparison_minus_baseline(
    result: dict[str, Any], before: dict[str, Any], after: dict[str, Any]
) -> None:
    json.dumps(result, allow_nan=False)
    row = _rows(result, "metrics")["lead_flexion_impact"]
    assert row["delta"] == pytest.approx(WIDER_DEG, abs=1e-6)
    assert row["delta"] == row["comparison"] - row["baseline"]
    assert row["status"] == "exceeds_uncertainty"
    assert (row["units"], row["event"]) == ("deg", "Impact")
    swapped = _rows(compare_reports(after, before), "metrics")["lead_flexion_impact"]
    assert swapped["delta"] == pytest.approx(-WIDER_DEG, abs=1e-6)


def test_delta_bounds_combine_both_uncertainties(
    result: dict[str, Any], before: dict[str, Any], after: dict[str, Any]
) -> None:
    for name, row in _rows(result, "metrics").items():
        if row["delta"] is None:
            continue
        low, high = before["manifest"]["metrics"][name]["bounds"]
        other_low, other_high = after["manifest"]["metrics"][name]["bounds"]
        assert row["bounds"] == pytest.approx([other_low - high, other_high - low])
        exceeds = row["bounds"][0] > 0 or row["bounds"][1] < 0
        assert row["status"] == ("exceeds" if exceeds else "within") + "_uncertainty"


def test_unchanged_quantities_stay_within_uncertainty(result: dict[str, Any]) -> None:
    rows = _rows(result, "metrics")
    for name in ("trail_flexion_impact", "x_factor_cardan_axial_top"):
        assert rows[name]["status"] == "within_uncertainty", name


def test_events_align_at_impact_with_one_frame_each(result: dict[str, Any]) -> None:
    rows = _rows(result, "events")
    assert list(rows) == ["Address", "Top", "P6", "Impact", "Finish"]
    impact = rows["Impact"]
    assert (impact["baseline_ms"], impact["comparison_ms"]) == (0.0, 0.0)
    assert (impact["delta_ms"], impact["status"]) == (0.0, "aligned")
    top = rows["Top"]
    assert top["baseline_ms"] < 0
    assert top["delta_ms"] == pytest.approx(0.0, abs=1.0)
    assert top["bounds_ms"] == pytest.approx([top["delta_ms"] - 8, top["delta_ms"] + 8])
    assert top["status"] == "within_uncertainty"


def test_curves_share_impact_and_keep_each_elapsed_clock(
    result: dict[str, Any], before: dict[str, Any], after: dict[str, Any]
) -> None:
    curves = result["curves"]
    grid = np.array(curves["from_impact_ms"])
    assert 0.0 in grid.round(6)
    for side, doc in (("baseline", before), ("comparison", after)):
        impact_ms = -doc["manifest"]["clock"]["impact_offset_ms"]
        np.testing.assert_allclose(curves[f"{side}_elapsed_ms"], grid + impact_ms)
    # The late start disappears once Impact is shared; no time is stretched.
    club = curves["series"]["sequence_fsp_normal_club"]
    np.testing.assert_allclose(club["delta"][2:], 0.0, atol=1e-6)
    np.testing.assert_allclose(
        curves["series"]["lead_flexion"]["delta"][1:], WIDER_DEG, atol=1e-6
    )


def test_shading_follows_the_uncertainty_of_each_sample(result: dict[str, Any]) -> None:
    for name, curve in result["curves"]["series"].items():
        for delta, limit, exceeds in zip(
            curve["delta"], curve["limit"], curve["exceeds"], strict=True
        ):
            expected = None if delta is None or limit is None else abs(delta) > limit
            assert exceeds is expected, name
    assert all(result["curves"]["series"]["lead_flexion"]["exceeds"][1:])
    assert not any(result["curves"]["series"]["trail_flexion"]["exceeds"][1:])


def test_shading_allows_one_frame_of_impact_error(before: dict[str, Any]) -> None:
    """A one-frame Impact slip alone must not shade a fast-changing curve."""
    slipped = deepcopy(before)
    clock, events = slipped["manifest"]["clock"], slipped["manifest"]["events"]
    clock["impact_offset_ms"] -= 4.0
    events["Impact"]["elapsed_ms"] += 4.0
    curve = compare_reports(before, slipped)["curves"]["series"][
        "sequence_fsp_normal_club"
    ]
    assert max(abs(d) for d in curve["delta"] if d is not None) > 50
    assert not any(curve["exceeds"])


def test_order_checks_are_reported_side_by_side(result: dict[str, Any]) -> None:
    order = result["sequence_order"]
    assert order["baseline"]["check"] == order["comparison"]["check"] == "consistent"


def test_percent_is_given_for_speeds_only(result: dict[str, Any]) -> None:
    rows = _rows(result, "metrics")
    speed = rows["sequence_fsp_normal_club_peak_speed"]
    assert speed["percent"] == pytest.approx(0.0, abs=1e-6)
    assert rows["lead_flexion_impact"]["percent"] is None


def test_missing_and_mismatched_values_are_reasons(before: dict[str, Any]) -> None:
    other = deepcopy(before)
    metrics = other["manifest"]["metrics"]
    metrics["lead_flexion_top"] = {
        "units": "deg",
        "reason": "missing_input",
        "detail": "No hand",
    }
    metrics["trail_flexion_top"]["units"] = "rad"
    metrics["lead_flexion_impact"]["event"] = "P6"
    del metrics["lead_pronation_top"]
    rows = _rows(compare_reports(before, other), "metrics")
    for name, reason in {
        "lead_flexion_top": "comparison: No hand",
        "trail_flexion_top": "units differ",
        "lead_flexion_impact": "events differ",
        "lead_pronation_top": "comparison: not reported",
        "shaft_lead_lag": "No flexible-shaft fit",
    }.items():
        assert rows[name]["status"] == "unavailable", name
        assert reason in rows[name]["reason"], name
        assert rows[name]["delta"] is rows[name]["bounds"] is None


def test_manifest_only_inputs_compare_without_curves(before: dict[str, Any]) -> None:
    result = compare_reports(before, before["manifest"])
    assert result["curves"] is None
    assert result["sequence_order"] is None
    assert any("curves" in note for note in result["notes"])
    assert _rows(result, "metrics")["lead_flexion_top"]["delta"] == 0.0


@pytest.mark.parametrize("average_first", [True, False])
def test_average_mode_compares_event_values_only(
    before: dict[str, Any], average_first: bool
) -> None:
    pair = [syn.averaged_reference(), before]
    result = compare_reports(*(pair if average_first else reversed(pair)))
    assert result["pairing"] == "averaged_reference"
    assert result["curves"] is None
    assert result["sequence_order"] is None
    assert [row["name"] for row in result["events"]] == ["Top", "Impact"]
    rows = _rows(result, "metrics")
    assert set(rows) == {"lead_flexion_top", "x_factor_cardan_axial_top"}
    value = before["manifest"]["metrics"]["lead_flexion_top"]["value"]
    sign = 1 if average_first else -1
    assert rows["lead_flexion_top"]["delta"] == pytest.approx(sign * (value - 5.0))
    assert any("event values" in note for note in result["notes"])


def test_pairing_names_the_kind_of_comparison(before: dict[str, Any]) -> None:
    assert compare_reports(before, before)["pairing"] == "swing_change"
    shots = compare_reports(before, before, pairing="shot_type")
    assert shots["pairing"] == "shot_type"
    with pytest.raises(ValueError, match="pairing"):
        compare_reports(before, before, pairing="tour")
    with pytest.raises(ValueError, match="average"):
        compare_reports(before, before, pairing="averaged_reference")
    with pytest.raises(ValueError, match="average"):
        compare_reports(before, syn.averaged_reference(), pairing="shot_type")


def test_different_handedness_is_noted(before: dict[str, Any]) -> None:
    left = capture_report(syn.make_capture("left"), label="Left")
    result = compare_reports(before, left)
    assert any("handed" in note for note in result["notes"])
