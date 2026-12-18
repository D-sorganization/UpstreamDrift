"""MLM2PRO receipt-time shot matching with an unknown delivery delay (#16852 P1)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from src.motion_capture.rig.hackmotion.shot_matching import (
    DELIVERY_DELAY_UNKNOWN,
    ShotMatchStatus,
    ShotReceipt,
    SwingMark,
    load_shot_matching_settings,
    match_shots,
)

pytestmark = pytest.mark.unit

SETTINGS = load_shot_matching_settings()
NS = 1_000_000_000
MAX_NS = round(SETTINGS.max_receipt_delay_s * NS)
T0 = 10 * NS


def _swing(name: str, at_ns: int) -> SwingMark:
    return SwingMark(swing_id=name, mark_ns=at_ns)


def _shot(name: str, at_ns: int) -> ShotReceipt:
    return ShotReceipt(shot_id=name, rx_host_ns=at_ns)


def test_a_shot_received_inside_the_window_matches_its_swing() -> None:
    report = match_shots([_swing("s1", T0)], [_shot("m1", T0 + MAX_NS // 2)], SETTINGS)
    (match,) = report.matches
    assert (match.swing_id, match.shot_id) == ("s1", "m1")
    assert match.status is ShotMatchStatus.MATCHED
    assert match.receipt_gap_ns == MAX_NS // 2
    assert match.delivery_delay == DELIVERY_DELAY_UNKNOWN
    assert report.unmatched_swing_ids == () and report.unmatched_shot_ids == ()


def test_the_window_is_closed_at_both_ends() -> None:
    at_mark = match_shots([_swing("s1", T0)], [_shot("m1", T0)], SETTINGS)
    at_limit = match_shots([_swing("s1", T0)], [_shot("m1", T0 + MAX_NS)], SETTINGS)
    assert at_mark.matches[0].receipt_gap_ns == 0
    assert at_limit.matches[0].receipt_gap_ns == MAX_NS


def test_a_shot_before_the_mark_never_matches() -> None:
    """A receipt cannot precede the swing that produced it."""
    report = match_shots([_swing("s1", T0)], [_shot("m1", T0 - 1)], SETTINGS)
    assert report.matches == ()
    assert report.unmatched_shot_ids == ("m1",)
    assert report.unmatched_swing_ids == ("s1",)


def test_a_shot_after_the_window_never_matches() -> None:
    report = match_shots([_swing("s1", T0)], [_shot("m1", T0 + MAX_NS + 1)], SETTINGS)
    assert report.matches == ()
    assert report.unmatched_shot_ids == ("m1",)


def test_two_swings_inside_one_window_make_the_shot_ambiguous() -> None:
    swings = [_swing("s1", T0), _swing("s2", T0 + MAX_NS // 4)]
    report = match_shots(swings, [_shot("m1", T0 + MAX_NS // 2)], SETTINGS)
    assert report.matches == ()
    assert report.ambiguous_shot_ids == ("m1",)
    assert report.unmatched_swing_ids == ("s1", "s2")


def test_two_shots_for_one_swing_are_both_ambiguous() -> None:
    shots = [_shot("m1", T0 + 1), _shot("m2", T0 + 2)]
    report = match_shots([_swing("s1", T0)], shots, SETTINGS)
    assert report.matches == ()
    assert report.ambiguous_shot_ids == ("m1", "m2")
    assert report.unmatched_swing_ids == ("s1",)


def test_leftover_shots_are_reported_in_receipt_order() -> None:
    shots = [
        _shot("late", T0 + 2),
        _shot("early", T0 + 1),
        _shot("far", T0 + 5 * MAX_NS),
    ]
    report = match_shots([_swing("s1", T0)], shots, SETTINGS)
    assert report.ambiguous_shot_ids == ("early", "late")
    assert report.unmatched_shot_ids == ("far",)


def test_separate_swings_match_their_own_shots_in_order() -> None:
    gap = MAX_NS * 3
    swings = [_swing("s2", T0 + gap), _swing("s1", T0)]
    shots = [_shot("m2", T0 + gap + 5), _shot("m1", T0 + 7)]
    report = match_shots(swings, shots, SETTINGS)
    assert [(m.swing_id, m.shot_id) for m in report.matches] == [
        ("s1", "m1"),
        ("s2", "m2"),
    ]


def test_a_swing_without_a_shot_is_reported_not_dropped() -> None:
    report = match_shots(
        [_swing("s1", T0), _swing("s2", T0 + 5 * MAX_NS)], [], SETTINGS
    )
    assert report.unmatched_swing_ids == ("s1", "s2")


def test_empty_inputs_give_an_empty_report() -> None:
    report = match_shots([], [], SETTINGS)
    assert report.matches == () and report.ambiguous_shot_ids == ()


def test_manifest_block_labels_the_delay_unknown_and_never_exposure_time() -> None:
    report = match_shots([_swing("s1", T0)], [_shot("m1", T0 + 9)], SETTINGS)
    block = report.to_manifest()
    assert block["delivery_delay"] == DELIVERY_DELAY_UNKNOWN
    assert block["clock_domain"] == "host_monotonic_arrival"
    assert block["matches"] == [
        {"swing_id": "s1", "shot_id": "m1", "receipt_gap_ns": 9, "status": "matched"}
    ]
    json.dumps(block)


@pytest.mark.parametrize("bad", [True, 1.5, "1", None, math.nan])
def test_non_integer_times_are_refused(bad: object) -> None:
    with pytest.raises(TypeError, match="nanoseconds"):
        match_shots([_swing("s1", bad)], [], SETTINGS)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="nanoseconds"):
        match_shots([], [_shot("m1", bad)], SETTINGS)  # type: ignore[arg-type]


def test_negative_times_are_refused() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        match_shots([_swing("s1", -1)], [], SETTINGS)


@pytest.mark.parametrize("bad", ["", None, 3])
def test_ids_must_be_non_empty_strings(bad: object) -> None:
    with pytest.raises(TypeError, match="id"):
        match_shots([_swing(bad, T0)], [], SETTINGS)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="id"):
        match_shots([], [_shot(bad, T0)], SETTINGS)  # type: ignore[arg-type]


def test_duplicate_ids_are_refused() -> None:
    with pytest.raises(ValueError, match="duplicate swing"):
        match_shots([_swing("s1", T0), _swing("s1", T0 + 1)], [], SETTINGS)
    with pytest.raises(ValueError, match="duplicate shot"):
        match_shots([], [_shot("m1", T0), _shot("m1", T0 + 1)], SETTINGS)


def test_wrong_element_types_are_refused() -> None:
    with pytest.raises(TypeError, match="SwingMark"):
        match_shots(["s1"], [], SETTINGS)  # type: ignore[list-item]
    with pytest.raises(TypeError, match="ShotReceipt"):
        match_shots([], ["m1"], SETTINGS)  # type: ignore[list-item]


def test_settings_are_loaded_from_the_json_file_with_a_basis() -> None:
    assert SETTINGS.max_receipt_delay_s > 0
    assert SETTINGS.max_receipt_delay_ns == round(SETTINGS.max_receipt_delay_s * NS)


@pytest.mark.parametrize("value", [0, -1.0, True, "3", math.inf, math.nan])
def test_settings_reject_a_bad_window(tmp_path: Path, value: object) -> None:
    raw = json.loads(
        (
            Path(__file__).resolve().parents[4]
            / "src/config/capture_rig_shot_matching.json"
        ).read_text(encoding="utf-8")
    )
    raw["max_receipt_delay_s"] = value
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(raw, allow_nan=True), encoding="utf-8")
    with pytest.raises((TypeError, ValueError), match="max_receipt_delay_s"):
        load_shot_matching_settings(path)


def test_settings_reject_another_schema(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"schema_version": "other/1"}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_shot_matching_settings(path)
