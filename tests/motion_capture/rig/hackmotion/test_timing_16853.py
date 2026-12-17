"""Prompted tap windows and the ADR-0041 timing-quality verdict (#16853)."""

from __future__ import annotations

import math

import pytest

from src.motion_capture.rig.hackmotion.settings import load_hackmotion_settings
from src.motion_capture.rig.hackmotion.timing import (
    TapWindowDetector,
    TimingQuality,
    assess_timing,
)

pytestmark = pytest.mark.unit

SETTINGS = load_hackmotion_settings()
ALIASES = SETTINGS.expected_wrists
NS = 1_000_000_000
WINDOW_NS = int(SETTINGS.tap.window_s * NS)
GAP_NS = int(SETTINGS.tap.max_pair_gap_s * NS)


def _detector() -> TapWindowDetector:
    return TapWindowDetector(ALIASES, SETTINGS.tap)


def _tap_both(det: TapWindowDetector, t_ns: int, skew_ns: int = 0) -> list[bool]:
    return [det.offer(ALIASES[0], t_ns), det.offer(ALIASES[1], t_ns + skew_ns)]


def test_a_practice_waggle_before_the_prompt_cannot_count() -> None:
    det = _detector()
    assert _tap_both(det, 10 * NS) == [False, False]
    det.open_window(20 * NS)
    assert det.anchors == ()
    assert det.rejected_taps == len(ALIASES)
    assert assess_timing(det.anchors, SETTINGS.tap).quality is TimingQuality.UNANCHORED


def test_a_tap_after_the_window_expires_is_rejected() -> None:
    det = _detector()
    det.open_window(0)
    assert _tap_both(det, WINDOW_NS + 1) == [False, False]
    assert det.anchors == ()


def test_one_prompted_tap_anchors_offset_only() -> None:
    det = _detector()
    det.open_window(0)
    skew = GAP_NS // 2
    assert _tap_both(det, NS, skew) == [True, True]
    verdict = assess_timing(det.anchors, SETTINGS.tap)
    assert verdict.quality is TimingQuality.ANCHORED_1TAP
    assert verdict.offsets_s[0][ALIASES[1]] == pytest.approx(skew / NS)
    assert verdict.drift_s_per_s is None
    assert verdict.offset_uncertainty_s == pytest.approx(
        math.sqrt(2) * SETTINGS.tap.timing_uncertainty_s
    )


def test_two_prompted_taps_anchor_offset_and_drift() -> None:
    det = _detector()
    det.open_window(0)
    _tap_both(det, NS, 0)
    later = 60 * NS
    det.open_window(later)
    skew = GAP_NS // 4
    _tap_both(det, later + NS, skew)
    verdict = assess_timing(det.anchors, SETTINGS.tap)
    assert verdict.quality is TimingQuality.ANCHORED_2TAP
    elapsed_s = (later + NS - NS) / NS
    assert verdict.drift_s_per_s is not None
    assert verdict.offset_uncertainty_s is not None
    assert verdict.drift_s_per_s[ALIASES[1]] == pytest.approx((skew / NS) / elapsed_s)
    assert verdict.drift_uncertainty_s_per_s == pytest.approx(
        math.sqrt(2) * verdict.offset_uncertainty_s / elapsed_s
    )
    record = verdict.to_dict()
    assert record["quality"] == "anchored_2tap"
    assert record["clock_domain"] == "host_monotonic_arrival"
    assert record["arrival_is_exposure"] is False


def test_taps_too_far_apart_do_not_form_an_anchor() -> None:
    det = _detector()
    det.open_window(0)
    _tap_both(det, NS, GAP_NS + 1)
    assert det.anchors == ()


def test_one_window_yields_at_most_one_anchor() -> None:
    det = _detector()
    det.open_window(0)
    _tap_both(det, NS)
    assert _tap_both(det, 2 * NS) == [False, False]
    assert len(det.anchors) == 1


def test_unknown_alias_is_a_contract_error() -> None:
    det = _detector()
    det.open_window(0)
    with pytest.raises(ValueError, match="alias"):
        det.offer("not-a-wrist", NS)


@pytest.mark.parametrize("bad", [True, 1.5, "0", None])
def test_tap_time_must_be_integer_ns(bad: object) -> None:
    det = _detector()
    det.open_window(0)
    with pytest.raises(TypeError, match="host_ns"):
        det.offer(ALIASES[0], bad)  # type: ignore[arg-type]


def test_detector_needs_distinct_aliases() -> None:
    with pytest.raises(ValueError, match="aliases"):
        TapWindowDetector((ALIASES[0], ALIASES[0]), SETTINGS.tap)
