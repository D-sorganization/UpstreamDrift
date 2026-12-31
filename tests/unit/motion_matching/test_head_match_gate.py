"""Synthetic-turn tests for the head-orientation gates (#18192)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.motion_matching.capture_match_gates import Verdict
from src.shared.python.motion_matching.head_match_gate import (
    HeadLimits,
    TurnCheck,
    head_fit_verdict,
    turn_checks,
    turn_verdict,
)

pytestmark = pytest.mark.unit

EVENTS = {"P1": 0, "P4": 50, "P7": 80, "P9": 99}
KNOTS = [0, 50, 80, 99]
HEAD = np.interp(np.arange(100), KNOTS, [0.0, 20.0, 5.0, -10.0])
SHOULDERS = np.interp(np.arange(100), KNOTS, [0.0, 100.0, 0.0, -50.0])
RELATIVE = HEAD - SHOULDERS


def test_a_head_that_follows_the_capture_passes_both_gates() -> None:
    checks = turn_checks(RELATIVE, HEAD + 2.0 - SHOULDERS, EVENTS, 5.0)
    assert [c.verdict for c in checks] == [Verdict.PASS] * 3
    assert turn_verdict(checks) is Verdict.PASS
    assert head_fit_verdict(np.full(100, 2.0)) is Verdict.PASS


def test_a_head_locked_to_the_trunk_fails_both_gates() -> None:
    checks = turn_checks(RELATIVE, np.zeros(100), EVENTS, 5.0)
    assert turn_verdict(checks) is Verdict.FAIL
    assert head_fit_verdict(np.abs(RELATIVE)) is Verdict.FAIL


def test_over_turning_shoulders_fail_even_when_the_head_is_right() -> None:
    checks = turn_checks(RELATIVE, HEAD - 1.6 * SHOULDERS, EVENTS, 5.0)
    assert turn_verdict(checks) is Verdict.FAIL


def test_a_short_burst_of_error_fails_on_the_95th_percentile() -> None:
    error = np.full(100, 1.0)
    error[:8] = 15.0
    assert np.sqrt(np.mean(error**2)) < HeadLimits().rms_deg
    assert head_fit_verdict(error) is Verdict.FAIL


def test_noise_larger_than_half_the_turn_is_inconclusive() -> None:
    checks = turn_checks(RELATIVE, RELATIVE, EVENTS, 60.0)
    assert turn_verdict(checks) is Verdict.INCONCLUSIVE


def test_noise_widens_the_tolerance_only_up_to_the_cap() -> None:
    series = np.array([0.0, 50.0])
    span = {"P1": 0, "P4": 1}
    within, beyond = (
        turn_checks(series, series * gain, span, 24.0)[0] for gain in (1.39, 1.45)
    )
    assert (within.verdict, beyond.verdict) == (Verdict.PASS, Verdict.FAIL)


def test_small_turns_are_not_judged_and_missing_events_are_skipped() -> None:
    checks = turn_checks(np.array([0.0, 5.0]), np.zeros(2), {"P1": 0, "P4": 1}, 1.0)
    assert [c.verdict for c in checks] == [None]
    assert turn_verdict(checks) is Verdict.INCONCLUSIVE


def test_gain_is_the_share_of_the_capture_turn() -> None:
    assert TurnCheck("P1", "P4", 40.0, 30.0, 1.0, None).gain == pytest.approx(0.75)


@pytest.mark.parametrize("error", [np.array([]), np.array([np.nan]), np.ones((2, 2))])
def test_head_fit_refuses_bad_series(error: np.ndarray) -> None:
    with pytest.raises(ValueError, match="finite head error"):
        head_fit_verdict(error)


def test_turn_checks_refuse_unequal_series_and_bad_uncertainty() -> None:
    with pytest.raises(ValueError, match="equal-length"):
        turn_checks(np.zeros(3), np.zeros(4), EVENTS, 1.0)
    with pytest.raises(ValueError, match="Uncertainty"):
        turn_checks(RELATIVE, RELATIVE, EVENTS, float("nan"))


def test_limits_must_be_positive_and_ordered() -> None:
    with pytest.raises(ValueError, match="positive"):
        HeadLimits(rms_deg=0.0)
    with pytest.raises(ValueError, match="small-turn"):
        HeadLimits(small_turn_deg=30.0)
