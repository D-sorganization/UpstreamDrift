"""Phase events, phase clock and channel rules on synthetic swings (#18130)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.swing_comparison import phase_sync as ps
from src.shared.python.swing_comparison.motion import SwingMotion

pytestmark = pytest.mark.unit
A = ps.PhaseEvents(0.0, 0.70, 0.75, 0.90, 0.95, 1.60)
B = ps.PhaseEvents(0.2, 1.10, 1.18, 1.31, 1.35, 2.05)


def _swing(backswing_s: float, downswing_s: float, rate: float = 240.0) -> SwingMotion:
    """Return a planar swing whose shaft angle eases between known events."""
    still = 0.3
    knots = np.cumsum([still, backswing_s, downswing_s, 0.6])
    t = np.arange(0.0, knots[-1] + 0.3, 1.0 / rate)
    back = np.clip((t - knots[0]) / backswing_s, 0.0, 1.0)
    down = np.clip((t - knots[1]) / downswing_s, 0.0, 1.0)
    thru = np.clip((t - knots[2]) / 0.6, 0.0, 1.0)
    # Shaft angle from straight down: 0 at address, 200 deg at the top.
    angle = np.radians(
        200.0 * (3 * back**2 - 2 * back**3)
        - 200.0 * down**2
        - (400.0 / downswing_s) * 0.6 * (thru - thru**2 + thru**3 / 3.0)
    )
    axis = np.stack([-np.sin(angle), 0.0 * angle, -np.cos(angle)], axis=1)
    grip = np.array([0.0, 0.0, 1.0]) + 0.5 * axis
    return SwingMotion(
        t=t, markers={"wrist": grip}, club_head=grip + axis, grip=grip, shaft_axis=axis
    )


def test_detects_six_ordered_events_with_level_shaft_at_delta() -> None:
    motion = _swing(0.8, 0.25)
    events = ps.detect_phase_events(motion, lead_wrist="wrist")
    assert events.top == pytest.approx(1.1, abs=0.02)
    assert events.impact == pytest.approx(1.35, abs=0.02)
    # 200 deg * (1 - x^2) = 90 deg gives the analytic shaft-level time.
    assert events.delta == pytest.approx(1.1 + 0.25 * np.sqrt(0.55), abs=0.005)
    assert events.top < events.transition < events.delta


def test_missing_wrist_or_shaft_fails_closed() -> None:
    motion = _swing(0.8, 0.25)
    with pytest.raises(ValueError, match="lead wrist"):
        ps.detect_phase_events(motion, lead_wrist="absent")
    bare = SwingMotion(t=motion.t, markers=motion.markers, club_head=motion.club_head)
    with pytest.raises(ValueError, match="shaft"):
        ps.detect_phase_events(bare, lead_wrist="wrist")


def test_clock_aligns_every_event_and_is_monotone() -> None:
    clock = ps.PhaseClock(A, B)
    assert clock.sync_error_s() <= ps.SYNC_TOLERANCE_S
    mapped = clock.to_other(np.linspace(A.address, A.finish, 2001))
    assert np.all(np.diff(mapped) > 0)
    schedule = clock.schedule(fps=30.0, playback_rate=0.1)
    assert schedule[0] == pytest.approx((A.address, B.address))
    assert schedule[-1, 0] <= A.finish
    assert np.allclose(np.diff(schedule[:, 0]), 0.1 / 30.0)


def test_clock_refuses_times_outside_the_swing() -> None:
    with pytest.raises(ValueError, match="outside"):
        ps.PhaseClock(A, B).to_other(np.array([A.finish + 0.1]))


@pytest.mark.parametrize("bad", [0.70, float("nan")])
def test_events_must_be_finite_and_strictly_ordered(bad: float) -> None:
    with pytest.raises(ValueError, match="strictly"):
        ps.PhaseEvents(0.0, 0.70, bad, 0.90, 0.95, 1.60)


def test_tempo_uses_each_swings_own_time() -> None:
    assert A.tempo().tempo_ratio == pytest.approx(0.70 / 0.25)
    assert B.tempo().backswing_time == pytest.approx(0.90)


@pytest.mark.parametrize(
    ("kind", "same_club", "plausible", "rule"),
    [
        ("angle", False, False, "difference"),
        ("length", False, False, "difference"),
        ("speed", False, False, "ratio"),
        ("ball_flight", False, True, "not_comparable"),
        ("ball_flight", True, True, "difference"),
        ("load", True, False, "not_comparable"),
        ("load", True, True, "difference"),
    ],
)
def test_channel_rules(kind: str, same_club: bool, plausible: bool, rule: str) -> None:
    assert (
        ps.comparison_rule(kind, same_club=same_club, loads_plausible=plausible) == rule
    )


def test_unknown_channel_kind_is_refused() -> None:
    with pytest.raises(ValueError, match="kind"):
        ps.comparison_rule("vibe", same_club=True, loads_plausible=True)
