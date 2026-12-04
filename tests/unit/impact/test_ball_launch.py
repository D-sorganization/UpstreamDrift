"""Verified outgoing velocity/spin initializing real ball flight (#16082 PR-C1)."""

import math
from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.impact import (
    BallLaunchError,
    FaceSample,
    impact_event_from_samples,
    resolve_single_impact,
    sweep_face_ball_contact,
    verified_ball_launch,
)

pytestmark = pytest.mark.unit

BALL = np.array([0.05, 0.0, 0.30])


def _driver_samples():
    n = np.array([math.cos(math.radians(11.0)), 0.0, math.sin(math.radians(11.0))])
    dt = 1.0 / 120.0
    speed = 45.0
    start = BALL[0] - 0.021335 - 0.20
    return (
        FaceSample(1.0, (start, 0.0, 0.30), n, 0.045),
        FaceSample(1.0 + dt, (start + speed * dt, 0.0, 0.30), n, 0.045),
    )


def _head_on_impact():
    before, after = (
        FaceSample(1.0, (-0.05, 0.0, 0.30), (1.0, 0.0, 0.0), 0.045),
        FaceSample(1.0 + 1.0 / 120.0, (0.03, 0.0, 0.30), (1.0, 0.0, 0.0), 0.045),
    )
    return resolve_single_impact(
        sweep_face_ball_contact(before, after, ball_centre_m=BALL)
    )


def test_launch_conditions_reconstruct_from_impulse():
    impact = _head_on_impact()
    launch = verified_ball_launch(impact)
    assert launch.verified, launch.failures
    speed = float(np.linalg.norm(impact.ball_velocity_after_mps))
    lc = launch.launch_conditions
    assert lc.velocity == pytest.approx(speed)
    assert lc.launch_angle == pytest.approx(
        math.asin(impact.ball_velocity_after_mps[2] / speed)
    )
    assert lc.spin_rate == pytest.approx(
        float(np.linalg.norm(impact.ball_spin_after_radps)) * 60.0 / (2.0 * math.pi)
    )
    axis = np.asarray(lc.spin_axis)
    assert float(np.linalg.norm(axis)) == pytest.approx(1.0)


def test_full_driver_pipeline_is_verified_and_backspinning():
    before, after = _driver_samples()
    event = impact_event_from_samples(before, after, BALL)
    assert event is not None
    assert 0.0 < event.contact.fraction_in_interval < 1.0
    assert event.ledger.balanced
    assert event.launch.verified, event.launch.failures
    lc = event.launch.launch_conditions
    assert 60.0 < lc.velocity < 70.0
    assert 0.10 < lc.launch_angle < 0.20
    assert lc.spin_rate > 100.0
    assert lc.spin_axis[1] < 0.0  # backspin about -Y in the +X forward / +Z up frame
    assert event.launch.spin_radps == pytest.approx(
        event.impact.ball_spin_after_radps, abs=1e-12
    )


def test_launch_refused_when_impulse_balance_fails():
    impact = _head_on_impact()
    tampered = replace(
        impact,
        ball_velocity_after_mps=impact.ball_velocity_after_mps * 1.002,
    )
    launch = verified_ball_launch(tampered)
    assert not launch.verified
    assert launch.launch_conditions is None
    assert any("linear" in f for f in launch.failures)
    with pytest.raises(BallLaunchError):
        launch.require_verified()


def test_launch_refused_when_ball_does_not_separate():
    impact = _head_on_impact()
    stuck = replace(impact, ball_velocity_after_mps=np.zeros(3))
    launch = verified_ball_launch(stuck)
    assert not launch.verified
    assert launch.launch_conditions is None


def test_miss_returns_no_event():
    before, after = _driver_samples()
    away = replace(before, face_centre_m=(before.face_centre_m[0], 0.25, 0.30))
    after2 = replace(after, face_centre_m=(after.face_centre_m[0], 0.25, 0.30))
    assert impact_event_from_samples(away, after2, BALL) is None
