"""Launch verification must describe the current, auditable outgoing state."""

from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.impact import (
    BallLaunchError,
    FaceSample,
    SweptImpactEvent,
    audit_impulse_balance,
    impact_event_from_samples,
    verified_ball_launch,
)

pytestmark = pytest.mark.unit


def _event() -> SweptImpactEvent:
    normal = np.array([1.0, 0.0, 0.0])
    event = impact_event_from_samples(
        FaceSample(0.0, np.array([-0.1, 0, 0]), normal, 0.045),
        FaceSample(0.01, np.array([0.1, 0, 0]), normal, 0.045),
        np.zeros(3),
    )
    assert event is not None
    assert event.ledger.balanced
    assert event.launch.verified
    return event


def test_passing_ledger_cannot_verify_a_changed_ball_velocity() -> None:
    event = _event()
    changed = replace(
        event.impact,
        ball_velocity_after_mps=event.impact.ball_velocity_after_mps * 1.002,
    )
    result = verified_ball_launch(changed, event.ledger)
    assert not result.verified
    assert result.ledger == audit_impulse_balance(changed)
    assert any("linear momentum" in reason for reason in result.failures)
    assert result.launch_conditions is None
    with pytest.raises(BallLaunchError):
        result.require_verified()


def test_disagreeing_ledger_is_not_ignored_for_an_otherwise_valid_impact() -> None:
    event = _event()
    stale = replace(event.ledger, balanced=False)
    launch = verified_ball_launch(event.impact, stale)
    assert not launch.verified
    with pytest.raises(BallLaunchError, match="ledger"):
        launch.require_verified()


def test_mutated_spin_cannot_supply_nonfinite_flight_conditions() -> None:
    event = _event()
    event.impact.ball_spin_after_radps[0] = np.nan
    result = verified_ball_launch(event.impact)
    assert not result.ledger.balanced
    assert not result.verified
    assert result.launch_conditions is None


def test_accepted_launch_keeps_its_audited_state_after_buffer_reuse() -> None:
    event = _event()
    launch = verified_ball_launch(event.impact, event.ledger)
    speed = launch.require_verified().velocity
    event.impact.ball_velocity_after_mps[:] = 0
    event.impact.ball_spin_after_radps[:] = 10
    event.contact.ball_centre_m[:] = 1
    assert np.linalg.norm(launch.velocity_mps) == pytest.approx(speed)
    np.testing.assert_array_equal(launch.spin_radps, np.zeros(3))
    np.testing.assert_array_equal(launch.ball_centre_m, np.zeros(3))
