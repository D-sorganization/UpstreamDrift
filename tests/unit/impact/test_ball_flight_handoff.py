"""Verified launch state must initialize the real 3D ball-flight simulator (#16082 PR-C1).

Epic #16082 asks PR-C1 for outgoing velocity and spin that *initialize real
3D ball flight*. The package delivers that by emitting the simulator's own
:class:`LaunchConditions`, whose public units are metres/second, radians and
RPM about a unit-norm spin axis. Nothing crossed that boundary before this
file, so a units or handedness slip inside :func:`verified_ball_launch` --
degrees where radians are required, RPM left at rad/s, the spin axis flipped
to +Y -- stayed invisible while every shot built from it flew some other
shot.

The boundary is pinned three ways: against the simulator's own
pre-integration validator (the check ``simulate_trajectory`` runs before it
touches the kernel, so it needs no wheel), against an independent
re-derivation of the documented launch vector, and -- where the
strict-parity ``upstream_physics`` wheel is installed, which CI's
``unit-test-gate`` job builds and fails closed on -- against a real
integrated flight.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.shared.python.impact import (
    FaceSample,
    ImpactModelParams,
    SweptImpactEvent,
    impact_event_from_samples,
)
from src.shared.python.model_appearance.ball import BALL_RADIUS_M
from src.shared.python.physics.ball_launch_conditions import LaunchConditions
from src.shared.python.physics.ball_simulator import BallFlightSimulator
from src.shared.python.physics.rust_kernel import is_rust_available

pytestmark = pytest.mark.unit

BALL_CENTRE_M = np.array([0.05, 0.0, 0.30])
FACE_RADIUS_M = 0.045
FACE_SPEED_MPS = 45.0
LOFT_DEG = 11.0
SAMPLE_INTERVAL_S = 1.0 / 120.0
#: The face starts this far behind the ball, so the strike lands inside the
#: interval instead of already being in contact at the first sample.
TRAIL_M = 0.20


def _driver_event(
    *, loft_deg: float = LOFT_DEG, friction: float = 0.4
) -> SweptImpactEvent:
    """Resolve one 120 Hz-sampled driver strike through the whole PR-C1 chain."""
    normal = np.array(
        [math.cos(math.radians(loft_deg)), 0.0, math.sin(math.radians(loft_deg))]
    )
    trail = float(BALL_CENTRE_M[0]) - BALL_RADIUS_M - TRAIL_M
    before = FaceSample(1.0, (trail, 0.0, 0.30), normal, FACE_RADIUS_M)
    after = FaceSample(
        1.0 + SAMPLE_INTERVAL_S,
        (trail + FACE_SPEED_MPS * SAMPLE_INTERVAL_S, 0.0, 0.30),
        normal,
        FACE_RADIUS_M,
    )
    event = impact_event_from_samples(
        before,
        after,
        BALL_CENTRE_M,
        ImpactModelParams(friction_coefficient=friction),
    )
    assert event is not None, "the swept detector lost a face crossing the ball"
    return event


def test_verified_launch_is_accepted_by_the_simulator_contract() -> None:
    """The DTO must survive the check the simulator makes before integrating."""
    launch = _driver_event().launch.require_verified()
    assert isinstance(launch, LaunchConditions)
    BallFlightSimulator._validate_launch_contract(launch)


def test_launch_dto_reproduces_the_impact_velocity() -> None:
    """Speed, elevation and azimuth are the impact vector in documented units."""
    event = _driver_event()
    velocity = event.impact.ball_velocity_after_mps
    launch = event.launch.require_verified()
    horizontal = math.hypot(float(velocity[0]), float(velocity[1]))

    assert launch.velocity == pytest.approx(float(np.linalg.norm(velocity)), abs=1e-12)
    assert launch.launch_angle == pytest.approx(
        math.atan2(float(velocity[2]), horizontal), abs=1e-12
    )
    assert launch.azimuth_angle == pytest.approx(
        math.atan2(float(velocity[1]), float(velocity[0])), abs=1e-12
    )

    ca, sa = math.cos(launch.azimuth_angle), math.sin(launch.azimuth_angle)
    cv, sv = math.cos(launch.launch_angle), math.sin(launch.launch_angle)
    rebuilt = np.array(
        [launch.velocity * cv * ca, launch.velocity * cv * sa, launch.velocity * sv]
    )
    np.testing.assert_allclose(rebuilt, velocity, rtol=0.0, atol=1e-9)


def test_launch_dto_reproduces_the_impact_spin() -> None:
    """Spin rate is RPM and the axis keeps both the magnitude and the handedness."""
    event = _driver_event()
    spin = event.impact.ball_spin_after_radps
    launch = event.launch.require_verified()
    axis = np.asarray(launch.spin_axis, dtype=float)

    assert launch.spin_rate == pytest.approx(
        float(np.linalg.norm(spin)) * 60.0 / (2.0 * math.pi), abs=1e-9
    )
    np.testing.assert_allclose(
        axis * (launch.spin_rate * 2.0 * math.pi / 60.0), spin, rtol=0.0, atol=1e-9
    )
    assert float(np.linalg.norm(axis)) == pytest.approx(1.0, abs=1e-12)
    assert float(axis[1]) < 0.0  # -Y is backspin in the +X forward / +Z up frame


def test_frictionless_strike_keeps_a_unit_norm_spin_axis() -> None:
    """No friction means no spin, and the zero-spin axis still gates acceptance.

    The simulator rejects any spin axis that is not unit-norm, so the
    degenerate branch has to fall back to a valid axis rather than the zero
    vector it is normalising. The residual here is bisection dust: the sweep
    stops at 1e-9 of the interval, leaving the contact lever parallel to the
    contact normal only to floating point, so it scales with that tolerance
    and not with any physical torque.
    """
    event = _driver_event(friction=0.0)
    assert float(np.max(np.abs(event.impact.ball_spin_after_radps))) < 1e-9
    launch = event.launch.require_verified()
    assert launch.spin_rate < 1e-6
    BallFlightSimulator._validate_launch_contract(launch)


@pytest.mark.skipif(
    not is_rust_available(),
    reason="strict-parity upstream_physics kernel required; CI builds it in unit-test-gate",
)
def test_verified_launch_flies_a_real_three_dimensional_shot() -> None:
    """The simulator starts the flight with exactly the impulse's ball state."""
    event = _driver_event()
    launch = event.launch.require_verified()
    simulator = BallFlightSimulator()

    trajectory = simulator.simulate_trajectory(launch, max_time=20.0, dt=0.02)
    np.testing.assert_allclose(
        np.asarray(trajectory[0].velocity, dtype=float),
        event.impact.ball_velocity_after_mps,
        rtol=0.0,
        atol=1e-6,
    )
    assert max(float(point.position[2]) for point in trajectory) > 1.0, (
        "the verified launch never left the ground"
    )
    landing = simulator.simulate_landing(launch, max_time=20.0, dt=0.02)
    assert float(landing[0]) > 50.0, "a 65 m/s drive must carry far downrange (+x)"
    assert abs(float(landing[1])) < 25.0, "the impulse carried no lateral component"
