"""ADR-0062 D4 proximal/distal control partition for the pendulum adapter (#16152).

The pendulum is ``direct_operator`` (D5), so it may publish the D4 control
sub-components. Its shoulder actuator is the proximal set and its wrist actuator
the distal set; the parts must sum to ``zvcf/2`` with nothing double-counted.
The per-actuator columns are checked against the independently verified
``compute_control_acceleration_at_state`` of the parity oracle.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.engines.physics_engines.pendulum.python.pendulum_physics_engine import (
    PROXIMAL_DISTAL_GROUPS,
    PendulumPhysicsEngine,
)
from src.shared.python.simulation_backends.zvcf_v2 import (
    ZVCF_V2_ID,
    ZvcfControlPartition,
)

pytestmark = [pytest.mark.unit, pytest.mark.scientific]

# Machine precision. Never widened to pass (ADR-0062, Validation).
RTOL = 1e-12
ATOL = 1e-12

STATES = [
    (np.array([0.35, -0.2]), np.array([0.5, -0.3]), np.array([1.2, -0.4])),
    (np.array([-1.1, 2.4]), np.array([-3.0, 7.5]), np.array([-25.0, 3.5])),
    (np.array([2.9, -0.05]), np.array([0.0, 0.0]), np.array([0.0, 0.8])),
]


@pytest.fixture
def engine() -> PendulumPhysicsEngine:
    return PendulumPhysicsEngine()


def test_declared_groups_are_the_shoulder_and_wrist() -> None:
    assert dict(PROXIMAL_DISTAL_GROUPS) == {"proximal": (0,), "distal": (1,)}


@pytest.mark.parametrize(("q", "v", "tau"), STATES)
def test_parts_are_each_actuators_own_column(
    engine: PendulumPhysicsEngine, q: np.ndarray, v: np.ndarray, tau: np.ndarray
) -> None:
    split = engine.compute_zvcf_proximal_distal(q, v, tau)
    assert isinstance(split, ZvcfControlPartition)
    assert split.zvcf_id == ZVCF_V2_ID
    for name, basis in (("proximal", np.eye(2)[0]), ("distal", np.eye(2)[1])):
        expected = engine.compute_control_acceleration_at_state(q, basis * tau)
        np.testing.assert_allclose(split.parts[name], expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize(("q", "v", "tau"), STATES)
def test_parts_sum_to_zvcf_v2(
    engine: PendulumPhysicsEngine, q: np.ndarray, v: np.ndarray, tau: np.ndarray
) -> None:
    split = engine.compute_zvcf_proximal_distal(q, v, tau)
    np.testing.assert_allclose(
        split.total, engine.compute_zvcf_v2(q, v, tau), rtol=RTOL, atol=ATOL
    )


def test_engine_state_is_restored(engine: PendulumPhysicsEngine) -> None:
    q, v, tau = STATES[1]
    before = (
        engine._pendulum_state.theta1,
        engine._pendulum_state.theta2,
        engine._pendulum_state.omega1,
        engine._pendulum_state.omega2,
    )
    engine.compute_zvcf_proximal_distal(q, v, tau)
    after = (
        engine._pendulum_state.theta1,
        engine._pendulum_state.theta2,
        engine._pendulum_state.omega1,
        engine._pendulum_state.omega2,
    )
    assert after == before


def test_parts_are_read_only(engine: PendulumPhysicsEngine) -> None:
    q, v, tau = STATES[0]
    split = engine.compute_zvcf_proximal_distal(q, v, tau)
    with pytest.raises(ValueError):
        split.parts["proximal"][0] = 0.0


@pytest.mark.parametrize(
    ("q", "v", "tau", "error"),
    [
        (np.array([np.nan, 0.0]), np.zeros(2), np.zeros(2), ValueError),
        (np.zeros(2), np.array([np.inf, 0.0]), np.zeros(2), ValueError),
        (np.zeros(2), np.zeros(2), np.array([np.nan, 0.0]), ValueError),
        (np.zeros(3), np.zeros(2), np.zeros(2), ValueError),
        (np.zeros(2), np.zeros(2), np.zeros(3), ValueError),
        (np.zeros(2), np.zeros(2), None, ValueError),
    ],
)
def test_invalid_state_is_rejected(
    engine: PendulumPhysicsEngine, q, v, tau, error: type[Exception]
) -> None:
    with pytest.raises(error):
        engine.compute_zvcf_proximal_distal(q, v, tau)
