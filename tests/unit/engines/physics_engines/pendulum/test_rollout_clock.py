"""Check elapsed-time torque profiles on nonuniform pendulum clocks."""

import numpy as np
import pytest

from src.engines.pendulum_models.python.double_pendulum_model.physics.double_pendulum import (
    DoublePendulumDynamics,
)
from src.engines.pendulum_models.python.double_pendulum_model.physics.triple_pendulum import (
    TriplePendulumDynamics,
)
from src.engines.physics_engines.pendulum.python.motion_matching import (
    BernsteinTorqueProfile,
    integrate_double_pendulum_rollout,
)
from src.engines.physics_engines.pendulum.python.motion_matching.torque_optimization_triple import (
    BernsteinTripleTorqueProfile,
    integrate_triple_pendulum_rollout,
)

pytestmark = pytest.mark.unit

_CLOCK = np.array([0.0, 1 / 128, 3 / 128])


@pytest.fixture(params=[2, 3])
def joints(request: pytest.FixtureRequest) -> int:
    return request.param


def _rollout(
    joints: int, times: np.ndarray, substeps: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    q0 = np.arange(joints, dtype=float) * 0.1
    v0 = np.zeros(joints)
    ramp = np.linspace(0.0, 1.0, 7)
    duration = float(_CLOCK[-1])
    if joints == 2:
        return integrate_double_pendulum_rollout(
            DoublePendulumDynamics(),
            q0,
            v0,
            times,
            BernsteinTorqueProfile(ramp, -ramp, duration),
            substeps=substeps,
        )
    return integrate_triple_pendulum_rollout(
        TriplePendulumDynamics(),
        q0,
        v0,
        times,
        BernsteinTripleTorqueProfile(ramp, ramp, -ramp, duration),
        substeps=substeps,
    )


@pytest.mark.parametrize("offset", [-1.0, 1.0])
def test_torque_profile_starts_at_the_first_observation(
    joints: int, offset: float
) -> None:
    q, v = _rollout(joints, _CLOCK)
    np.testing.assert_array_equal(q[0], np.arange(joints) * 0.1)
    np.testing.assert_array_equal(v[0], np.zeros(joints))
    assert np.any(v[-1] != 0.0)
    shifted_q, shifted_v = _rollout(joints, _CLOCK + offset)
    np.testing.assert_array_equal(shifted_q, q)
    np.testing.assert_array_equal(shifted_v, v)


def test_one_observation_preserves_initial_state(joints: int) -> None:
    q, v = _rollout(joints, np.array([-0.25]))
    np.testing.assert_array_equal(q, [np.arange(joints) * 0.1])
    np.testing.assert_array_equal(v, np.zeros((1, joints)))


@pytest.mark.parametrize(
    "times",
    [[], [0, 0], [0.1, 0.0], [np.nan], [0, np.inf], [-1e308, 1e308], [[0, 1]]],
)
def test_invalid_clocks_never_create_fictitious_steps(joints: int, times: list) -> None:
    with pytest.raises(ValueError, match="time"):
        _rollout(joints, np.asarray(times))


@pytest.mark.parametrize("substeps", [0, -1, 1.5, True, 10**400])
def test_substeps_must_be_a_positive_integer(joints: int, substeps: int) -> None:
    with pytest.raises(ValueError, match="substeps"):
        _rollout(joints, _CLOCK, substeps)
