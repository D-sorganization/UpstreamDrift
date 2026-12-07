"""Tests for MyoSuite adapter module.

Tests the MyoSuite muscle-driven environment adapter for integration
with the Golf Modeling Suite.
"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from src.shared.python.biomechanics.multi_muscle import MuscleGroup
from src.shared.python.biomechanics.myosuite_adapter import (
    MuscleDrivenEnv,
    train_muscle_policy,
)


@pytest.fixture
def mock_muscle_system() -> MagicMock:
    """Create a mock muscle system."""
    system = MagicMock(spec=MuscleGroup)
    system.muscles = {"muscle1": MagicMock(), "muscle2": MagicMock()}
    system.compute_net_torque.return_value = 10.0
    return system


class TestMuscleDrivenEnv:
    """Tests for MuscleDrivenEnv class."""

    def test_myosuite_adapter_initialization(self, mock_muscle_system) -> None:
        """Test environment initialization."""
        env = MuscleDrivenEnv(mock_muscle_system, task="tracking", dt=0.01)
        assert env.task == "tracking"
        assert env.dt == 0.01
        assert env.muscle_system == mock_muscle_system

    def test_myosuite_adapter_reset(self, mock_muscle_system) -> None:
        """Test environment reset."""
        env = MuscleDrivenEnv(mock_muscle_system)
        obs, _info = env.reset()

        assert isinstance(obs, np.ndarray)
        assert len(obs) == 2 + 2  # q, v, + 2 muscles
        assert env.step_count == 0

    @patch("src.shared.python.biomechanics.activation_dynamics.ActivationDynamics")
    def test_myosuite_adapter_step(self, mock_dynamics_cls, mock_muscle_system) -> None:
        """Test environment step."""
        # Mock ActivationDynamics
        mock_dynamics = mock_dynamics_cls.return_value
        mock_dynamics.update.return_value = 0.5

        env = MuscleDrivenEnv(mock_muscle_system)
        env.reset()

        action = np.array([0.5, 0.5])
        obs, reward, terminated, truncated, info = env.step(action)

        assert isinstance(obs, np.ndarray)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

        assert "tau_muscle" in info
        assert "q_error" in info

        # Check if compute_net_torque was called
        mock_muscle_system.compute_net_torque.assert_called()

    def test_action_to_excitations(self, mock_muscle_system) -> None:
        """Test action conversion."""
        env = MuscleDrivenEnv(mock_muscle_system)
        action = np.array([0.8, 0.2])
        excitations = env._action_to_excitations(action)

        assert excitations["muscle1"] == 0.8
        assert excitations["muscle2"] == 0.2

    def test_compute_reward_tracking(self, mock_muscle_system) -> None:
        """Test reward computation for tracking task."""
        env = MuscleDrivenEnv(mock_muscle_system, task="tracking")
        env.reset()
        env.q = 1.0
        env.target_q = 1.0

        reward = env._compute_reward()
        assert reward == 0.0  # Perfect match

        env.q = 2.0
        reward = env._compute_reward()
        assert reward == -1.0  # Error of 1.0

    def test_compute_reward_reach(self, mock_muscle_system) -> None:
        """Test reward computation for reach task."""
        env = MuscleDrivenEnv(mock_muscle_system, task="reach")
        env.reset()
        env.q = 1.0
        env.target_q = 2.0
        env.step_count = 10

        reward = env._compute_reward()
        # -dist - 0.01 * step_count
        expected = -1.0 - 0.01 * 10
        assert reward == pytest.approx(expected)


class TestTrainMusclePolicy:
    """Tests for train_muscle_policy function."""

    @patch("src.shared.python.biomechanics.myosuite_adapter.MYOSUITE_AVAILABLE", False)
    def test_train_policy_unavailable(self, mock_muscle_system) -> None:
        """Test training when MyoSuite is not available."""
        env = MuscleDrivenEnv(mock_muscle_system)
        model = train_muscle_policy(env)
        assert model is None

    @patch("src.shared.python.biomechanics.myosuite_adapter.MYOSUITE_AVAILABLE", True)
    def test_train_policy_available(self, mock_muscle_system) -> None:
        """Test training when MyoSuite is available."""
        # We need to mock stable_baselines3 import
        mock_sb3 = MagicMock()
        mock_sac = MagicMock()
        mock_sb3.SAC = mock_sac
        mock_model = mock_sac.return_value

        with patch.dict(sys.modules, {"stable_baselines3": mock_sb3}):
            env = MuscleDrivenEnv(mock_muscle_system)
            model = train_muscle_policy(env, total_timesteps=100)

            assert model == mock_model
            mock_sac.assert_called_once()
            mock_model.learn.assert_called_with(total_timesteps=100)


def _require_gymnasium():
    """Import gymnasium, skipping the caller when the optional extra is absent."""
    try:
        import gymnasium
    except (ImportError, OSError) as exc:  # pragma: no cover - env dependent
        pytest.skip(f"gymnasium not usable in this environment: {exc}")
    return gymnasium


@pytest.mark.unit
class TestGymnasiumApi:
    """MuscleDrivenEnv must follow the Gymnasium five-value API, not old Gym.

    Stable-Baselines3 consumes ``reset() -> (obs, info)`` and
    ``step() -> (obs, reward, terminated, truncated, info)``; the four-value
    form silently breaks rollout collection.
    """

    def test_step_returns_five_values(self, mock_muscle_system) -> None:
        """step must yield obs, reward, terminated, truncated and info."""
        env = MuscleDrivenEnv(mock_muscle_system)
        env.reset()

        result = env.step(np.array([0.5, 0.5], dtype=np.float32))

        assert isinstance(result, tuple)
        assert len(result) == 5
        obs, reward, terminated, truncated, info = result
        assert isinstance(obs, np.ndarray)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_reset_returns_observation_and_info(self, mock_muscle_system) -> None:
        """reset must yield a two-tuple of observation and info dict."""
        env = MuscleDrivenEnv(mock_muscle_system)

        result = env.reset()

        assert isinstance(result, tuple)
        assert len(result) == 2
        obs, info = result
        assert isinstance(obs, np.ndarray)
        assert obs.dtype == np.float32
        assert isinstance(info, dict)

    def test_horizon_truncates_without_terminating(self, mock_muscle_system) -> None:
        """Reaching max_steps is truncation, not a terminal state."""
        env = MuscleDrivenEnv(mock_muscle_system)
        env.reset(seed=3)
        env.max_steps = 0

        _, _, terminated, truncated, _ = env.step(
            np.array([0.5, 0.5], dtype=np.float32)
        )

        assert terminated is False
        assert truncated is True

    def test_reset_seed_makes_the_episode_reproducible(
        self, mock_muscle_system
    ) -> None:
        """A seeded reset must drive q from the env's own generator."""
        env = MuscleDrivenEnv(mock_muscle_system)

        first, _ = env.reset(seed=11)
        second, _ = env.reset(seed=11)

        np.testing.assert_array_equal(first, second)

    def test_declared_spaces_match_the_observation(self, mock_muscle_system) -> None:
        """Spaces are required for SB3 and must bound the real vectors."""
        _require_gymnasium()
        env = MuscleDrivenEnv(mock_muscle_system)

        obs, _ = env.reset(seed=1)

        assert env.observation_space.shape == (4,)
        assert env.action_space.shape == (2,)
        assert env.observation_space.contains(obs)
        assert env.action_space.contains(env.action_space.sample())

    def test_is_a_gymnasium_env(self, mock_muscle_system) -> None:
        """SB3 only accepts a gymnasium.Env (or VecEnv) instance."""
        gymnasium = _require_gymnasium()
        env = MuscleDrivenEnv(mock_muscle_system)

        assert isinstance(env, gymnasium.Env)

    def test_gymnasium_env_checker_accepts_the_environment(
        self, mock_muscle_system
    ) -> None:
        """The acceptance check named in issue #16310."""
        _require_gymnasium()
        from gymnasium.utils.env_checker import check_env

        env = MuscleDrivenEnv(mock_muscle_system)

        check_env(env, skip_render_check=True)
