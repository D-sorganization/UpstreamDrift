"""MyoSuite integration adapter for neural control of musculoskeletal systems.

MyoSuite is a physics-based environment for training neural control policies
using reinforcement learning. It provides:
- Muscle-driven biomechanical models
- Neuromuscular control tasks
- Gym-compatible RL interface

This adapter bridges the Golf Modeling Suite muscle models with MyoSuite's
expected interface, enabling:
1. Import of custom golf swing models into MyoSuite
2. RL training of muscle activation policies
3. Transfer learning from biomechanics to robotics

Architecture:
- Golf Suite provides: Hill muscles, equilibrium solver, activation dynamics
- MyoSuite provides: RL environment, training infrastructure, neural policies
- This adapter provides: Bidirectional interface layer

Reference:
- Caggiano et al. (2022), "MyoSuite: A contact-rich simulation suite for musculoskeletal motor control"
- MyoSuite Documentation: https://github.com/facebookresearch/myosuite
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from src.shared.python.biomechanics.multi_muscle import AntagonistPair, MuscleGroup
from src.shared.python.engine_core.engine_availability import MYOSUITE_AVAILABLE
from src.shared.python.logging_pkg.logging_config import get_logger

logger = get_logger(__name__)

# Log warning if MyoSuite not available
if not MYOSUITE_AVAILABLE:
    logger.warning(
        "MyoSuite/gym not available. Neural control disabled. "
        "Install with: pip install myosuite"
    )

# Gymnasium ships with the rl/biomechanics/myosuite extras only, so the
# environment must stay importable without it.  When it is present the class
# inherits gymnasium.Env, which Stable-Baselines3 requires.
if TYPE_CHECKING:
    from gymnasium import Env as _GymnasiumEnv
    from gymnasium import spaces as _spaces
else:
    try:
        from gymnasium import Env as _GymnasiumEnv
        from gymnasium import spaces as _spaces
    except ImportError:  # pragma: no cover - optional extra not installed
        _GymnasiumEnv = object
        _spaces = None

_GYMNASIUM_PRESENT = _spaces is not None


def _box(low: float, high: float, shape: tuple[int, ...]) -> Any:
    """Build a float32 Box space, or None when gymnasium is not installed."""
    if not _GYMNASIUM_PRESENT:
        return None
    return _spaces.Box(low=low, high=high, shape=shape, dtype=np.float32)


class MuscleDrivenEnv(_GymnasiumEnv):
    """Gymnasium environment for muscle-driven control.

    Implements the Gymnasium API that Stable-Baselines3 and RLlib consume:
    ``reset`` returns ``(obs, info)`` and ``step`` returns
    ``(obs, reward, terminated, truncated, info)``.  Without the optional
    gymnasium extra the class still runs standalone, but is not a
    ``gymnasium.Env`` and cannot be handed to an RL framework.

    Observation space: Joint angle, velocity + one activation per muscle
    Action space: Neural excitations [0,1] for each muscle

    Example:
        >>> env = MuscleDrivenEnv(muscle_system, task="reach")
        >>> obs, info = env.reset(seed=0)
        >>> for _ in range(1000):
        ...     action = policy.predict(obs)[0]  # RL policy
        ...     obs, reward, terminated, truncated, info = env.step(action)
        ...     if terminated or truncated:
        ...         obs, info = env.reset()
    """

    def __init__(
        self,
        muscle_system: AntagonistPair | MuscleGroup,
        task: str = "tracking",
        dt: float = 0.001,
    ) -> None:
        """Initialize muscle-driven environment.

        Args:
            muscle_system: Muscle system to control
            task: Task type ("tracking", "reach", "swing")
            dt: Simulation timestep [s]
        """
        if muscle_system is None:
            raise ValueError("muscle_system must be provided")
        super().__init__()
        self.muscle_system = muscle_system
        self.task = task
        self.dt = dt

        # State
        self.q = 0.0  # Joint angle [rad]
        self.v = 0.0  # Joint velocity [rad/s]
        self.muscle_activations: dict[str, float] = {}
        self.muscle_states: dict[str, tuple[float, float]] = {}

        # Task-specific
        self.target_q = 0.0  # Target joint angle
        self.step_count = 0
        self.max_steps = 1000

        # Gymnasium requires both spaces before the first reset.  The joint
        # velocity is unbounded, so the observation box stays open.
        n_muscles = len(self._get_muscle_names())
        self.observation_space = _box(-np.inf, np.inf, (2 + n_muscles,))
        self.action_space = _box(0.0, 1.0, (n_muscles,))

        logger.info(f"Created muscle-driven environment: task='{task}', dt={dt:.3f}s")

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the environment to a fresh episode start.

        Args:
            seed: Seeds this episode's random generator so the start pose is
                reproducible.  ``None`` continues the existing stream.
            options: Accepted for Gymnasium compatibility; no task
                randomisation is implemented yet, so it is unused.

        Returns:
            ``(observation, info)`` with the initial observation and an
            empty-per-episode info dict.
        """
        rng = self._seed_episode(seed)
        self.q = rng.uniform(-np.pi / 4, np.pi / 4)  # Random init
        self.v = 0.0
        self.muscle_activations = dict.fromkeys(
            self._get_muscle_names(), 0.01
        )  # Min activation
        self.muscle_states = dict.fromkeys(
            self._get_muscle_names(), (0.12, 0.0)
        )  # Default fiber state

        if self.task == "tracking":
            # Time-varying target
            self.target_q = np.sin(2 * np.pi * 0.5 * self.step_count * self.dt)

        self.step_count = 0

        return self._get_observation(), {}

    def _seed_episode(self, seed: int | None) -> np.random.Generator:
        """Return this episode's generator, seeding the Gymnasium one if present.

        Delegating to ``super().reset`` is what makes ``env.np_random`` (and the
        checker's determinism probe) work; without gymnasium installed a local
        generator keeps the standalone path reproducible.
        """
        if _GYMNASIUM_PRESENT:
            super().reset(seed=seed)
            return self.np_random
        return np.random.default_rng(seed)

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Execute one timestep.

        Args:
            action: Neural excitations [0,1] for each muscle (n_muscles,)

        Returns:
            ``(observation, reward, terminated, truncated, info)`` where
            *terminated* reports the joint leaving its reachable range and
            *truncated* reports the episode horizon being reached.
        """
        # Convert action to muscle excitations
        if action is None:
            raise ValueError("action must be provided")
        excitations = self._action_to_excitations(action)

        # Update activations (with dynamics delay)
        from src.shared.python.biomechanics.activation_dynamics import (
            ActivationDynamics,
        )

        dynamics = ActivationDynamics()
        for muscle_name, u in excitations.items():
            a_current = self.muscle_activations.get(muscle_name, 0.01)
            a_new = dynamics.update(u, a_current, self.dt)
            self.muscle_activations[muscle_name] = a_new

        # Compute muscle torques
        if isinstance(self.muscle_system, AntagonistPair):
            # Split activations into agonist/antagonist
            agonist_act, antagonist_act = self._split_activations()
            tau_muscle = self.muscle_system.compute_net_torque(
                agonist_act, antagonist_act, self.muscle_states
            )
        else:
            tau_muscle = self.muscle_system.compute_net_torque(
                self.muscle_activations, self.muscle_states
            )

        # Simple joint dynamics (pendulum-like)
        from src.shared.python.core.constants import GRAVITY_M_S2

        joint_inertia = 0.05  # Joint inertia [kg·m²]
        b = 0.5  # Damping [N·m·s/rad]
        g_eff = GRAVITY_M_S2  # Effective gravity [m/s²]
        l_eff = 0.3  # Effective length [m]

        tau_gravity = -g_eff * l_eff * np.sin(self.q)
        tau_total = tau_muscle + tau_gravity - b * self.v

        # Integrate
        a = tau_total / joint_inertia
        self.v += a * self.dt
        self.q += self.v * self.dt

        # Compute reward
        reward = self._compute_reward()

        # Check termination
        terminated = abs(self.q) > np.pi
        truncated = self.step_count >= self.max_steps

        self.step_count += 1

        info = {
            "tau_muscle": tau_muscle,
            "q_error": abs(self.q - self.target_q),
            "activations": self.muscle_activations.copy(),
        }

        return self._get_observation(), reward, bool(terminated), bool(truncated), info

    def _get_observation(self) -> np.ndarray:
        """Construct observation vector.

        Returns:
            Observation: [q, v, a_1, ..., a_n]
        """
        obs = [self.q, self.v]
        obs.extend(
            [
                self.muscle_activations.get(muscle_name, 0.0)
                for muscle_name in sorted(self._get_muscle_names())
            ]
        )

        return np.array(obs, dtype=np.float32)

    def _compute_reward(self) -> float:
        """Compute task reward.

        Returns:
            Reward scalar
        """
        if self.task == "tracking":
            # Minimize tracking error
            error = abs(self.q - self.target_q)
            reward = -error  # Negative error (higher is better)
        elif self.task == "reach":
            # Reach target in minimum time
            dist = abs(self.q - self.target_q)
            reward = -dist - 0.01 * self.step_count  # Penalize time
        else:
            reward = 0.0

        return float(reward)

    def _get_muscle_names(self) -> list[str]:
        """Get list of muscle names in system."""
        if isinstance(self.muscle_system, AntagonistPair):
            names = self.muscle_system.muscle_names
        else:
            names = list(self.muscle_system.muscles.keys())
        return names

    def _action_to_excitations(self, action: np.ndarray) -> dict[str, float]:
        """Convert RL action to muscle excitations.

        Args:
            action: Action vector (n_muscles,)

        Returns:
            Excitation dict {muscle_name: excitation}
        """
        if action is None:
            raise ValueError("action must be provided")
        muscle_names = sorted(self._get_muscle_names())
        excitations = {}
        for i, name in enumerate(muscle_names):
            excitations[name] = float(np.clip(action[i], 0.0, 1.0))
        return excitations

    def _split_activations(self) -> tuple[dict[str, float], dict[str, float]]:
        """Split activations into agonist/antagonist groups."""
        if not isinstance(self.muscle_system, AntagonistPair):
            return {}, {}

        agonist_act = {
            name: self.muscle_activations[name]
            for name in self.muscle_system.agonist.muscles
            if name in self.muscle_activations
        }

        antagonist_act = {
            name: self.muscle_activations[name]
            for name in self.muscle_system.antagonist.muscles
            if name in self.muscle_activations
        }

        return agonist_act, antagonist_act


def train_muscle_policy(env: MuscleDrivenEnv, total_timesteps: int = 100000) -> Any:
    """Train RL policy for muscle control.

    Uses Stable-Baselines3 SAC (Soft Actor-Critic) algorithm.

    Args:
        env: Muscle-driven environment
        total_timesteps: Number of training steps

    Returns:
        Trained policy model

    Example:
        >>> env = MuscleDrivenEnv(muscle_system)
        >>> policy = train_muscle_policy(env, total_timesteps=50000)
        >>> # Policy can now control muscles via neural network
    """
    if env is None:
        raise ValueError("env must be provided")
    if not MYOSUITE_AVAILABLE:
        logger.error("Cannot train policy: MyoSuite/gym not installed")
        return None

    try:
        from stable_baselines3 import SAC

        logger.info(f"Training muscle policy: {total_timesteps} steps")

        # SAC is good for continuous control
        model = SAC(
            "MlpPolicy",
            env,  # type: ignore[arg-type]
            verbose=1,
            learning_rate=3e-4,
            buffer_size=100000,
            batch_size=256,
        )

        model.learn(total_timesteps=total_timesteps)

        logger.info("✓ Policy training complete")
        return model

    except ImportError:
        logger.error(
            "stable-baselines3 not installed. "
            "Install with: pip install stable-baselines3"
        )
        return None


# Example integration workflow
if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("MyoSuite Integration Example")
    logger.info("=" * 60)

    # Create muscle system
    from src.shared.python.biomechanics.multi_muscle import create_elbow_muscle_system

    elbow = create_elbow_muscle_system()

    # Create RL environment
    env = MuscleDrivenEnv(elbow, task="tracking", dt=0.001)

    logger.info("\\nEnvironment created:")
    logger.info(f"  Task: {env.task}")
    logger.info(f"  Timestep: {env.dt * 1000:.1f} ms")
    logger.info(f"  Muscles: {len(env._get_muscle_names())}")

    # Test manual control (no training)
    logger.info("\\nTesting manual control (no RL):")
    obs, _info = env.reset(seed=0)
    logger.info(f"  Initial obs: {obs}")

    # Apply constant excitation
    action = np.array([0.5, 0.3, 0.1])  # Biceps, brachialis, triceps
    obs, reward, terminated, truncated, info = env.step(action)

    logger.info("  After step:")
    logger.info(f"    Observation: {obs}")
    logger.info(f"    Reward: {reward:.4f}")
    logger.info(f"    Torque: {info['tau_muscle']:.2f} N·m")
    logger.info(f"    Episode over: {terminated or truncated}")

    logger.info("\\n" + "=" * 60)
    logger.info("✓ MyoSuite integration test complete")
    logger.info("=" * 60)
    logger.info("\\nTo train a policy:")
    logger.info("  policy = train_muscle_policy(env, total_timesteps=50000)")
    logger.info("  # Then use: action, _states = policy.predict(observation)")
