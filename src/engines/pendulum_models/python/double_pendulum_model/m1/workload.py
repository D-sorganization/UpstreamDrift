"""One synthetic prescribed-hub swing and its two torque-amplitude sensitivities."""

from __future__ import annotations

import math
from typing import Protocol

import numpy as np
from scipy.integrate import solve_ivp

from ..physics._rk4 import DerivativesFn, rk4_step
from ..physics.double_pendulum import (
    DoublePendulumDynamics,
    DoublePendulumParameters,
    DoublePendulumState,
    PlanarHub,
)
from .matched import MatchedModel
from .projection import Array

DURATION_S = 0.6
INITIAL = (-1.1, -0.6, 1.0, 0.2)
AMPLITUDES_NM = (8.0, -1.2)
DELTA_NM = 1e-5
Pair = tuple[float, float]


class Engine(Protocol):
    """Two free planar joints under prescribed motion."""

    def acceleration(
        self, state: DoublePendulumState, hub: PlanarHub, torques: Pair
    ) -> Pair: ...


class Differentiable(Engine, Protocol):
    """Supply ∂q″/∂(q,q′) and ∂q″/∂τ at fixed prescribed hub."""

    def linearized(
        self, state: DoublePendulumState, hub: PlanarHub, torques: Pair
    ) -> tuple[Pair, Array, Array]: ...


class M1:
    """Bind scalar input callbacks once per serial benchmark instance."""

    def __init__(self, parameters: DoublePendulumParameters) -> None:
        self._torques = (0.0, 0.0)
        self._engine = DoublePendulumDynamics(
            parameters, (lambda *_: self._torques[0], lambda *_: self._torques[1])
        )

    def acceleration(
        self, state: DoublePendulumState, hub: PlanarHub, torques: Pair
    ) -> Pair:
        """Return relative accelerations in rad/s² for a sampled torque pair."""
        self._torques = torques
        # Time-dependent inputs have already been evaluated by the common driver.
        return self._engine.derivatives(0.0, state, hub=hub)[2:]


def motion(t: float) -> PlanarHub:
    """Return exact SI kinematics of the three prescribed sinusoidal coordinates."""
    x = 0.09 * math.sin(4 * t)
    y = 0.04 * math.sin(5 * t + 0.3)
    beta = 0.3 * math.sin(3 * t - 0.6)
    return PlanarHub(
        position_m=(x, y),
        velocity_m_s=(0.36 * math.cos(4 * t), 0.2 * math.cos(5 * t + 0.3)),
        acceleration_m_s2=(-16 * x, -25 * y),
        angle_rad=beta,
        omega_rad_s=0.9 * math.cos(3 * t - 0.6),
        alpha_rad_s2=-9 * beta,
    )


def _inputs(t: float, amplitudes: Pair) -> tuple[Pair, Pair]:
    factors = (math.cos(4 * t), math.sin(6 * t + 0.5))
    return (amplitudes[0] * factors[0], amplitudes[1] * factors[1]), factors


def _rhs(
    engine: Engine, t: float, y: tuple[float, ...], amplitudes: Pair
) -> tuple[float, ...]:
    state = DoublePendulumState(*y[:4])
    tau, _ = _inputs(t, amplitudes)
    return y[2], y[3], *engine.acceleration(state, motion(t), tau)


def _integrate(steps: int, initial: tuple[float, ...], rhs: DerivativesFn) -> Array:
    if type(steps) is not int or steps < 1:
        raise ValueError("Expected a positive integer step count")
    h = DURATION_S / steps
    history = [initial]
    for i in range(steps):
        history.append(rk4_step(rhs, history[-1], i * h, h))
    path = np.asarray(history, dtype=np.float64)
    if not np.isfinite(path).all():
        raise ValueError("Non-finite benchmark trajectory")
    return path


def rollout(engine: Engine, steps: int, amplitudes: Pair = AMPLITUDES_NM) -> Array:
    """Return every RK4 node in seconds-based (q₁, q₂, ω₁, ω₂) order."""
    if len(amplitudes) != 2 or not all(math.isfinite(u) for u in amplitudes):
        raise ValueError("Expected two finite amplitudes in N m")
    return _integrate(steps, INITIAL, lambda t, y: _rhs(engine, t, y, amplitudes))


def reference(engine: MatchedModel, steps: int) -> Array:
    """Evaluate untimed high-accuracy MuJoCo dynamics on the same time grid."""
    result = solve_ivp(
        lambda t, y: _rhs(engine, t, tuple(y), AMPLITUDES_NM),
        (0, DURATION_S),
        INITIAL,
        t_eval=np.linspace(0, DURATION_S, steps + 1),
        method="DOP853",
        rtol=1e-11,
        atol=1e-13,
    )
    if (
        not result.success
        or result.y.shape != (4, steps + 1)
        or not np.isfinite(result.y).all()
    ):
        raise ValueError("Invalid reference trajectory")
    return np.asarray(result.y.T, dtype=np.float64)


def gradient(engine: Engine, steps: int) -> Array:
    """Central differences of terminal club angle, four full swings per gradient."""

    def terminal(first: float, second: float) -> float:
        end = rollout(engine, steps, (first, second))[-1]
        return float(end[0] + end[1] + motion(DURATION_S).angle_rad)

    a, b = AMPLITUDES_NM
    h = DELTA_NM
    return np.array(
        [
            terminal(a + h, b) - terminal(a - h, b),
            terminal(a, b + h) - terminal(a, b - h),
        ]
    ) / (2 * h)


def analytic_gradient(engine: Differentiable, steps: int) -> Array:
    """Integrate the 4 × 2 tangent equations alongside the same RK4 stages."""

    def augmented(t: float, y: tuple[float, ...]) -> tuple[float, ...]:
        tau, factors = _inputs(t, AMPLITUDES_NM)
        state = DoublePendulumState(*y[:4])
        acc, jac, gain = engine.linearized(state, motion(t), tau)
        sensitivities = np.reshape(y[4:], (4, 2))
        derivative = jac @ sensitivities + gain * factors
        return y[2], y[3], *acc, *y[8:], *derivative.ravel()

    path = _integrate(steps, (*INITIAL, *(0.0,) * 8), augmented)
    return path[-1, 4:6] + path[-1, 6:8]
