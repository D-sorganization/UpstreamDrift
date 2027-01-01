"""Implicit generalized-alpha time integration (Chung and Hulbert, 1993; #17890).

Solves ``M(q) a = f(t, q, v)`` in the coordinates and units of the caller. The
high-frequency spectral radius ``rho`` sets the numerical damping: 1 keeps every
mode, 0 removes unresolved modes in one step. All choices are second order.
"""

from __future__ import annotations

import math
from abc import abstractmethod
from typing import NamedTuple, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.shared.python.core.error_utils import SimulationStepError

Array = NDArray[np.float64]

DEFAULT_SPECTRAL_RADIUS = 0.8
MAX_STEPS = 2_000_000
MAX_ITERATIONS = 25
ACCELERATION_TOLERANCE = 1e-10


class SecondOrderSystem(Protocol):
    """Equations of motion with every noninertial term collected in ``force``."""

    @abstractmethod
    def mass(self, q: Array) -> Array:
        """Symmetric positive-definite mass matrix."""

    @abstractmethod
    def force(self, t: float, q: Array, v: Array) -> Array:
        """Generalized force, including velocity-dependent inertial terms."""

    @abstractmethod
    def tangents(self, q: Array, v: Array) -> tuple[Array, Array]:
        """Damping ``-df/dv`` and stiffness ``-df/dq`` that steer the iteration."""


class Trajectory(NamedTuple):
    """States at every step boundary, with one row per time."""

    time_s: Array
    q: Array
    v: Array
    a: Array


def positive_real(value: object, name: str) -> float:
    """Return a positive finite float. Raises TypeError for bools and nonnumbers."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number")
    result = float(value)  # a long double can be finite yet overflow a float
    if not 0 < result < math.inf:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return result


def _step_count(end_time_s: float, step_s: float) -> int:
    ratio = positive_real(end_time_s, "end_time_s") / positive_real(step_s, "step_s")
    if ratio > MAX_STEPS:
        raise ValueError(f"The run needs more than {MAX_STEPS} steps")
    count = round(ratio)
    if count < 1 or not math.isclose(ratio, count, rel_tol=1e-9):
        raise ValueError("step_s must divide end_time_s")
    return count


def _initial(q0: ArrayLike, v0: ArrayLike) -> tuple[Array, Array]:
    q, v = np.array(q0, dtype=float), np.array(v0, dtype=float)
    if q.ndim != 1 or not q.size or q.shape != v.shape:
        raise ValueError("Initial states must be equal nonempty vectors")
    if not (np.isfinite(q).all() and np.isfinite(v).all()):
        raise ValueError("Initial states must be finite")
    return q, v


def integrate(
    system: SecondOrderSystem,
    q0: ArrayLike,
    v0: ArrayLike,
    end_time_s: float,
    step_s: float,
    spectral_radius: float = DEFAULT_SPECTRAL_RADIUS,
) -> Trajectory:
    """Integrate from time zero to ``end_time_s`` with a fixed step.

    Raises:
        TypeError: If a scalar input is not a real number.
        ValueError: If an input is out of range or the step does not divide the run.
        SimulationStepError: If an iteration diverges. No partial data is returned.
    """
    rho = spectral_radius
    if rho != 0 or isinstance(rho, bool):
        rho = positive_real(rho, "spectral_radius")
    if rho > 1:
        raise ValueError("spectral_radius must be in [0, 1]")
    count, h = _step_count(end_time_s, step_s), float(step_s)
    q, v = _initial(q0, v0)

    alpha_m, alpha_f = (2 * rho - 1) / (rho + 1), rho / (rho + 1)
    gamma = 0.5 - alpha_m + alpha_f
    beta = 0.25 * (1 - alpha_m + alpha_f) ** 2

    history = np.empty((3, count + 1, q.size))
    with np.errstate(over="ignore", invalid="ignore"):
        a = _solve(system.mass(q), system.force(0.0, q, v), 0)
        history[:, 0] = q, v, a
        for n in range(1, count + 1):
            t = (n - alpha_f) * h
            damping, stiffness = system.tangents(q, v)
            iteration = (1 - alpha_m) * system.mass(q) + (1 - alpha_f) * h * (
                gamma * damping + beta * h * stiffness
            )
            new = a
            for _ in range(MAX_ITERATIONS):
                q_new = q + h * v + h * h * ((0.5 - beta) * a + beta * new)
                v_new = v + h * ((1 - gamma) * a + gamma * new)
                q_mid = (1 - alpha_f) * q_new + alpha_f * q
                v_mid = (1 - alpha_f) * v_new + alpha_f * v
                a_mid = (1 - alpha_m) * new + alpha_m * a
                residual = system.force(t, q_mid, v_mid) - system.mass(q_mid) @ a_mid
                change = _solve(iteration, residual, n)
                new = new + change
                scale = 1 + np.max(np.abs(new))
                if np.max(np.abs(change)) <= ACCELERATION_TOLERANCE * scale:
                    break
            else:
                raise SimulationStepError(n, "the implicit iteration did not converge")
            q = q + h * v + h * h * ((0.5 - beta) * a + beta * new)
            v = v + h * ((1 - gamma) * a + gamma * new)
            a = new
            history[:, n] = q, v, a
    if not np.isfinite(history).all():
        raise SimulationStepError(count, "nonfinite state")
    time_s = np.arange(count + 1, dtype=np.float64)
    time_s *= h
    return Trajectory(time_s, *history)


def _solve(matrix: Array, rhs: Array, step: int) -> Array:
    try:
        solution = np.linalg.solve(
            np.asarray(matrix, dtype=np.float64), np.asarray(rhs, dtype=np.float64)
        )
    except np.linalg.LinAlgError as exc:
        raise SimulationStepError(step, "singular system") from exc
    if not np.isfinite(solution).all():
        raise SimulationStepError(step, "nonfinite acceleration")
    return np.asarray(solution, dtype=np.float64)
