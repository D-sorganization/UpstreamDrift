"""Contracts of the implicit generalized-alpha integrator (#17890)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.shared.python.core.error_utils import SimulationStepError
from src.shared.python.physics.generalized_alpha import SecondOrderSystem, integrate

pytestmark = pytest.mark.unit


def test_incomplete_system_cannot_inherit_empty_equations() -> None:
    class IncompleteSystem(SecondOrderSystem):
        """An explicit implementation missing all three equations."""

    with pytest.raises(TypeError, match="abstract"):
        IncompleteSystem()  # type: ignore[abstract]


class Oscillator:
    """Unit-mass oscillator with an optional cubic spring."""

    def __init__(self, omega: float, damping: float = 0.0, cubic: float = 0.0) -> None:
        self.omega, self.damping, self.cubic = omega, damping, cubic

    def mass(self, q: np.ndarray) -> np.ndarray:
        return np.eye(1)

    def force(self, t: float, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        return -self.damping * v - self.omega**2 * q - self.cubic * q**3

    def tangents(self, q: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        stiffness = self.omega**2 + 3 * self.cubic * float(q[0]) ** 2
        return np.array([[self.damping]]), np.array([[stiffness]])


class _SinglePrecisionInputs(Oscillator):
    def mass(self, q: np.ndarray) -> np.ndarray:
        return np.array([[3.0]], dtype=np.float32)

    def force(self, t: float, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        return np.ones(1, dtype=np.float32)


def test_acceleration_is_solved_in_trajectory_precision() -> None:
    run = integrate(_SinglePrecisionInputs(0.0), [0.0], [0.0], 0.2, 0.1)
    assert all(field.dtype == np.float64 for field in run)
    np.testing.assert_array_equal(run.time_s, [0.0, 0.1, 0.2])
    assert run.a[0, 0] == 1.0 / 3.0


def _final_error(step: float, rho: float) -> float:
    omega, zeta = 10.0, 0.05
    run = integrate(Oscillator(omega, 2 * zeta * omega), [1.0], [0.0], 1.0, step, rho)
    wd = omega * math.sqrt(1 - zeta**2)
    exact = math.exp(-zeta * omega) * (math.cos(wd) + zeta * omega / wd * math.sin(wd))
    return abs(float(run.q[-1, 0]) - exact)


@pytest.mark.parametrize("rho", [0.0, 0.5, 0.8, 1.0])
def test_second_order_accuracy_against_the_exact_solution(rho: float) -> None:
    order = math.log2(_final_error(0.002, rho) / _final_error(0.001, rho))
    assert order == pytest.approx(2.0, abs=0.1)


def test_unresolved_mode_is_damped_only_below_unit_spectral_radius() -> None:
    stiff = Oscillator(1e5)
    kept = integrate(stiff, [1.0], [0.0], 1.0, 0.01, 1.0)
    damped = integrate(stiff, [1.0], [0.0], 1.0, 0.01, 0.5)
    assert np.abs(kept.q[-10:]).max() > 0.9
    assert np.abs(damped.q[-10:]).max() < 1e-6


def test_nonlinear_spring_conserves_energy() -> None:
    run = integrate(Oscillator(5.0, cubic=40.0), [1.0], [0.0], 2.0, 0.0005, 1.0)
    energy = 0.5 * run.v**2 + 12.5 * run.q**2 + 10.0 * run.q**4
    np.testing.assert_allclose(energy, 22.5, rtol=1e-5)


@pytest.mark.parametrize("step", [0.0, -0.1, math.nan, math.inf, True, "0.1", 0.3])
def test_invalid_or_nondividing_steps_are_refused(step: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        integrate(Oscillator(1.0), [1.0], [0.0], 1.0, step)  # type: ignore[arg-type]


@pytest.mark.parametrize("rho", [-0.1, 1.1, math.nan, True])
def test_spectral_radius_outside_the_unit_interval_is_refused(rho: float) -> None:
    with pytest.raises((TypeError, ValueError)):
        integrate(Oscillator(1.0), [1.0], [0.0], 1.0, 0.1, rho)


def test_step_count_is_bounded() -> None:
    with pytest.raises(ValueError, match="steps"):
        integrate(Oscillator(1.0), [1.0], [0.0], 1.0, 1e-12)


@pytest.mark.parametrize("q0,v0", [([math.nan], [0.0]), ([1.0], [0.0, 1.0]), ([], [])])
def test_invalid_initial_states_are_refused(q0: list, v0: list) -> None:
    with pytest.raises(ValueError):
        integrate(Oscillator(1.0), q0, v0, 1.0, 0.1)


class _BreaksAfterStart(Oscillator):
    def force(self, t: float, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        return super().force(t, q, v) * (math.nan if t > 0.1 else 1.0)


def test_diverging_solve_names_the_step_instead_of_returning_data() -> None:
    with pytest.raises(SimulationStepError, match="step 2"):
        integrate(_BreaksAfterStart(1.0), [1.0], [0.0], 1.0, 0.1)


class _WrongTangent(Oscillator):
    def tangents(self, q: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros((1, 1)), np.array([[-0.9 * self.omega**2]])


def test_stalled_iteration_is_an_error() -> None:
    with pytest.raises(SimulationStepError, match="step 1"):
        integrate(_WrongTangent(100.0), [1.0], [0.0], 1.0, 0.1)
