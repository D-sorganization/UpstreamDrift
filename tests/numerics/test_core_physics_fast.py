"""Fast, un-mocked canary suite for the shared core-physics numerics (#16552).

Every test imports production code and asserts a physical invariant; no mocks,
optional engine extras, Rust kernel, or display are required.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.shared.python.physics import _friction_laws as friction
from src.shared.python.physics._contact_types import ContactState, GripParameters
from src.shared.python.physics.flight_models import (
    UnifiedLaunchConditions,
    WaterlooPennerModel,
)
from src.shared.python.physics.incremental_contact_kernel import (
    ContactKernelInput,
    integrate_impulse,
)

pytestmark = pytest.mark.unit


def test_friction_cone_is_inclusive_unilateral_and_classifies_state() -> None:
    tangent = np.array([8.0, 0.0, 0.0])
    assert friction.check_friction_cone(10.0, tangent, 0.8)
    assert not friction.check_friction_cone(10.0, tangent * 1.001, 0.8)
    assert not friction.check_friction_cone(-10.0, tangent, 0.8)
    assert not friction.check_friction_cone(0.0, tangent, 0.8)

    params, still = GripParameters(), np.zeros(3)
    assert (
        friction.classify_contact_state(0.0, tangent, still, params)
        is ContactState.NO_CONTACT
    )
    assert (
        friction.classify_contact_state(10.0, tangent, still, params)
        is ContactState.STICKING
    )
    assert (
        friction.classify_contact_state(10.0, tangent * 100, still, params)
        is ContactState.SLIPPING
    )
    assert (
        friction.classify_contact_state(
            10.0, tangent, np.array([1.0, 0.0, 0.0]), params
        )
        is ContactState.SLIPPING
    )


def test_contact_decomposition_is_orthogonal_and_slip_direction_is_unit() -> None:
    force, normal = np.array([3.0, -4.0, 1.5]), np.array([0.0, 1.0, 0.0])
    normal_force, tangential = friction.decompose_contact_force(force, normal)

    assert normal_force == pytest.approx(-4.0)
    assert float(tangential @ normal) == pytest.approx(0.0)
    np.testing.assert_allclose(normal_force * normal + tangential, force)
    np.testing.assert_allclose(
        friction.compute_slip_direction(np.array([3.0, 4.0, 0.0])), [0.6, 0.8, 0.0]
    )
    np.testing.assert_array_equal(
        friction.compute_slip_direction(np.array([1e-12, 0.0, 0.0])), np.zeros(3)
    )


def _kernel_input(
    *, friction_coefficient: float, restitution: float
) -> ContactKernelInput:
    normal = np.array([1.0, 0.0, 0.0])
    tangent = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    inverse_mass = np.diag([28.0, 25.0, 31.0])
    tangent_mass = tangent.T @ inverse_mass @ tangent
    eigenvalues, eigenvectors = np.linalg.eigh(tangent_mass)
    return ContactKernelInput(
        relative_initial=np.array([45.0, 3.0, -1.0]),
        normal=normal,
        inverse_mass=inverse_mass,
        tangent=tangent,
        tangent_mass=tangent_mass,
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        friction=friction_coefficient,
        energetic_restitution=restitution,
        steps_per_compression=32,
    )


def test_impulse_respects_coulomb_cone() -> None:
    impulse, compression, rebound, slipped = integrate_impulse(
        _kernel_input(friction_coefficient=0.0, restitution=0.8),
        backend="python_reference",
    )
    assert impulse[0] > 0.0 and slipped
    assert impulse[1] == pytest.approx(0.0, abs=1e-12)
    assert impulse[2] == pytest.approx(0.0, abs=1e-12)
    assert 0.0 < rebound < compression

    mu = 0.4
    impulse, _, _, slipped = integrate_impulse(
        _kernel_input(friction_coefficient=mu, restitution=0.8),
        backend="python_reference",
    )
    assert impulse[0] > 0.0 and slipped
    assert math.hypot(impulse[1], impulse[2]) <= mu * impulse[0] + 1e-9


def test_restitution_bounds_rebound_work() -> None:
    _, compression, elastic_rebound, _ = integrate_impulse(
        _kernel_input(friction_coefficient=0.0, restitution=1.0),
        backend="python_reference",
    )
    _, dissipative_compression, dissipative_rebound, _ = integrate_impulse(
        _kernel_input(friction_coefficient=0.2, restitution=0.0),
        backend="python_reference",
    )
    assert elastic_rebound == pytest.approx(compression, rel=1e-9)
    assert dissipative_compression > 0.0
    assert dissipative_rebound == pytest.approx(0.0, abs=1e-12)


def _driver_shot(**overrides: float) -> UnifiedLaunchConditions:
    values: dict[str, float] = {
        "ball_speed": 73.0,
        "launch_angle": math.radians(11.0),
        "spin_rate": 2500.0,
    }
    values.update(overrides)
    return UnifiedLaunchConditions(**values)


def test_driver_flight_is_physically_plausible() -> None:
    result = WaterlooPennerModel().simulate(_driver_shot())

    assert result.landed and result.carry_distance is not None
    assert 150.0 < result.carry_distance < 300.0
    assert 15.0 < result.max_height < 45.0
    assert 4.0 < result.flight_time < 9.0
    assert result.landing_angle is not None and result.landing_angle > 0.0
    assert result.lateral_deviation == pytest.approx(0.0, abs=1e-9)
    positions = result.to_position_array()
    assert positions.shape == (len(result.trajectory), 3)
    assert np.isfinite(positions).all()
    assert positions[-1, 2] == pytest.approx(0.0, abs=1e-3)


def test_wind_reduces_carry() -> None:
    model = WaterlooPennerModel()
    still = model.simulate(_driver_shot())
    headwind = model.simulate(_driver_shot(wind_speed=10.0, wind_direction=0.0))

    assert still.carry_distance is not None
    assert headwind.carry_distance is not None
    assert headwind.carry_distance < still.carry_distance
