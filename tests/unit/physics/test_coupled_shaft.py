"""Two-way coupling checks for the hub-driven flexible club (#17890)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.physics.coupled_shaft import CoupledHubShaft, HubDrive
from src.shared.python.physics.flexible_shaft import (
    FiniteElementShaftModel,
    ShaftProperties,
    compute_section_area,
    compute_section_inertia,
    create_standard_shaft,
)
from src.shared.python.physics.generalized_alpha import integrate

pytestmark = pytest.mark.unit

DRIVE = HubDrive(inertia_kg_m2=1.0, radius_m=0.6, peak_torque_nm=300.0, duration_s=0.25)


def _uniform(modulus: float = 130e9) -> ShaftProperties:
    shaft = create_standard_shaft(length=1.0, tip_diameter=0.012, butt_diameter=0.012)
    return replace(shaft, youngs_modulus=modulus)


def _inertia(shaft: ShaftProperties, head: float, radius: float) -> float:
    mu = shaft.density * compute_section_area(0.012, 0.001)
    return mu * ((radius + 1) ** 3 - radius**3) / 3 + head * (radius + 1) ** 2


def test_stiff_shaft_reproduces_the_rigid_impulse_solution() -> None:
    shaft = _uniform(modulus=1e16)
    model = CoupledHubShaft(shaft, 0.2, DRIVE)
    outcome = model.solve(0.0005)
    inertia = 1.0 + _inertia(shaft, 0.2, 0.6)
    expected = 0.5 * 300.0 * 0.25 / inertia * 1.6  # sin^2 pulse impulse
    assert outcome.head_speed_mps == pytest.approx(expected, rel=1e-4)


def test_heavy_hub_recovers_the_clamped_beam_frequencies() -> None:
    shaft = _uniform()
    beam = FiniteElementShaftModel(8)
    beam.initialize(shaft)
    heavy = replace(DRIVE, inertia_kg_m2=1e9)
    model = CoupledHubShaft(shaft, 1e-12, heavy, n_elements=8, n_modes=3)
    assert model.max_frequency_hz(0.0) == pytest.approx(
        beam.compute_natural_frequencies(3)[-1], rel=1e-6
    )


def test_light_hub_and_rotation_raise_the_resolved_frequency() -> None:
    model = CoupledHubShaft(_uniform(), 0.2, DRIVE)
    heavy = CoupledHubShaft(_uniform(), 0.2, replace(DRIVE, inertia_kg_m2=1e9))
    assert model.max_frequency_hz(0.0) > heavy.max_frequency_hz(0.0)
    assert model.max_frequency_hz(40.0) > model.max_frequency_hz(0.0)


def test_input_work_equals_stored_energy_plus_damping_loss() -> None:
    model = CoupledHubShaft(_uniform(), 0.2, DRIVE)
    zero = np.zeros(4)
    run = integrate(model, zero, zero, 0.25, 0.00005, 1.0)
    damping, stiffness = model.tangents(zero, zero)
    torque = np.array([model.torque(t) for t in run.time_s])
    loss = np.einsum("ni,ij,nj->n", run.v, damping, run.v)
    work = np.trapezoid(torque * run.v[:, 0] - loss, run.time_s)
    q, v = run.q[-1], run.v[-1]
    stored = 0.5 * v @ model.mass(q) @ v + 0.5 * q @ stiffness @ q
    assert stored == pytest.approx(work, rel=1e-5)


def test_slow_drive_gives_the_cantilever_root_strain() -> None:
    shaft, head, radius = _uniform(), 0.2, 0.6
    slow = HubDrive(1.0, radius, 0.5, 4.0)
    model = CoupledHubShaft(shaft, head, slow, n_elements=8, n_modes=16)
    peak = model.solve(0.002).peak_strain
    mu = shaft.density * compute_section_area(0.012, 0.001)
    alpha = 0.5 / (1.0 + _inertia(shaft, head, radius))
    moment = alpha * (mu * (radius / 2 + 1 / 3) + head * (radius + 1))
    bending = shaft.youngs_modulus * compute_section_inertia(0.012, 0.001)
    assert peak == pytest.approx(moment * 0.006 / bending, rel=0.02)


def test_hub_reaction_stays_below_the_applied_torque() -> None:
    outcome = CoupledHubShaft(_uniform(), 0.2, DRIVE).solve(0.0001)
    assert 0 < outcome.peak_reaction_nm < 300.0
    assert outcome.max_frequency_hz > 0


@pytest.mark.parametrize("field", ["inertia_kg_m2", "peak_torque_nm", "duration_s"])
@pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf, True])
def test_invalid_drive_is_refused(field: str, value: float) -> None:
    with pytest.raises((TypeError, ValueError)):
        replace(DRIVE, **{field: value})


@pytest.mark.parametrize(
    "kwargs", [{"n_modes": 0}, {"n_modes": 17}, {"n_modes": True}, {"n_elements": 0}]
)
def test_invalid_discretization_is_refused(kwargs: dict[str, int]) -> None:
    with pytest.raises((TypeError, ValueError)):
        CoupledHubShaft(_uniform(), 0.2, DRIVE, **kwargs)


@pytest.mark.parametrize("mass", [0.0, -0.2, math.nan, True])
def test_invalid_head_mass_is_refused(mass: float) -> None:
    with pytest.raises((TypeError, ValueError)):
        CoupledHubShaft(_uniform(), mass, DRIVE)
