"""Independent Cartesian energy checks for prescribed planar hub motion."""

from dataclasses import replace
from math import inf, nan

import pytest
import sympy as sp

from src.engines.pendulum_models.python.double_pendulum_model import (
    DoublePendulumDynamics,
    DoublePendulumParameters,
    DoublePendulumState,
    PlanarHub,
)

pytestmark = pytest.mark.unit
STATE = DoublePendulumState(0.43, -0.71, 1.2, -2.4)
HUB = PlanarHub(
    position_m=(0.8, -0.4),
    velocity_m_s=(-2.1, 1.9),
    acceleration_m_s2=(3.4, -5.2),
    angle_rad=-0.27,
    omega_rad_s=2.7,
    alpha_rad_s2=-4.2,
)


@pytest.mark.parametrize(
    "hub", [PlanarHub(), PlanarHub(position_m=(8, 9), velocity_m_s=(3, -2))]
)
def test_zero_motion_and_uniform_translation_preserve_fixed_hub(hub: PlanarHub) -> None:
    model = DoublePendulumDynamics()
    fixed = model.derivatives(0, STATE)
    assert model.derivatives(0, STATE, hub=hub) == fixed
    assert model.step(0, STATE, 0.01, hub_motion=lambda _: hub) == model.step(
        0, STATE, 0.01
    )
    assert model.control_affine(STATE, hub=hub) == model.control_affine(STATE)
    # Retain the original grouping of floating-point additions.
    mass = model.mass_matrix(STATE.theta2)
    c = model.coriolis_vector(STATE.theta2, STATE.omega1, STATE.omega2)
    g = model.gravity_vector(STATE.theta1, STATE.theta2)
    d = model.damping_vector(STATE.omega1, STATE.omega2)
    expected = tuple(
        row[0] * 3.6 + row[1] * (-0.8) + c[i] + g[i] + d[i]
        for i, row in enumerate(mass)
    )
    assert model.inverse_dynamics(STATE, (3.6, -0.8), hub=hub) == expected


def test_hub_sampled_at_rk4_stage_times() -> None:
    times: list[float] = []

    def motion(t: float) -> PlanarHub:
        times.append(t)
        return PlanarHub(acceleration_m_s2=(t, 0))

    model = DoublePendulumDynamics()
    assert model.step(0, STATE, 0.1, hub_motion=motion) != model.step(0, STATE, 0.1)
    assert times == pytest.approx([0, 0.05, 0.05, 0.1])


@pytest.mark.parametrize(
    "hub", [HUB, PlanarHub(alpha_rad_s2=3), PlanarHub(acceleration_m_s2=(2, 5))]
)
def test_cartesian_euler_lagrange_balance(hub: PlanarHub) -> None:
    """Differentiate the two moving COM energies without using engine loads."""
    torques = 3.8, -1.9
    model = DoublePendulumDynamics(
        forcing_functions=(lambda *_: torques[0], lambda *_: torques[1])
    )
    p = model.parameters
    arm, club = p.upper_segment, p.lower_segment
    t = sp.Symbol("t")
    q, w = sp.Matrix(sp.symbols("q1 q2")), sp.Matrix(sp.symbols("w1 w2"))
    base = (
        sp.Matrix(hub.position_m)
        + t * sp.Matrix(hub.velocity_m_s)
        + t**2 / 2 * sp.Matrix(hub.acceleration_m_s2)
    )
    angle = hub.angle_rad + t * hub.omega_rad_s + t**2 / 2 * hub.alpha_rad_s2 + q[0]

    def axis(a: sp.Expr) -> sp.Matrix:
        return sp.Matrix([sp.sin(a), -sp.cos(a)])

    def energy(r: sp.Matrix, a: sp.Expr, mass: float, inertia: float) -> sp.Expr:
        v = r.diff(t) + r.jacobian(q) * w
        rate = a.diff(t) + a.diff(q[0]) * w[0] + a.diff(q[1]) * w[1]
        return (
            mass * v.dot(v) + inertia * rate**2
        ) / 2 - mass * p.projected_gravity * r[1]

    r1 = base + arm.center_of_mass_distance * axis(angle)
    r2 = (
        base
        + arm.length_m * axis(angle)
        + club.center_of_mass_distance * axis(angle + q[1])
    )
    lag = energy(r1, angle, arm.mass_kg, arm.inertia_about_com) + energy(
        r2, angle + q[1], club.total_mass, club.inertia_about_com
    )
    momentum = sp.Matrix([lag.diff(v) for v in w])
    _, _, a1, a2 = model.derivatives(0, STATE, hub=hub)
    rate = (
        momentum.diff(t)
        + momentum.jacobian(q) * w
        + momentum.jacobian(w) * sp.Matrix([a1, a2])
    )
    loads = (
        rate
        - sp.Matrix([lag.diff(x) for x in q])
        + sp.diag(p.damping_shoulder, p.damping_wrist) * w
    )
    values = {
        t: 0,
        q[0]: STATE.theta1,
        q[1]: STATE.theta2,
        w[0]: STATE.omega1,
        w[1]: STATE.omega2,
    }
    assert [float(x.evalf(subs=values)) for x in loads] == pytest.approx(
        torques, rel=1e-11, abs=1e-11
    )
    assert model.inverse_dynamics(STATE, (a1, a2), hub=hub) == pytest.approx(torques)
    drift, control = model.control_affine(STATE, hub=hub)
    for i, expected in enumerate((a1, a2), start=2):
        assert drift[i] + sum(
            u * b for u, b in zip(torques, control[i], strict=True)
        ) == pytest.approx(expected)


def test_invalid_hub_inputs_and_nonphysical_inertia_raise() -> None:
    with pytest.raises(ValueError):
        PlanarHub(velocity_m_s=(nan, 2))
    with pytest.raises(ValueError):
        PlanarHub(alpha_rad_s2=inf)
    with pytest.raises(ValueError):
        PlanarHub(position_m=(0,))  # type: ignore[arg-type]
    model = DoublePendulumDynamics()
    with pytest.raises(ValueError):
        model.derivatives(0, replace(STATE, omega1=nan), hub=HUB)
    with pytest.raises(ValueError):
        model.derivatives(0, replace(STATE, phi=0.1), hub=HUB)
    params = DoublePendulumParameters.default()
    params.upper_segment.mass_kg = -1
    with pytest.raises(ValueError):
        DoublePendulumDynamics(params).derivatives(0, STATE, hub=HUB)
    params = DoublePendulumParameters.default()
    params.upper_segment.inertia_about_com = -100
    with pytest.raises(ValueError):
        DoublePendulumDynamics(params).derivatives(0, STATE, hub=HUB)


def test_invalid_hub_load_or_step_raises() -> None:
    model = DoublePendulumDynamics()
    with pytest.raises(ValueError):
        model.joint_torque_breakdown(STATE, (1,), hub=HUB)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        model.step(0, STATE, 0, hub_motion=lambda _: HUB)
    with pytest.raises(ValueError):
        model.step(0, STATE, 0.1, hub_motion=lambda _: None)  # type: ignore[arg-type,return-value]
