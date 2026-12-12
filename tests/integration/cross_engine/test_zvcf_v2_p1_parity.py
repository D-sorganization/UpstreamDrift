"""Compare the ODE backend with the pendulum engine on identical parameters."""

import numpy as np
import pytest

from src.engines.physics_engines.pendulum.python.pendulum_physics_engine import (
    PendulumPhysicsEngine,
)
from src.shared.python.simulation_backends import GolfModelParams, ztcf_zvcf
from src.shared.python.simulation_backends.ode_backend import ODEBackend


@pytest.mark.integration
def test_pendulum_parity() -> None:
    params = GolfModelParams.default()
    ode = ODEBackend(params)
    engine = PendulumPhysicsEngine()
    engine.dynamics.parameters = params.to_double_pendulum_parameters()
    engine.dynamics.refresh_cache()
    q, v, tau = np.array([0.35, -0.2]), np.array([0.5, -0.3]), np.array([1.2, -0.4])
    result = ztcf_zvcf.decompose_affine_unconstrained(
        q=q,
        v=v,
        tau=tau,
        mass_matrix=ode.mass_matrix(q),
        actuation_matrix=np.eye(2),
        bias_and_passive_forces=ode.bias_forces(q, v),
        static_bias_forces=ode.bias_forces(q, np.zeros(2)),
    )
    for actual, expected in (
        (result.a_full, ode.forward_dynamics(q, v, tau)),
        (result.a_ztcf, engine.compute_ztcf(q, v)),
        (result.a_zvcf, engine.compute_zvcf_v2(q, v, tau)),
        (result.a_zvbl, engine.compute_zvbl(q)),
    ):
        np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=1e-14)
