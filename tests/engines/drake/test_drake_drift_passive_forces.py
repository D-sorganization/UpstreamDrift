"""Drake drift / ZTCF must include joint damping and spring force elements.

UD-D-01 (audit 2026-12-22): ``DrakePhysicsEngine._passive_acceleration`` built its
bias force from ``CalcGravityGeneralizedForces`` only. Drake keeps joint viscous
damping and spring elements out of that call — they enter the plant only through
``CalcForceElementsContribution`` — so the adapter returned the drift of a plant
with every passive joint force deleted while ``step()`` integrated the real
plant. SPEC.md §4 requires ZTCF to retain "velocity-dependent, gravity and other
autonomous terms of the declared plant".

The reference used here is Drake's own ``MultibodyPlant.EvalTimeDerivatives`` on
the zero-actuation plant, which is the integrator right-hand side rather than the
adapter's inverse-dynamics formulation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.requires_drake]

_FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "models"
_URDF_DAMPED = _FIXTURES / "double_pendulum_damped.urdf"
_URDF_UNDAMPED = _FIXTURES / "double_pendulum.urdf"
_Q = np.array([0.4, -0.7])
_V = np.array([1.5, -2.0])


def _load(urdf: Path):
    from src.engines.physics_engines.drake.python.drake_physics_engine import (
        DrakePhysicsEngine,
    )

    engine = DrakePhysicsEngine(time_step=0.0)
    engine.load_from_path(str(urdf))
    engine.set_state(_Q, _V)
    return engine


def _plant_velocity_dot(engine) -> np.ndarray:
    """Return Drake's own zero-actuation ``v̇`` from the plant's derivatives."""
    ctx = engine.plant_context
    engine.plant.SetPositions(ctx, _Q)
    engine.plant.SetVelocities(ctx, _V)
    derivatives = engine.plant.EvalTimeDerivatives(ctx)
    # ``derivatives`` is the state derivative, so its "generalized velocity"
    # block is d(v)/dt, the plant's own zero-actuation acceleration.
    return np.array(derivatives.get_generalized_velocity().CopyToVector())


def test_drift_matches_plant_time_derivatives() -> None:
    """Drift acceleration equals the plant's own zero-actuation acceleration."""
    engine = _load(_URDF_DAMPED)

    np.testing.assert_allclose(
        engine.compute_drift_acceleration(),
        _plant_velocity_dot(engine),
        atol=1e-10,
    )


def test_ztcf_equals_drift_at_current_state() -> None:
    """ZTCF at the current state is the drift component (SPEC.md §4)."""
    engine = _load(_URDF_DAMPED)

    np.testing.assert_allclose(
        engine.compute_ztcf(_Q, _V),
        engine.compute_drift_acceleration(),
        atol=1e-12,
    )


def test_drift_plus_control_equals_actuated_acceleration() -> None:
    """``drift + M⁻¹τ`` equals the plant's acceleration with ``τ`` applied."""
    engine = _load(_URDF_DAMPED)
    tau = np.array([1.5, -0.7])

    ctx = engine.plant_context
    engine.plant.SetPositions(ctx, _Q)
    engine.plant.SetVelocities(ctx, _V)
    port = engine.plant.get_applied_generalized_force_input_port()
    try:
        port.FixValue(ctx, tau)
        derivatives = engine.plant.EvalTimeDerivatives(ctx)
        expected = np.array(derivatives.get_generalized_velocity().CopyToVector())
    finally:
        port.FixValue(ctx, np.zeros(engine.plant.num_velocities()))

    actuated = (
        engine.compute_drift_acceleration() + engine.compute_control_acceleration(tau)
    )

    np.testing.assert_allclose(actuated, expected, atol=1e-10)


def test_undamped_drift_unchanged() -> None:
    """The undamped fixture keeps agreeing with the plant (no tolerance slack)."""
    engine = _load(_URDF_UNDAMPED)

    np.testing.assert_allclose(
        engine.compute_drift_acceleration(),
        _plant_velocity_dot(engine),
        atol=1e-10,
    )
