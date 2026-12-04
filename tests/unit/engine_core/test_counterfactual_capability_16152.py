"""ADR-0062 D5 capability declarations: fail-closed default, putting green (#16152).

Every adapter declares exactly one capability. An adapter that has not been
certified inherits ``unsupported`` and its ``compute_zvcf_v2`` raises the typed
error: never ``M^-1 tau``, a ``zvcf/1`` value or zeros.

The putting green is unactuated; ``tau`` is an applied in-plane force
(``B = I``). The ``(q, v)`` dynamics queries use the rolling regime, whose
friction depends on ``(q, v)`` alone, so on that frozen branch
``zvcf/2 = a(q, v, tau) - a(q, v, 0) = tau / m`` exactly. At rest the regime
would be static friction, which these queries do not model: fail closed.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.engines.physics_engines.pendulum.python.golf_swing_physics_engine import (
    GolfSwingPendulumEngine,
)
from src.engines.physics_engines.pendulum.python.pendulum_physics_engine import (
    PendulumPhysicsEngine,
)
from src.engines.physics_engines.putting_green.python.shared_engine import (
    SharedPuttingEngine,
)
from src.shared.python.core.physics_constants import GOLF_BALL_MASS_KG
from src.shared.python.engine_core.base_physics_engine import BasePhysicsEngine
from src.shared.python.simulation_backends.zvcf_v2 import (
    AdapterCapability,
    UnsupportedCounterfactualError,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


class _UncertifiedEngine(SharedPuttingEngine):
    """An adapter that overrides nothing ADR-0062 specific."""

    counterfactual_capability = BasePhysicsEngine.counterfactual_capability
    compute_zvcf_v2 = BasePhysicsEngine.compute_zvcf_v2


def test_uncertified_adapter_defaults_to_unsupported_and_fails_closed() -> None:
    engine = _UncertifiedEngine()
    assert engine.counterfactual_capability() is AdapterCapability.UNSUPPORTED
    with pytest.raises(UnsupportedCounterfactualError, match="unsupported"):
        engine.compute_zvcf_v2(np.zeros(2), np.ones(2), np.ones(2))


@pytest.mark.parametrize(
    ("engine_type", "capability"),
    [
        (PendulumPhysicsEngine, AdapterCapability.DIRECT_OPERATOR),
        (GolfSwingPendulumEngine, AdapterCapability.DIRECT_OPERATOR),
        (SharedPuttingEngine, AdapterCapability.SAME_BRANCH),
    ],
)
def test_pendulum_and_putting_green_declare_adr_matrix_capability(
    engine_type: type, capability: AdapterCapability
) -> None:
    assert engine_type().counterfactual_capability() is capability


def test_putting_green_zvcf_v2_is_force_over_mass_on_the_rolling_branch() -> None:
    engine = SharedPuttingEngine()
    q, tau = np.array([0.4, -1.3]), np.array([0.02, -0.035])
    expected = tau / float(GOLF_BALL_MASS_KG)
    for v in (np.array([1.1, 0.3]), np.array([-0.05, 2.4]), np.array([0.0, 1e-6])):
        np.testing.assert_allclose(
            engine.compute_zvcf_v2(q, v, tau), expected, rtol=1e-14, atol=0.0
        )


def test_putting_green_zvcf_v2_fails_closed_at_rest() -> None:
    engine = SharedPuttingEngine()
    with pytest.raises(UnsupportedCounterfactualError, match="rolling"):
        engine.compute_zvcf_v2(np.zeros(2), np.zeros(2), np.array([0.01, 0.0]))


@pytest.mark.parametrize(
    ("q", "v", "tau"),
    [
        (np.zeros(2), np.ones(2), np.ones(3)),
        (np.zeros(2), np.ones(2), np.array([np.nan, 0.0])),
        (np.zeros(2), np.array([np.inf, 1.0]), np.ones(2)),
        (np.zeros(3), np.ones(2), np.ones(2)),
    ],
)
def test_putting_green_zvcf_v2_preconditions(
    q: np.ndarray, v: np.ndarray, tau: np.ndarray
) -> None:
    with pytest.raises(ValueError):
        SharedPuttingEngine().compute_zvcf_v2(q, v, tau)
