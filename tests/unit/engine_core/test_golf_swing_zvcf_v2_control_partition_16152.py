"""ADR-0062 D4 proximal/distal control partition for the golf-swing engine (#16152).

The golf-swing pendulum is ``direct_operator`` (D5), unconstrained and fully
actuated (``H = M^-1``, ``B = I``), so it may publish the D4 control
sub-components. The shoulder actuator is the proximal set and the wrist actuator
the distal set; the parts must sum to ``zvcf/2`` with nothing double-counted.
Each part is checked against ``compute_control_acceleration``, which inverts the
2x2 mass matrix in closed form rather than through ``np.linalg.solve``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src.engines.physics_engines.pendulum.python.golf_swing_physics_engine import (
    ACTUATOR_JOINTS,
    PROXIMAL_DISTAL_JOINTS,
    GolfSwingPendulumEngine,
    proximal_distal_groups,
)
from src.shared.python.core.contracts import StateError
from src.shared.python.simulation_backends.zvcf_v2 import (
    ZVCF_V2_ID,
    ZvcfControlPartition,
)

pytestmark = [pytest.mark.unit, pytest.mark.scientific]

# Machine precision. Never widened to pass (ADR-0062, Validation).
RTOL = 1e-12
ATOL = 1e-12

CUSTOM_PARAMS = {"m1": 6.2, "m2": 0.11, "L1": 0.71, "L2": 1.07, "mClub": 0.205}

STATES = [
    (np.array([0.35, -0.2]), np.array([0.5, -0.3]), np.array([1.2, -0.4])),
    (np.array([-1.1, 2.4]), np.array([-3.0, 7.5]), np.array([-25.0, 3.5])),
    (np.array([2.9, -0.05]), np.array([0.0, 0.0]), np.array([0.0, 0.8])),
]


@pytest.fixture(params=[None, CUSTOM_PARAMS], ids=["default", "custom"])
def engine(request: pytest.FixtureRequest) -> GolfSwingPendulumEngine:
    eng = GolfSwingPendulumEngine(params=request.param)
    if not eng._is_initialized:
        raise RuntimeError("vendored double_pendulum_golf model is required")
    return eng


def _part_basis(name: str) -> np.ndarray:
    basis = np.zeros(len(ACTUATOR_JOINTS))
    basis[list(proximal_distal_groups()[name])] = 1.0
    return basis


def test_declared_groups_are_the_shoulder_and_wrist() -> None:
    assert ACTUATOR_JOINTS == ("shoulder", "wrist")
    assert dict(PROXIMAL_DISTAL_JOINTS) == {
        "proximal": ("shoulder",),
        "distal": ("wrist",),
    }
    assert dict(proximal_distal_groups()) == {"proximal": (0,), "distal": (1,)}


def test_declared_groups_are_read_only() -> None:
    with pytest.raises(TypeError):
        writable: Any = PROXIMAL_DISTAL_JOINTS
        writable["proximal"] = ("wrist",)


@pytest.mark.parametrize(("q", "v", "tau"), STATES)
def test_parts_are_each_actuators_own_column(
    engine: GolfSwingPendulumEngine, q: np.ndarray, v: np.ndarray, tau: np.ndarray
) -> None:
    split = engine.compute_zvcf_proximal_distal(q, v, tau)
    assert isinstance(split, ZvcfControlPartition)
    assert split.zvcf_id == ZVCF_V2_ID
    for name in ("proximal", "distal"):
        engine.set_state(q, v)
        expected = engine.compute_control_acceleration(_part_basis(name) * tau)
        np.testing.assert_allclose(split.parts[name], expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize(("q", "v", "tau"), STATES)
def test_parts_sum_to_zvcf_v2(
    engine: GolfSwingPendulumEngine, q: np.ndarray, v: np.ndarray, tau: np.ndarray
) -> None:
    split = engine.compute_zvcf_proximal_distal(q, v, tau)
    np.testing.assert_allclose(
        split.total, engine.compute_zvcf_v2(q, v, tau), rtol=RTOL, atol=ATOL
    )


def test_velocity_does_not_enter_the_partition(engine: GolfSwingPendulumEngine) -> None:
    q, v, tau = STATES[1]
    moving = engine.compute_zvcf_proximal_distal(q, v, tau)
    still = engine.compute_zvcf_proximal_distal(q, np.zeros_like(v), tau)
    for name in ("proximal", "distal"):
        np.testing.assert_allclose(
            moving.parts[name], still.parts[name], rtol=RTOL, atol=ATOL
        )


def test_engine_state_is_restored(engine: GolfSwingPendulumEngine) -> None:
    engine.set_state(np.array([0.4, -0.7]), np.array([1.5, 2.5]))
    before = engine._state.copy()
    q, v, tau = STATES[1]
    engine.compute_zvcf_proximal_distal(q, v, tau)
    np.testing.assert_array_equal(engine._state, before)


def test_engine_state_is_restored_on_error(engine: GolfSwingPendulumEngine) -> None:
    before = engine._state.copy()
    with pytest.raises(ValueError):
        engine.compute_zvcf_proximal_distal(np.zeros(2), np.zeros(2), np.zeros(3))
    np.testing.assert_array_equal(engine._state, before)


def test_parts_are_read_only(engine: GolfSwingPendulumEngine) -> None:
    q, v, tau = STATES[0]
    split = engine.compute_zvcf_proximal_distal(q, v, tau)
    with pytest.raises(ValueError):
        split.parts["proximal"][0] = 0.0


def test_uninitialised_engine_refuses(engine: GolfSwingPendulumEngine) -> None:
    engine._is_initialized = False
    q, v, tau = STATES[0]
    with pytest.raises(StateError):
        engine.compute_zvcf_proximal_distal(q, v, tau)


@pytest.mark.parametrize(
    ("q", "v", "tau"),
    [
        (np.array([np.nan, 0.0]), np.zeros(2), np.zeros(2)),
        (np.zeros(2), np.array([np.inf, 0.0]), np.zeros(2)),
        (np.zeros(2), np.zeros(2), np.array([np.nan, 0.0])),
        (np.zeros(3), np.zeros(2), np.zeros(2)),
        (np.zeros(2), np.zeros(2), np.zeros(3)),
        (np.zeros(2), np.zeros(2), None),
        (None, np.zeros(2), np.zeros(2)),
    ],
)
def test_invalid_state_is_rejected(
    engine: GolfSwingPendulumEngine, q: Any, v: Any, tau: Any
) -> None:
    with pytest.raises(ValueError):
        engine.compute_zvcf_proximal_distal(q, v, tau)
