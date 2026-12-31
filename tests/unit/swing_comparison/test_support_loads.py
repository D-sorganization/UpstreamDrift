"""Analytic checks for foot support without a hidden root actuator (#17860)."""

import numpy as np
import pytest

from src.shared.python.swing_comparison.support_loads import (
    ROOT_TOLERANCE,
    foot_forces,
)

pytestmark = pytest.mark.unit


def contacts(*points: tuple[float, float, float]) -> np.ndarray:
    """Point contacts about the world origin: force rows, then moment rows."""
    blocks = []
    for x, y, z in points:
        lever = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        blocks.append(np.hstack((np.eye(3), lever.T)))
    return np.vstack(blocks)


FEET = contacts((0.1, 0.2, 0), (-0.1, 0.2, 0), (0.1, -0.2, 0), (-0.1, -0.2, 0))


def test_weight_inside_the_stance_balances_exactly() -> None:
    demand = np.array([50.0, -20.0, 700.0, 7.0, -14.0, 3.0])
    force, root = foot_forces(FEET, demand, 0.6)
    assert np.abs(root).max() <= ROOT_TOLERANCE
    np.testing.assert_allclose(FEET.T @ force, demand, atol=ROOT_TOLERANCE)
    split = force.reshape(-1, 3)
    assert (np.hypot(split[:, 0], split[:, 1]) <= 0.6 * split[:, 2] + 1e-6).all()


def test_shortfall_is_reported_and_never_supplied() -> None:
    # 700 N of weight at mu = 0.5 can resist only 350 N of the 500 N shear.
    demand = np.array([500.0, 0.0, 700.0, 0.0, 0.0, 0.0])
    force, root = foot_forces(FEET, demand, 0.5)
    split = force.reshape(-1, 3)
    assert root[0] > 50
    assert (np.hypot(split[:, 0], split[:, 1]) <= 0.5 * split[:, 2] + 1e-3).all()
    np.testing.assert_allclose(FEET.T @ force + root, demand, atol=1e-9)


def test_feet_cannot_pull_and_no_contact_supports_nothing() -> None:
    lifted = np.array([0.0, 0.0, -100.0, 0.0, 0.0, 0.0])
    force, root = foot_forces(FEET, lifted, 0.6)
    assert (force.reshape(-1, 3)[:, 2] >= -1e-3).all()
    assert root[2] == pytest.approx(-100, abs=0.01)
    force, root = foot_forces(np.zeros((0, 6)), lifted, 0.6)
    assert force.size == 0
    np.testing.assert_array_equal(root, lifted)


@pytest.mark.parametrize(
    "jacobian, demand, mu",
    [
        (np.zeros((4, 6)), np.zeros(6), 0.6),
        (FEET, np.zeros(5), 0.6),
        (FEET, np.full(6, np.nan), 0.6),
        (FEET, np.zeros(6), 0.0),
    ],
)
def test_malformed_support_is_refused(
    jacobian: np.ndarray, demand: np.ndarray, mu: float
) -> None:
    with pytest.raises(ValueError, match="Expected"):
        foot_forces(jacobian, demand, mu)
