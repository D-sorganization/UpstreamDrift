"""DbC regression tests for the spatial-inertia finite and non-negative guards.

Refs #16527. A non-finite mass, COM or inertia entry, or an inertia tensor with
a negative principal moment, silently poisons every downstream rigid-body mass
matrix. These tests pin the preconditions on the shared spatial inertia helpers.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.spatial_algebra.inertia import (
    mcI,
    transform_spatial_inertia,
)

pytestmark = pytest.mark.unit


class TestMcIFiniteStateGuards:
    def test_nan_mass_rejected(self) -> None:
        with pytest.raises(ValueError, match="mass"):
            mcI(float("nan"), np.zeros(3), np.eye(3))

    def test_infinite_mass_rejected(self) -> None:
        with pytest.raises(ValueError, match="mass"):
            mcI(float("inf"), np.zeros(3), np.eye(3))

    @pytest.mark.parametrize(
        "bad_com",
        [
            np.array([np.nan, 0.0, 0.0]),
            np.array([0.0, np.inf, 0.0]),
            np.array([0.0, 0.0, -np.inf]),
        ],
    )
    def test_non_finite_com_rejected(self, bad_com: np.ndarray) -> None:
        with pytest.raises(ValueError, match="com"):
            mcI(1.0, bad_com, np.eye(3))

    @pytest.mark.parametrize("bad_value", [np.nan, np.inf])
    def test_non_finite_inertia_rejected(self, bad_value: float) -> None:
        i_com = np.eye(3)
        i_com[2, 2] = bad_value
        with pytest.raises(ValueError, match="I_com"):
            mcI(1.0, np.zeros(3), i_com)


class TestMcINonNegativeInertiaGuard:
    def test_negative_principal_moment_rejected(self) -> None:
        with pytest.raises(ValueError, match="I_com"):
            mcI(1.0, np.zeros(3), np.diag([-1.0, 1.0, 1.0]))

    def test_indefinite_inertia_rejected(self) -> None:
        indefinite = np.array([[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        with pytest.raises(ValueError, match="I_com"):
            mcI(1.0, np.zeros(3), indefinite)

    def test_positive_semidefinite_inertia_accepted(self) -> None:
        result = mcI(2.0, np.array([0.1, 0.0, 0.0]), np.diag([0.0, 0.5, 0.5]))
        assert np.all(np.linalg.eigvalsh(result) >= -1e-10)

    def test_spherical_inertia_still_accepted(self) -> None:
        mass, radius = 1.5, 0.1
        i_com = (2.0 / 5.0) * mass * radius**2 * np.eye(3)
        result = mcI(mass, np.zeros(3), i_com)
        assert result.shape == (6, 6)
        assert np.all(np.isfinite(result))


class TestTransformSpatialInertiaFiniteGuards:
    def test_non_finite_inertia_rejected(self) -> None:
        inertia = np.eye(6)
        inertia[0, 0] = np.nan
        with pytest.raises(ValueError, match="I_B"):
            transform_spatial_inertia(inertia, np.eye(6))

    def test_non_finite_transform_rejected(self) -> None:
        transform = np.eye(6)
        transform[3, 3] = np.inf
        with pytest.raises(ValueError, match="X"):
            transform_spatial_inertia(np.eye(6), transform)
