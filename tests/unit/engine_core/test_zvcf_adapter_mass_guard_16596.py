"""SPD and conditioning guards for ADR-0062 mass solves (#16596)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.engine_core import zvcf_adapter as zc

pytestmark = pytest.mark.unit


def test_checked_mass_accepts_a_well_conditioned_spd_matrix() -> None:
    mass = np.array([[4.0, 1.5], [1.5, 2.0]])
    np.testing.assert_array_equal(zc.checked_mass(mass), mass)


def test_checked_mass_rejects_a_non_symmetric_matrix() -> None:
    with pytest.raises(zc.ZvcfNonSPDError, match="symmetric"):
        zc.checked_mass(np.array([[1.0, 2.0], [0.0, 1.0]]))


def test_checked_mass_rejects_an_indefinite_matrix() -> None:
    with pytest.raises(zc.ZvcfNonSPDError, match="positive definite"):
        zc.checked_mass(np.array([[1.0, 3.0], [3.0, -1.0]]))


def test_checked_mass_rejects_a_non_finite_matrix() -> None:
    with pytest.raises(zc.ZvcfNonSPDError, match="finite"):
        zc.checked_mass(np.array([[np.nan, 0.0], [0.0, 1.0]]))


def test_checked_mass_rejects_an_ill_conditioned_matrix() -> None:
    with pytest.raises(zc.ZvcfUnsupportedError, match="condition number"):
        zc.checked_mass(np.diag([1e-13, 1.0]))


def test_checked_mass_honours_a_tighter_condition_budget() -> None:
    with pytest.raises(zc.ZvcfUnsupportedError, match="condition number"):
        zc.checked_mass(np.diag([1e-4, 1.0]), kappa_max=1e3)
