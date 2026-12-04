"""Triangle inequality on principal moments, not on diagonal entries.

A physical rigid body satisfies ``|Ia - Ib| <= Ic <= Ia + Ib`` for its
principal moments (the eigenvalues of the inertia tensor). The diagonal
entries of a rotated tensor are weighted averages of those moments, so a
check on ``ixx``/``iyy``/``izz`` alone accepts non-physical tensors whose
principal moments violate the inequality. These tests pin the eigenvalue
check in ``Inertia``, ``Validator`` and ``PhysicsValidator``, and pin that a
violation is an error in ``PhysicsValidator`` rather than a warning.
"""

from __future__ import annotations

import numpy as np
import pytest
from src.shared.python.model_generation.core.physics_validation import (
    PhysicsValidator,
)
from src.shared.python.model_generation.core.types import Inertia
from src.shared.python.model_generation.core.validation import Validator

pytestmark = pytest.mark.unit


def _rotated(principal: tuple[float, float, float], angle_deg: float) -> Inertia:
    """Return ``diag(principal)`` rotated about the x axis by ``angle_deg``."""
    theta = np.deg2rad(angle_deg)
    cosine, sine = np.cos(theta), np.sin(theta)
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])
    return Inertia.from_matrix(rotation @ np.diag(principal) @ rotation.T)


# Principal moments (1, 1, 3) violate 1 + 1 >= 3. Rotated 45 deg about x the
# diagonal becomes (1, 2, 2), which passes a diagonal-only check.
NON_PHYSICAL = _rotated((1.0, 1.0, 3.0), 45.0)


def test_counter_example_diagonal_passes_but_principal_fails() -> None:
    diagonal = (NON_PHYSICAL.ixx, NON_PHYSICAL.iyy, NON_PHYSICAL.izz)
    assert diagonal == pytest.approx((1.0, 2.0, 2.0))
    assert NON_PHYSICAL.is_positive_definite()


def test_inertia_rejects_rotated_non_physical_tensor() -> None:
    assert not NON_PHYSICAL.satisfies_triangle_inequality()


def test_validator_strict_rejects_rotated_non_physical_tensor() -> None:
    result = Validator.validate_inertia(NON_PHYSICAL, strict=True)
    assert not result.is_valid
    assert any("INERTIA_003" in message for message in result.get_error_messages())


def test_physics_validator_rejects_rotated_non_physical_tensor() -> None:
    result = PhysicsValidator().validate_inertia_tensor(NON_PHYSICAL)
    assert not result.satisfies_triangle_inequality
    assert not result.is_valid
    assert any("Triangle inequality" in error for error in result.errors)


def test_physics_validator_axis_aligned_violation_is_an_error() -> None:
    bad = Inertia(ixx=0.1, iyy=0.1, izz=1.0, mass=1.0)
    result = PhysicsValidator().validate_inertia_tensor(bad)
    assert not result.satisfies_triangle_inequality
    assert not result.is_valid


@pytest.mark.parametrize("angle_deg", [0.0, 30.0, 45.0, 73.0])
def test_thin_plate_boundary_is_accepted(angle_deg: float) -> None:
    # A flat lamina sits exactly on the boundary (1 + 2 == 3); rotation adds
    # floating-point round-off that must not flip it to a violation.
    plate = _rotated((1.0, 2.0, 3.0), angle_deg)
    assert plate.satisfies_triangle_inequality()
    assert Validator.validate_inertia(plate, strict=True).is_valid
    assert PhysicsValidator().validate_inertia_tensor(plate).is_valid


@pytest.mark.parametrize("angle_deg", [0.0, 20.0, 60.0])
def test_rotated_box_is_accepted(angle_deg: float) -> None:
    box = Inertia.from_box(mass=5.0, size_x=0.3, size_y=0.5, size_z=0.7)
    principal = (box.ixx, box.iyy, box.izz)
    rotated = _rotated(principal, angle_deg)
    assert rotated.satisfies_triangle_inequality()
    result = PhysicsValidator().validate_inertia_tensor(rotated)
    assert result.is_valid
    assert result.satisfies_triangle_inequality
