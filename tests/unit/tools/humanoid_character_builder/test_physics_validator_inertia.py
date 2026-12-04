"""Physically impossible inertia tensors are errors (#16189, Tools #6217).

``PhysicsValidator.validate_inertia`` used to pass a tensor with NaN/inf
components (reported as a misleading symmetry error at best) and only warned
on a diagonal-only triangle-inequality check, which misses violations hidden
by products of inertia.
"""

from __future__ import annotations

import pytest
from humanoid_character_builder.core.model import GeneratedLink
from humanoid_character_builder.mesh.inertia_calculator import InertiaResult
from humanoid_character_builder.validation.physics_validator import PhysicsValidator

pytestmark = pytest.mark.unit


@pytest.fixture
def link() -> GeneratedLink:
    return GeneratedLink(
        name="test_link",
        mass=1.0,
        inertia=InertiaResult.create_default(1.0),
        visual_geometry=None,
        collision_geometry=None,
        origin_xyz=(0.0, 0.0, 0.0),
        origin_rpy=(0.0, 0.0, 0.0),
    )


def _set_diagonal(link: GeneratedLink, ixx: float, iyy: float, izz: float) -> None:
    link.inertia.ixx, link.inertia.iyy, link.inertia.izz = ixx, iyy, izz


def test_axis_aligned_triangle_violation_is_an_error(link: GeneratedLink) -> None:
    _set_diagonal(link, 1.0, 1.0, 3.0)

    result = PhysicsValidator().validate_inertia(link)

    assert not result.is_valid
    assert any("triangle inequality" in msg for msg in result.messages)


def test_principal_moment_violation_hidden_by_products_is_an_error(
    link: GeneratedLink,
) -> None:
    # Diagonal (1, 1.45, 1.45) passes the diagonal check, but the principal
    # moments are (0.9, 1.0, 2.0) and 0.9 + 1.0 < 2.0.
    _set_diagonal(link, 1.0, 1.45, 1.45)
    link.inertia.iyz = 0.55

    result = PhysicsValidator().validate_inertia(link)

    assert not result.is_valid
    assert any("principal moments" in msg for msg in result.messages)


def test_thin_rod_equality_is_valid(link: GeneratedLink) -> None:
    _set_diagonal(link, 1.0, 1.0, 2.0)

    assert PhysicsValidator().validate_inertia(link).is_valid


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_non_finite_inertia_is_invalid(link: GeneratedLink, value: float) -> None:
    link.inertia.ixy = value

    result = PhysicsValidator().validate_inertia(link)

    assert not result.is_valid
    assert result.messages == ["ERROR: Inertia components must be finite"]


def test_default_inertia_stays_valid(link: GeneratedLink) -> None:
    result = PhysicsValidator().validate_inertia(link)

    assert result.is_valid
    assert not result.messages
