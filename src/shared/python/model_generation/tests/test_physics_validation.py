"""Tests for Physics Validation module."""

import math
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pytest
from src.shared.python.model_generation.core.physics_validation import (
    PhysicsValidator,
)
from src.shared.python.model_generation.core.types import Inertia, Link


@dataclass
class MockOrigin:
    """Mock origin for testing."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


@dataclass
class MockInertia:
    """Mock inertia for testing."""

    mass: float = 1.0
    ixx: float = 1.0
    iyy: float = 1.0
    izz: float = 1.0
    ixy: float = 0.0
    ixz: float = 0.0
    iyz: float = 0.0


@dataclass
class MockInertial:
    """Mock inertial for testing."""

    mass: float = 1.0
    origin: MockOrigin | None = None

    def __post_init__(self) -> None:
        if self.origin is None:
            self.origin = MockOrigin()


@dataclass
class MockGeometry:
    """Mock geometry for testing."""

    radius: float = 0.1


@dataclass
class MockCollision:
    """Mock collision for testing."""

    geometry: MockGeometry | None = None
    origin: MockOrigin | None = None

    def __post_init__(self) -> None:
        if self.geometry is None:
            self.geometry = MockGeometry()
        if self.origin is None:
            self.origin = MockOrigin()


@dataclass
class MockLink:
    """Mock link for testing."""

    name: str
    inertial: MockInertial | None = None
    collision: MockCollision | None = None

    def __post_init__(self) -> None:
        if self.inertial is None:
            self.inertial = MockInertial()


def _as_inertia(mock: MockInertia) -> Inertia:
    """The validator reads inertia fields; the mock supplies those fields."""
    return cast(Inertia, mock)


def _as_links(mocks: list[MockLink]) -> list[Link]:
    """Stability and collision checks read link fields the mocks supply."""
    return cast(list[Link], mocks)


class TestInertiaValidation:
    """Tests for inertia tensor validation."""

    @pytest.fixture
    def validator(self) -> PhysicsValidator:
        return PhysicsValidator()

    def test_valid_inertia(self, validator: PhysicsValidator) -> None:
        """Test validation of valid inertia tensor."""
        inertia = MockInertia(mass=1.0, ixx=1.0, iyy=1.0, izz=1.0)
        result = validator.validate_inertia_tensor(_as_inertia(inertia))

        assert result.is_valid
        assert result.is_symmetric
        assert result.is_positive_definite
        assert result.satisfies_triangle_inequality

    def test_negative_diagonal(self, validator: PhysicsValidator) -> None:
        """Test detection of negative diagonal elements."""
        inertia = MockInertia(mass=1.0, ixx=-1.0, iyy=1.0, izz=1.0)
        result = validator.validate_inertia_tensor(_as_inertia(inertia))

        assert not result.is_valid
        assert not result.is_positive_definite

    def test_triangle_inequality_violation(self, validator: PhysicsValidator) -> None:
        """Test detection of triangle inequality violation."""
        # Izz > Ixx + Iyy violates triangle inequality
        inertia = MockInertia(mass=1.0, ixx=0.1, iyy=0.1, izz=1.0)
        result = validator.validate_inertia_tensor(_as_inertia(inertia))

        assert not result.satisfies_triangle_inequality
        assert not result.is_valid
        assert any("Triangle inequality" in e for e in result.errors)

    def test_eigenvalue_computation(self, validator: PhysicsValidator) -> None:
        """Test eigenvalue computation."""
        inertia = MockInertia(mass=1.0, ixx=1.0, iyy=2.0, izz=3.0)
        result = validator.validate_inertia_tensor(_as_inertia(inertia))

        assert result.eigenvalues is not None
        assert len(result.eigenvalues) == 3
        # Eigenvalues should be approximately the diagonal elements for diagonal matrix
        assert sorted(result.eigenvalues) == pytest.approx([1.0, 2.0, 3.0], rel=0.01)

    def test_condition_number_warning(self, validator: PhysicsValidator) -> None:
        """Test warning for high condition number."""
        # Very different diagonal elements
        inertia = MockInertia(mass=1.0, ixx=1e-6, iyy=1.0, izz=1.0)
        result = validator.validate_inertia_tensor(_as_inertia(inertia))

        assert result.condition_number is not None
        assert result.condition_number > 1e5
        # Should have warning about numerical stability
        assert any("condition number" in w.lower() for w in result.warnings)


@pytest.mark.unit
class TestStaticStability:
    """Tests for static stability analysis."""

    @pytest.fixture
    def validator(self) -> PhysicsValidator:
        return PhysicsValidator()

    def test_empty_links(self, validator: PhysicsValidator) -> None:
        """Test stability with no links."""
        result = validator.check_static_stability([])

        assert not result.is_stable

    def test_single_link_stability(self, validator: PhysicsValidator) -> None:
        """Test stability with single link."""
        link = MockLink(name="base", inertial=MockInertial(mass=1.0))
        result = validator.check_static_stability(_as_links([link]))

        assert result.center_of_mass == (0.0, 0.0, 0.0)

    @staticmethod
    def _grounded_link(
        name: str, mass: float, x: float, y: float, z: float
    ) -> MockLink:
        return MockLink(
            name=name,
            inertial=MockInertial(mass=mass, origin=MockOrigin(x=x, y=y, z=z)),
        )

    def test_far_com_single_support_point_is_not_stable(
        self, validator: PhysicsValidator
    ) -> None:
        """FC-020: one support point must not bless a COM 100 m away."""
        links = [
            self._grounded_link("foot", mass=1.0, x=0.0, y=0.0, z=0.0),
            self._grounded_link("payload", mass=10.0, x=100.0, y=0.0, z=5.0),
        ]

        result = validator.check_static_stability(_as_links(links))

        assert not result.is_stable
        assert result.margin_to_edge < 0
        assert result.tipping_angle_deg == pytest.approx(0.0)

    def test_far_com_two_support_points_is_not_stable(
        self, validator: PhysicsValidator
    ) -> None:
        """FC-020: two support points form a segment, not a half-plane."""
        links = [
            self._grounded_link("foot_l", mass=1.0, x=0.0, y=0.0, z=0.0),
            self._grounded_link("foot_r", mass=1.0, x=1.0, y=0.0, z=0.0),
            self._grounded_link("payload", mass=10.0, x=100.0, y=0.0, z=5.0),
        ]

        result = validator.check_static_stability(_as_links(links))

        assert not result.is_stable
        assert result.margin_to_edge < 0

    def test_com_on_two_point_segment_is_stable(
        self, validator: PhysicsValidator
    ) -> None:
        """COM projected onto the support segment is stable with zero margin."""
        links = [
            self._grounded_link("foot_l", mass=1.0, x=0.0, y=0.0, z=0.0),
            self._grounded_link("foot_r", mass=1.0, x=2.0, y=0.0, z=0.0),
            self._grounded_link("payload", mass=10.0, x=1.0, y=0.0, z=5.0),
        ]

        result = validator.check_static_stability(_as_links(links))

        assert result.is_stable
        assert result.margin_to_edge == pytest.approx(0.0, abs=1e-9)

    def test_collinear_support_points_far_com_is_not_stable(
        self, validator: PhysicsValidator
    ) -> None:
        """FC-020: collinear supports degrade to a segment, never a crash."""
        links = [
            self._grounded_link("f0", mass=1.0, x=0.0, y=0.0, z=0.0),
            self._grounded_link("f1", mass=1.0, x=1.0, y=0.0, z=0.0),
            self._grounded_link("f2", mass=1.0, x=2.0, y=0.0, z=0.0),
            self._grounded_link("payload", mass=10.0, x=100.0, y=0.0, z=5.0),
        ]

        result = validator.check_static_stability(_as_links(links))

        assert not result.is_stable
        # COM x = (0 + 1 + 2 + 1000) / 13; margin is minus its overshoot.
        expected_margin = -(1003.0 / 13.0 - 2.0)
        assert result.margin_to_edge == pytest.approx(expected_margin, rel=1e-9)

    def test_nonfinite_mass_fails_with_typed_error(
        self, validator: PhysicsValidator
    ) -> None:
        """FC-020: NaN mass surfaces as ValueError, not a NaN COM verdict."""
        link = self._grounded_link("base", mass=float("nan"), x=0.0, y=0.0, z=0.0)

        with pytest.raises(ValueError, match="finite"):
            validator.check_static_stability(_as_links([link]))

    def test_negative_mass_fails_with_typed_error(
        self, validator: PhysicsValidator
    ) -> None:
        """Negative mass is out of range, never a silently unstable verdict."""
        link = self._grounded_link("base", mass=-1.0, x=0.0, y=0.0, z=0.0)

        with pytest.raises(ValueError, match="non-negative"):
            validator.check_static_stability(_as_links([link]))

    @pytest.mark.parametrize("total_mass", [-1.0, 0.0, np.bool_(True)])
    def test_invalid_total_mass_fails_with_typed_error(
        self, validator: PhysicsValidator, total_mass: object
    ) -> None:
        """Non-positive or bool total mass is rejected by _evaluate_stability."""
        with pytest.raises(ValueError):
            validator._evaluate_stability(
                np.array([0.0, 0.0, 1.0]),
                total_mass=cast(Any, total_mass),
                support_points=[(0.0, 0.0)],
            )

    @pytest.mark.parametrize("mass", [True, float("inf"), float("-inf"), "1.0", None])
    def test_invalid_mass_fails_with_typed_error(
        self, validator: PhysicsValidator, mass: object
    ) -> None:
        """Bool/non-numeric/non-finite mass is rejected, never coerced."""
        link = self._grounded_link("base", mass=cast(Any, mass), x=0.0, y=0.0, z=0.0)

        with pytest.raises(ValueError, match="finite"):
            validator.check_static_stability(_as_links([link]))

    @pytest.mark.parametrize("x", [True, float("nan"), float("inf"), "0.0", None])
    def test_invalid_origin_coordinate_fails_with_typed_error(
        self, validator: PhysicsValidator, x: object
    ) -> None:
        """Bool/non-numeric/non-finite origin coordinates are rejected."""
        link = self._grounded_link("base", mass=1.0, x=cast(Any, x), y=0.0, z=0.0)

        with pytest.raises(ValueError, match="finite"):
            validator.check_static_stability(_as_links([link]))

    @pytest.mark.parametrize(
        "com", [[True, 0.0, 0.0], ["0.0", 0.0, 0.0], [0.0, 0.0, float("nan")]]
    )
    def test_invalid_com_fails_with_typed_error(
        self, validator: PhysicsValidator, com: object
    ) -> None:
        """Bool/string/NaN COM components are rejected by _evaluate_stability."""
        with pytest.raises(ValueError, match="finite"):
            validator._evaluate_stability(
                cast(Any, com), total_mass=1.0, support_points=[(0.0, 0.0)]
            )

    def test_ndarray_support_points_are_accepted(
        self, validator: PhysicsValidator
    ) -> None:
        """Support points may arrive as an ndarray, not only a list."""
        is_stable, margin, _, _ = validator._evaluate_stability(
            np.array([1.0, 0.5, 1.0]),
            total_mass=1.0,
            support_points=cast(Any, np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 2.0]])),
        )

        assert is_stable
        assert margin > 0

    def test_bool_support_point_fails_with_typed_error(
        self, validator: PhysicsValidator
    ) -> None:
        """Bool support coordinates are rejected, never coerced to 1.0."""
        with pytest.raises(ValueError, match="finite"):
            validator._evaluate_stability(
                np.array([0.0, 0.0, 1.0]),
                total_mass=1.0,
                support_points=cast(Any, [(True, 0.0)]),
            )

    def test_degenerate_tolerance_scales_with_support_extent(
        self, validator: PhysicsValidator
    ) -> None:
        """A 1e-6 offset on a 1e9-wide segment is rounding noise, not tipping."""
        is_stable, margin, _, _ = validator._evaluate_stability(
            np.array([0.0, 1e-6, 1.0]),
            total_mass=1.0,
            support_points=[(-5e8, 0.0), (5e8, 0.0)],
        )

        assert is_stable
        assert margin == pytest.approx(0.0)

    def test_degenerate_tolerance_rejects_offset_at_unit_scale(
        self, validator: PhysicsValidator
    ) -> None:
        """The same 1e-6 offset on a unit segment is a real tipping offset."""
        is_stable, margin, _, _ = validator._evaluate_stability(
            np.array([0.0, 1e-6, 1.0]),
            total_mass=1.0,
            support_points=[(-1.0, 0.0), (1.0, 0.0)],
        )

        assert not is_stable
        assert margin == pytest.approx(-1e-6, rel=1e-9)

    @pytest.mark.parametrize(
        ("support_x", "offset"),
        [(1e9, 1e-3), (1e14, 50.0)],
    )
    def test_degenerate_tolerance_is_translation_invariant(
        self, validator: PhysicsValidator, support_x: float, offset: float
    ) -> None:
        """Slack must not grow with distance from the world origin."""
        is_stable, margin, _, _ = validator._evaluate_stability(
            np.array([support_x, offset, 1.0]),
            total_mass=1.0,
            support_points=[(support_x, 0.0)],
        )

        assert not is_stable
        assert margin == pytest.approx(-offset, rel=1e-9)

    def test_hull_edge_margin_is_not_negative_zero(
        self, validator: PhysicsValidator
    ) -> None:
        """A COM exactly on a hull edge reports +0.0, never -0.0."""
        _, margin, _, _ = validator._evaluate_stability(
            np.array([2.0, 1.0, 1.0]),
            total_mass=1.0,
            support_points=[(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)],
        )

        assert margin == 0.0
        assert math.copysign(1.0, margin) == 1.0

    def test_offset_com(self, validator: PhysicsValidator) -> None:
        """Test COM calculation with offset links."""
        link1 = MockLink(
            name="link1",
            inertial=MockInertial(
                mass=1.0,
                origin=MockOrigin(x=1.0, y=0.0, z=0.0),
            ),
        )
        link2 = MockLink(
            name="link2",
            inertial=MockInertial(
                mass=1.0,
                origin=MockOrigin(x=-1.0, y=0.0, z=0.0),
            ),
        )

        result = validator.check_static_stability(_as_links([link1, link2]))

        # COM should be at origin (average of +1 and -1)
        assert result.center_of_mass == pytest.approx((0.0, 0.0, 0.0), abs=0.01)


class TestCollisionCheck:
    """Tests for collision geometry validation."""

    @pytest.fixture
    def validator(self) -> PhysicsValidator:
        return PhysicsValidator()

    def test_no_collision(self, validator: PhysicsValidator) -> None:
        """Test links without collision geometry."""
        link = MockLink(name="link1")
        link.collision = None
        result = validator.check_collision_geometry(_as_links([link]))

        assert not result.has_self_intersection

    def test_separated_collisions(self, validator: PhysicsValidator) -> None:
        """Test well-separated collision geometries."""
        link1 = MockLink(
            name="link1",
            collision=MockCollision(
                geometry=MockGeometry(radius=0.1),
                origin=MockOrigin(x=0.0),
            ),
        )
        link2 = MockLink(
            name="link2",
            collision=MockCollision(
                geometry=MockGeometry(radius=0.1),
                origin=MockOrigin(x=1.0),  # 1m away
            ),
        )

        result = validator.check_collision_geometry(_as_links([link1, link2]))

        assert not result.has_self_intersection
        assert result.min_separation > 0

    def test_intersecting_collisions(self, validator: PhysicsValidator) -> None:
        """Test overlapping collision geometries."""
        link1 = MockLink(
            name="link1",
            collision=MockCollision(
                geometry=MockGeometry(radius=0.5),
                origin=MockOrigin(x=0.0),
            ),
        )
        link2 = MockLink(
            name="link2",
            collision=MockCollision(
                geometry=MockGeometry(radius=0.5),
                origin=MockOrigin(x=0.5),  # Overlaps
            ),
        )

        result = validator.check_collision_geometry(_as_links([link1, link2]))

        assert result.has_self_intersection
        assert ("link1", "link2") in result.penetration_pairs


class TestCompletePhysicsValidation:
    """Tests for complete physics validation."""

    @pytest.fixture
    def validator(self) -> PhysicsValidator:
        return PhysicsValidator()

    def test_valid_model(self, validator: PhysicsValidator) -> None:
        """Test validation of valid model."""
        link = MockLink(
            name="base",
            inertial=MockInertial(mass=1.0),
            collision=MockCollision(),
        )

        result = validator.validate_physics(_as_links([link]))

        assert result.is_valid
        assert result.total_mass == 1.0

    def test_skip_stability_check(self, validator: PhysicsValidator) -> None:
        """Test skipping stability check."""
        link = MockLink(name="base")

        result = validator.validate_physics(
            _as_links([link]),
            check_stability=False,
        )

        assert result.stability is None

    def test_skip_collision_check(self, validator: PhysicsValidator) -> None:
        """Test skipping collision check."""
        link = MockLink(name="base")

        result = validator.validate_physics(
            _as_links([link]),
            check_collisions=False,
        )

        assert result.collision is None
