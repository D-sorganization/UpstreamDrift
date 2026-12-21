"""Tests for PhysicsValidator input contract (FC-020, pair of Tools#6454)."""

import math
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import pytest
from src.shared.python.model_generation.core._support_geometry import (
    degenerate_stability,
    distance_to_polygon_edge,
    point_in_polygon,
)
from src.shared.python.model_generation.core.physics_validation import PhysicsValidator
from src.shared.python.model_generation.core.types import Inertia, Link
from src.shared.python.model_generation.tests.test_physics_validation import (
    MockInertia,
    MockInertial,
    MockLink,
    MockOrigin,
)

pytestmark = pytest.mark.unit

_INERTIA_COMPONENTS = ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
_BAD_SCALARS = [
    True,
    float("nan"),
    float("inf"),
    float("-inf"),
    "1.0",
    None,
]


def _as_inertia(mock: MockInertia) -> Inertia:
    """The validator reads inertia fields; the mock supplies those fields."""
    return cast(Inertia, mock)


def _as_links(mocks: list[MockLink]) -> list[Link]:
    """Stability and COM checks read link fields the mocks supply."""
    return cast(list[Link], mocks)


class TestInertiaInputContract:
    """FC-020: inertia/mass inputs fail with typed errors, never crash or pass."""

    @pytest.fixture
    def validator(self) -> PhysicsValidator:
        return PhysicsValidator()

    @pytest.mark.parametrize("component", _INERTIA_COMPONENTS)
    @pytest.mark.parametrize("value", _BAD_SCALARS)
    def test_invalid_inertia_component_raises_value_error(
        self, validator: PhysicsValidator, component: str, value: object
    ) -> None:
        """Bool/NaN/inf/non-numeric tensor entries raise ValueError."""
        inertia = MockInertia(**{component: cast(Any, value)})

        with pytest.raises(ValueError, match=f"{component} must be a finite number"):
            validator.validate_inertia_tensor(_as_inertia(inertia))

    def test_numpy_scalar_components_are_accepted(
        self, validator: PhysicsValidator
    ) -> None:
        """NumPy scalars are numbers, not a wrong type."""
        inertia = MockInertia(
            ixx=cast(Any, np.float32(1.0)),
            iyy=cast(Any, np.float64(1.0)),
            izz=cast(Any, np.int64(1)),
        )

        assert validator.validate_inertia_tensor(_as_inertia(inertia)).is_valid

    @pytest.mark.parametrize("scale", [1e-12, 1e-6, 1.0, 1e6, 1e12])
    def test_verdict_is_scale_invariant(
        self, validator: PhysicsValidator, scale: float
    ) -> None:
        """Validity of a tensor does not depend on its units (relative tol)."""
        valid = MockInertia(ixx=1.0 * scale, iyy=1.5 * scale, izz=2.0 * scale)
        # Exactly on the triangle-inequality boundary: Ixx + Iyy == Izz.
        boundary = MockInertia(ixx=1.0 * scale, iyy=1.0 * scale, izz=2.0 * scale)
        violated = MockInertia(ixx=1.0 * scale, iyy=1.0 * scale, izz=2.1 * scale)

        assert validator.validate_inertia_tensor(_as_inertia(valid)).is_valid
        assert validator.validate_inertia_tensor(_as_inertia(boundary)).is_valid
        assert not validator.validate_inertia_tensor(_as_inertia(violated)).is_valid

    def test_infinite_inertia_fails_validate_physics_with_typed_error(
        self, validator: PhysicsValidator
    ) -> None:
        """An infinite inertia surfaces as ValueError from the whole check."""

        @dataclass
        class TensorInertial(MockInertia):
            origin: MockOrigin = field(default_factory=MockOrigin)

        link = MockLink(
            name="base", inertial=cast(Any, TensorInertial(ixx=float("inf")))
        )

        with pytest.raises(ValueError, match="ixx must be a finite number"):
            validator.validate_physics(_as_links([link]))

    @pytest.mark.parametrize("mass", _BAD_SCALARS)
    def test_invalid_mass_fails_validate_physics(
        self, validator: PhysicsValidator, mass: object
    ) -> None:
        """NaN/inf/bool/non-numeric mass is rejected, not summed into the COM."""
        link = MockLink(name="base", inertial=MockInertial(mass=cast(Any, mass)))

        with pytest.raises(ValueError, match="mass must be a finite number"):
            validator.validate_physics(
                _as_links([link]), check_stability=False, check_collisions=False
            )

    @pytest.mark.parametrize("mass", [-1.0, -1e-300, float(-np.finfo(float).tiny)])
    def test_negative_mass_is_out_of_range(
        self, validator: PhysicsValidator, mass: float
    ) -> None:
        """Mass below zero is out of range for both entry points."""
        link = MockLink(name="base", inertial=MockInertial(mass=mass))

        with pytest.raises(ValueError, match="mass must be non-negative"):
            validator.validate_physics(
                _as_links([link]), check_stability=False, check_collisions=False
            )
        with pytest.raises(ValueError, match="mass must be non-negative"):
            validator.check_static_stability(_as_links([link]))

    def test_zero_mass_link_is_allowed(self, validator: PhysicsValidator) -> None:
        """Massless frames (mass 0) stay legal; they contribute no weight."""
        links = [
            MockLink(name="frame", inertial=MockInertial(mass=0.0)),
            MockLink(name="base", inertial=MockInertial(mass=2.0)),
        ]

        result = validator.validate_physics(
            _as_links(links), check_stability=False, check_collisions=False
        )

        assert result.total_mass == pytest.approx(2.0, rel=1e-12)
        assert math.isfinite(result.total_mass)


class TestSupportGeometryFailsClosed:
    """Audit 3065 P0s: NaN/bool/inf/wrong-type geometry input never passes."""

    @pytest.mark.parametrize(
        "com",
        [
            [float("nan"), 0.0],
            [float("inf"), 0.0],
            [float("-inf"), 0.0],
            [True, 0.0],
            ["0.0", 0.0],
            [None, 0.0],
            [0.0],
        ],
    )
    @pytest.mark.parametrize(
        "points",
        [np.array([[1.0, 0.0]]), np.array([[0.0, 0.0]])],
    )
    def test_degenerate_stability_rejects_bad_com(
        self, com: object, points: np.ndarray
    ) -> None:
        with pytest.raises(ValueError, match="finite"):
            degenerate_stability(cast(Any, com), points)

    @pytest.mark.parametrize("bad", _BAD_SCALARS)
    def test_degenerate_stability_rejects_bad_support_point(self, bad: object) -> None:
        with pytest.raises(ValueError, match="finite"):
            degenerate_stability(
                np.array([0.0, 0.0]), cast(Any, np.array([[bad, 0.0]], dtype=object))
            )

    @pytest.mark.parametrize("bad", _BAD_SCALARS)
    def test_polygon_helpers_reject_bad_vertex(self, bad: object) -> None:
        bad_poly = [(0.0, 0.0), (2.0, 0.0), (2.0, cast(Any, bad))]
        with pytest.raises(ValueError, match="finite"):
            distance_to_polygon_edge(np.array([1.0, 0.5]), cast(Any, bad_poly))
        with pytest.raises(ValueError, match="finite"):
            point_in_polygon(np.array([0.2, 0.2]), cast(Any, bad_poly))

    @pytest.mark.parametrize("bad", _BAD_SCALARS)
    def test_polygon_helpers_reject_bad_point(self, bad: object) -> None:
        poly = [(0.0, 0.0), (2.0, 0.0), (0.0, 2.0)]
        point = cast(Any, np.array([bad, 0.5], dtype=object))
        with pytest.raises(ValueError, match="finite"):
            distance_to_polygon_edge(point, poly)
        with pytest.raises(ValueError, match="finite"):
            point_in_polygon(point, poly)

    def test_valid_geometry_still_works(self) -> None:
        poly = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
        assert point_in_polygon(np.array([0.2, 0.2]), poly)
        assert not point_in_polygon(np.array([3.0, 3.0]), poly)
        assert distance_to_polygon_edge(np.array([1.0, 0.5]), poly) == pytest.approx(
            0.5
        )
        stable, margin = degenerate_stability(
            np.array([0.5, 0.0]), np.array([[0.0, 0.0], [1.0, 0.0]])
        )
        assert stable and margin == 0.0
