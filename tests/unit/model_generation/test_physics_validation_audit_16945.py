"""PhysicsValidator fail-closed regressions (band2-upstreamdrift-20261219-3007)."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from src.shared.python.model_generation.core.physics_validation import PhysicsValidator
from src.shared.python.model_generation.tests.test_physics_validation import (
    MockCollision,
    MockGeometry,
    MockInertial,
    MockLink,
    MockOrigin,
)

pytestmark = pytest.mark.unit
V = PhysicsValidator()


@dataclass
class _Full:
    mass: float = 1.0
    origin: MockOrigin = field(default_factory=MockOrigin)
    ixx: float = 1.0
    iyy: float = 1.0
    izz: float = 1.0
    ixy: float = 0.0
    ixz: float = 0.0
    iyz: float = 0.0


@dataclass
class _Box:
    size: Any


def _at(mass: float, x: float) -> MockInertial:
    return MockInertial(mass=mass, origin=MockOrigin(x=x))


def _links(*inertials: Any) -> Any:
    return [MockLink(f"l{i}", inertial=x) for i, x in enumerate(inertials)]


def test_partial_tensor_attributes_fail_closed() -> None:
    partial = MockInertial()
    partial.ixx, partial.izz = 0.05, float("nan")  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="iyy must be a finite number"):
        V.validate_physics(_links(partial), check_stability=False)


@pytest.mark.parametrize("axis", ["x", "y", "z"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), None, True])
def test_collision_origin_non_finite_raises(axis: str, bad: object) -> None:
    origin = MockOrigin()
    setattr(origin, axis, bad)
    links: Any = [
        MockLink("a", collision=MockCollision(origin=origin)),
        MockLink("b", collision=MockCollision()),
    ]
    with pytest.raises(ValueError, match="collision origin"):
        V.check_collision_geometry(links)


@pytest.mark.parametrize(
    "geom", [MockGeometry(radius=float("nan")), _Box((0.1, math.inf)), _Box(())]
)
def test_collision_extent_non_finite_raises(geom: Any) -> None:
    links: Any = [MockLink("a", collision=MockCollision(geometry=geom))]
    with pytest.raises(ValueError, match="collision"):
        V.check_collision_geometry(links)


def test_com_opposite_huge_moments_stay_finite() -> None:
    result = V.validate_physics(_links(_at(1e200, 1e200), _at(1e200, -1e200)))
    assert result.center_of_mass == (0.0, 0.0, 0.0)
    assert result.total_mass == 2e200
    assert result.stability is not None
    assert result.stability.center_of_mass == (0.0, 0.0, 0.0)


def test_total_mass_overflow_fails_closed() -> None:
    with pytest.raises(ValueError, match="total mass"):
        V.validate_physics(_links(_at(1e308, 0.0), _at(1e308, 0.0)))


def test_triangle_check_does_not_overflow() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = V.validate_inertia_tensor(_Full(ixx=1e308, iyy=1e308, izz=1.7e308))  # type: ignore[arg-type]
    assert result.satisfies_triangle_inequality


def test_overflowing_eigenvalue_fails_closed() -> None:
    inertia = _Full(ixx=1.5e308, iyy=1.5e308, izz=1.5e308, ixy=1.0e308)
    result = V.validate_inertia_tensor(inertia)  # type: ignore[arg-type]
    assert not result.is_valid
    assert result.eigenvalues is None and result.condition_number is None
    assert any("non-finite" in err for err in result.errors)


def test_negative_zero_mass_is_normalized() -> None:
    mass, _ = V._inertial_mass_and_position(MockInertial(mass=-0.0))
    assert mass == 0.0 and math.copysign(1.0, mass) == 1.0


def test_massless_link_with_inertia_is_invalid() -> None:
    result = V.validate_physics(_links(MockInertial(), _Full(mass=0.0)))
    assert not result.is_valid
    assert any("l1 is massless" in err for err in result.errors)


@pytest.mark.parametrize("zero", [0.0, -0.0])
def test_massless_link_with_zero_inertia_is_valid(zero: float) -> None:
    dummy = _Full(mass=zero, ixx=0.0, iyy=0.0, izz=-0.0)
    result = V.validate_physics(_links(MockInertial(), dummy), check_stability=False)
    assert result.is_valid, result.errors
    assert "l1" not in result.inertia_results


def test_single_eigendecomposition(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbidden(*_a: object) -> None:
        raise AssertionError("eigvalsh must not be called")

    monkeypatch.setattr(np.linalg, "eigvalsh", _forbidden)
    result = V.validate_inertia_tensor(_Full())  # type: ignore[arg-type]
    assert result.eigenvalues == (1.0, 1.0, 1.0)
    assert result.condition_number == 1.0


def test_small_inertia_warning_uses_principal_moment() -> None:
    # Diagonal entries are all 1, but lambda_1 = 1e-10.
    result = V.validate_inertia_tensor(_Full(ixy=1.0 - 1e-10))  # type: ignore[arg-type]
    assert any("Very small inertia" in w for w in result.warnings)


@pytest.mark.parametrize(
    "bad",
    [10**400, -(10**400), np.bool_(True), True],
    ids=["big_int", "neg_big_int", "np_bool", "bool"],
)
def test_require_finite_number_rejects_overflow_and_bools(bad: object) -> None:
    with pytest.raises(ValueError, match="x must be a finite number"):
        PhysicsValidator._require_finite_number(bad, "x")


def test_require_finite_vector_rejects_cyclic_container() -> None:
    cyclic: list[object] = []
    cyclic.append(cyclic)
    with pytest.raises((TypeError, ValueError)):
        PhysicsValidator._require_finite_vector(cyclic, "v")


def test_validate_physics_accepts_generator() -> None:
    links = _links(_at(1.0, 1.0), _at(1.0, 3.0))
    result = V.validate_physics(link for link in links)
    assert result.total_mass == 2.0
    assert result.center_of_mass == (2.0, 0.0, 0.0)
    assert result.stability is not None
    assert result.stability.center_of_mass == result.center_of_mass


# --- 03:13Z exact-head REQUEST_CHANGES (B1-B4) regressions ---


@pytest.mark.parametrize("bad", ["ab", b"ab", {"a": 1}, 5])
def test_wrong_type_links_fail_closed(bad: object) -> None:
    with pytest.raises(ValueError, match="links must"):
        V.validate_physics(
            cast(Any, bad), check_stability=False, check_collisions=False
        )
    with pytest.raises(ValueError, match="links must"):
        V.check_static_stability(cast(Any, bad))
    with pytest.raises(ValueError, match="links must"):
        V.check_collision_geometry(cast(Any, bad))


def test_model_with_none_links_fails_closed() -> None:
    with pytest.raises(ValueError, match="links must"):
        V.validate_physics(cast(Any, SimpleNamespace(links=None)))


@pytest.mark.parametrize("names", ["base", b"base", {"base": 1}, 5, [1], [None]])
def test_wrong_type_support_names_fail_closed(names: object) -> None:
    links = [SimpleNamespace(name="base", inertial=MockInertial())]
    with pytest.raises(ValueError, match="support_link_names must"):
        V.check_static_stability(cast(Any, links), cast(Any, names))


@pytest.mark.parametrize(
    "gravity", ["down", [0.0, 0.0], [0.0, 0.0, math.nan], [0.0, 0.0, True]]
)
def test_bad_gravity_fails_closed(gravity: object) -> None:
    with pytest.raises(ValueError, match="gravity"):
        PhysicsValidator(gravity=cast(Any, gravity))


@pytest.mark.parametrize("scale", [1e-12, 1e-6, 1.0, 1e12])
def test_lower_triangle_asymmetry_rejected(scale: float) -> None:
    inertia = SimpleNamespace(
        ixx=1.0 * scale,
        iyy=1.5 * scale,
        izz=2.0 * scale,
        ixy=0.0,
        ixz=0.0,
        iyz=0.0,
        iyx=1.0 * scale,
    )
    result = V.validate_inertia_tensor(cast(Any, inertia))
    assert not result.is_symmetric
    assert not result.is_valid


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
def test_nearly_symmetric_lower_triangle_accepted(scale: float) -> None:
    inertia = SimpleNamespace(
        ixx=1.0 * scale,
        iyy=1.5 * scale,
        izz=2.0 * scale,
        ixy=0.1 * scale,
        ixz=0.0,
        iyz=0.0,
        iyx=0.1 * scale * (1.0 + 1e-12),
    )
    result = V.validate_inertia_tensor(cast(Any, inertia))
    assert result.is_symmetric
    assert result.is_valid


def _collision_link(name: str, geom: Any, x: float = 0.0) -> Any:
    return SimpleNamespace(
        name=name,
        collision=SimpleNamespace(geometry=geom, origin=MockOrigin(x=x)),
    )


@pytest.mark.parametrize(
    "geom",
    [SimpleNamespace(radius=-10.0), _Box((-5.0, -5.0, -5.0)), _Box((0.1, -0.2, 0.1))],
)
def test_negative_collision_extent_fails_closed(geom: Any) -> None:
    links = [
        _collision_link("a", geom),
        _collision_link("b", SimpleNamespace(radius=0.1)),
    ]
    with pytest.raises(ValueError, match="non-negative"):
        V.check_collision_geometry(cast(Any, links))


def test_collision_separation_overflow_fails_closed() -> None:
    links = [
        _collision_link("a", SimpleNamespace(radius=0.1), x=-1e308),
        _collision_link("b", SimpleNamespace(radius=0.1), x=1e308),
    ]
    with pytest.raises(ValueError, match="overflow|non-finite"):
        V.check_collision_geometry(cast(Any, links))


def test_degenerate_stability_huge_coordinates() -> None:
    # Overflow previously made segment_length=inf, so slack=inf blessed
    # every COM. Scaled, an offset beyond rtol*extent (1e190 > 2e188)
    # is unstable, an on-segment COM is stable, and distances stay exact.
    points = np.array([[-1e200, 0.0], [1e200, 0.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        is_stable, margin = V._degenerate_stability(np.array([0.0, 1e190]), points)
        on_segment, _ = V._degenerate_stability(np.array([0.0, 0.0]), points)
        dist = V._distance_to_polygon_edge(
            np.array([0.0, 1e100]), [(-1e200, 0.0), (1e200, 0.0)]
        )
    assert not is_stable
    assert margin == pytest.approx(-1e190, rel=1e-12)
    assert on_segment
    assert dist == pytest.approx(1e100, rel=1e-12)


def test_huge_moments_no_runtime_warnings() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = V.validate_physics(_links(_at(1e200, 1e200), _at(1e200, -1e200)))
    assert result.center_of_mass == (0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    "inertial",
    [
        SimpleNamespace(mass=1.0, origin=MockOrigin(), iyx=math.nan),
        SimpleNamespace(mass=0.0, origin=MockOrigin(), iyx=1.0),
        SimpleNamespace(mass=1.0, origin=MockOrigin(), izx=math.inf),
        SimpleNamespace(mass=0.0, origin=MockOrigin(), izy=-1.0),
    ],
)
def test_lower_triangle_only_inertial_fails_closed(inertial: Any) -> None:
    # A lone lower-triangle attribute is still a tensor attribute: all six
    # upper components must then be validated instead of skipping the link.
    with pytest.raises(ValueError, match="finite number"):
        V.validate_physics(
            cast(Any, [MockLink("ghost", inertial=inertial)]),
            check_stability=False,
            check_collisions=False,
        )
