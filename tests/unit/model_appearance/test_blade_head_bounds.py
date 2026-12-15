"""Iron/wedge geometric parameter bounds (epic #16387, WP-3)."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import pytest

from src.shared.python.contracts import PreconditionError
from src.shared.python.model_appearance.blade_head_bounds import (
    BladeFamily,
    BladeHeadParameters,
    ParameterBounds,
    nominal_blade_head,
    parameter_bounds,
    validate_blade_head,
)

pytestmark = pytest.mark.unit

PARAMETER_NAMES = ("head_mass_g", "loft_deg", "lie_deg", "sole_width_mm")


def _nominal_values(family: BladeFamily) -> dict[str, float]:
    head = nominal_blade_head(family)
    return {name: getattr(head, name) for name in PARAMETER_NAMES}


def test_parameter_bounds_contains_is_inclusive() -> None:
    bounds = ParameterBounds(1.0, 2.0, "mm")
    assert bounds.contains(1.0)
    assert bounds.contains(1.5)
    assert bounds.contains(2.0)
    assert not bounds.contains(0.999)
    assert not bounds.contains(2.001)


def test_parameter_bounds_rejects_inverted_range() -> None:
    with pytest.raises(PreconditionError, match="minimum"):
        ParameterBounds(2.0, 1.0, "mm")


@pytest.mark.parametrize("limit", [math.nan, math.inf, -math.inf])
def test_parameter_bounds_rejects_non_finite_limit(limit: float) -> None:
    with pytest.raises(PreconditionError, match="maximum"):
        ParameterBounds(1.0, limit, "mm")


def test_parameter_bounds_rejects_empty_unit() -> None:
    with pytest.raises(PreconditionError, match="unit"):
        ParameterBounds(1.0, 2.0, "")


def test_parameter_bounds_requires_a_blade_family() -> None:
    with pytest.raises(PreconditionError, match="family"):
        parameter_bounds("iron")  # type: ignore[arg-type]


@pytest.mark.parametrize("family", list(BladeFamily))
def test_parameter_bounds_exposes_every_parameter(family: BladeFamily) -> None:
    assert tuple(parameter_bounds(family)) == PARAMETER_NAMES


@pytest.mark.parametrize("family", list(BladeFamily))
def test_nominal_blade_head_is_valid(family: BladeFamily) -> None:
    head = nominal_blade_head(family)
    assert head.family is family
    for name in PARAMETER_NAMES:
        assert parameter_bounds(family)[name].contains(getattr(head, name))


@pytest.mark.parametrize("family", list(BladeFamily))
@pytest.mark.parametrize("name", PARAMETER_NAMES)
@pytest.mark.parametrize("edge", ["minimum", "maximum"])
def test_boundary_values_are_accepted(
    family: BladeFamily, name: str, edge: str
) -> None:
    bounds = parameter_bounds(family)[name]
    values = _nominal_values(family)
    values[name] = getattr(bounds, edge)
    head = validate_blade_head(family, **values)
    assert getattr(head, name) == getattr(bounds, edge)


@pytest.mark.parametrize("family", list(BladeFamily))
@pytest.mark.parametrize("name", PARAMETER_NAMES)
@pytest.mark.parametrize("side", ["below", "above"])
def test_out_of_bounds_parameter_is_rejected(
    family: BladeFamily, name: str, side: str
) -> None:
    bounds = parameter_bounds(family)[name]
    values = _nominal_values(family)
    values[name] = bounds.minimum - 1.0 if side == "below" else bounds.maximum + 1.0
    with pytest.raises(PreconditionError, match=name):
        validate_blade_head(family, **values)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_parameter_is_rejected(value: float) -> None:
    values = _nominal_values(BladeFamily.IRON)
    values["sole_width_mm"] = value
    with pytest.raises(PreconditionError, match="sole_width_mm"):
        validate_blade_head(BladeFamily.IRON, **values)


def test_direct_construction_enforces_the_same_bounds() -> None:
    with pytest.raises(PreconditionError, match="head_mass_g"):
        BladeHeadParameters(
            family=BladeFamily.IRON,
            head_mass_g=0.0,
            loft_deg=34.0,
            lie_deg=62.5,
            sole_width_mm=21.0,
        )


def test_bounds_are_family_specific() -> None:
    # 28 mm is a wedge sole width, not an iron sole width.
    with pytest.raises(PreconditionError, match="sole_width_mm"):
        validate_blade_head(
            BladeFamily.IRON,
            head_mass_g=250.0,
            loft_deg=34.0,
            lie_deg=62.5,
            sole_width_mm=28.0,
        )
    wedge = validate_blade_head(
        BladeFamily.WEDGE,
        head_mass_g=300.0,
        loft_deg=56.0,
        lie_deg=64.0,
        sole_width_mm=28.0,
    )
    assert wedge.sole_width_mm == 28.0


def test_validate_returns_the_validated_values_unchanged() -> None:
    head = validate_blade_head(
        BladeFamily.IRON,
        head_mass_g=250.0,
        loft_deg=34.0,
        lie_deg=62.5,
        sole_width_mm=21.0,
    )
    assert (
        head.head_mass_g,
        head.loft_deg,
        head.lie_deg,
        head.sole_width_mm,
    ) == (250.0, 34.0, 62.5, 21.0)


def test_parameters_are_immutable() -> None:
    head = nominal_blade_head(BladeFamily.IRON)
    with pytest.raises(FrozenInstanceError):
        head.loft_deg = 35.0  # type: ignore[misc]


def test_nominal_blade_head_requires_a_blade_family() -> None:
    with pytest.raises(PreconditionError, match="family"):
        nominal_blade_head("iron")  # type: ignore[arg-type]


def test_validate_blade_head_requires_a_blade_family() -> None:
    values = _nominal_values(BladeFamily.IRON)
    with pytest.raises(PreconditionError, match="family"):
        validate_blade_head("iron", **values)  # type: ignore[arg-type]


@pytest.mark.parametrize("unit", [" ", "\t", None, 3])
def test_parameter_bounds_rejects_blank_or_non_string_unit(unit: object) -> None:
    with pytest.raises(PreconditionError, match="unit"):
        ParameterBounds(1.0, 2.0, unit)  # type: ignore[arg-type]


def test_parameter_bounds_rejects_equal_limits() -> None:
    with pytest.raises(PreconditionError, match="minimum"):
        ParameterBounds(1.0, 1.0, "mm")


def test_parameter_bounds_contains_rejects_nan() -> None:
    assert not ParameterBounds(1.0, 2.0, "mm").contains(math.nan)


@pytest.mark.parametrize("family", list(BladeFamily))
def test_bounds_registry_is_read_only(family: BladeFamily) -> None:
    bounds = parameter_bounds(family)
    with pytest.raises(TypeError):
        bounds["head_mass_g"] = ParameterBounds(0.0, 1.0, "g")  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        bounds["head_mass_g"].minimum = 0.0  # type: ignore[misc]


def test_parameter_values_round_trip_through_validation() -> None:
    nominal = nominal_blade_head(BladeFamily.WEDGE)
    rebuilt = validate_blade_head(BladeFamily.WEDGE, **nominal.parameter_values())
    assert rebuilt == nominal


def test_iron_and_wedge_envelopes_do_not_share_head_mass() -> None:
    iron = parameter_bounds(BladeFamily.IRON)["head_mass_g"]
    wedge = parameter_bounds(BladeFamily.WEDGE)["head_mass_g"]
    assert iron.maximum < wedge.minimum
