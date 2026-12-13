"""Inclusive geometric parameter bounds for iron and wedge clubheads.

Part of the brand-free clubhead asset pipeline (epic #16387, WP-3: modern
pro-line irons and wedges).  The bounds are the acceptance envelope an
iron/wedge design must satisfy before its mesh is staged under
``assets/club_heads``.

Reference values that anchor the envelope:

* head mass, loft and lie: the pro-line set in the club library
  (irons 240-255 g, 21-41 deg, 59.5-64 deg; wedges 290-305 g, 46-60 deg,
  64 deg).
* sole width: the published spans documented with the parametric head
  profiles (irons 18-24 mm, wedges 26-32 mm).

The envelope is inclusive at both ends.  A value outside it is a design
error, not a clamp: callers must fix the parameter, never saturate it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

from src.shared.python.contracts import ensure, require, require_finite


class BladeFamily(str, Enum):
    """Club family sharing a blade-style head."""

    IRON = "iron"
    WEDGE = "wedge"


@dataclass(frozen=True)
class ParameterBounds:
    """Inclusive ``[minimum, maximum]`` design envelope for one parameter."""

    minimum: float
    maximum: float
    unit: str

    def __post_init__(self) -> None:
        require_finite(self.minimum, "minimum")
        require_finite(self.maximum, "maximum")
        require(
            self.minimum < self.maximum,
            "minimum must be below maximum",
            self.minimum,
        )
        require(
            isinstance(self.unit, str) and self.unit.strip() != "",
            "unit must be a non-empty string",
            self.unit,
        )

    def contains(self, value: float) -> bool:
        """Return whether *value* lies inside the inclusive envelope."""
        return self.minimum <= value <= self.maximum


_PARAMETER_BOUNDS: Mapping[BladeFamily, Mapping[str, ParameterBounds]] = (
    MappingProxyType(
        {
            BladeFamily.IRON: MappingProxyType(
                {
                    "head_mass_g": ParameterBounds(235.0, 265.0, "g"),
                    "loft_deg": ParameterBounds(18.0, 44.0, "deg"),
                    "lie_deg": ParameterBounds(57.0, 66.0, "deg"),
                    "sole_width_mm": ParameterBounds(18.0, 24.0, "mm"),
                }
            ),
            BladeFamily.WEDGE: MappingProxyType(
                {
                    "head_mass_g": ParameterBounds(285.0, 315.0, "g"),
                    "loft_deg": ParameterBounds(44.0, 62.0, "deg"),
                    "lie_deg": ParameterBounds(60.0, 68.0, "deg"),
                    "sole_width_mm": ParameterBounds(26.0, 32.0, "mm"),
                }
            ),
        }
    )
)


def _require_family(family: BladeFamily) -> None:
    require(isinstance(family, BladeFamily), "family must be a BladeFamily", family)


def parameter_bounds(family: BladeFamily) -> Mapping[str, ParameterBounds]:
    """Return the inclusive bounds for every parameter of *family*."""
    _require_family(family)
    return _PARAMETER_BOUNDS[family]


@dataclass(frozen=True)
class BladeHeadParameters:
    """Design parameters of one iron or wedge head, validated on creation."""

    family: BladeFamily
    head_mass_g: float
    loft_deg: float
    lie_deg: float
    sole_width_mm: float

    def __post_init__(self) -> None:
        _require_family(self.family)
        bounds = _PARAMETER_BOUNDS[self.family]
        for name, value in self.parameter_values().items():
            require_finite(value, name)
            envelope = bounds[name]
            require(
                envelope.contains(value),
                f"{name}={value!r} outside {self.family.value} bounds "
                f"[{envelope.minimum}, {envelope.maximum}] {envelope.unit}",
                value,
            )

    def parameter_values(self) -> dict[str, float]:
        """Return the numeric parameters keyed by their bounds name."""
        return {
            "head_mass_g": self.head_mass_g,
            "loft_deg": self.loft_deg,
            "lie_deg": self.lie_deg,
            "sole_width_mm": self.sole_width_mm,
        }


def nominal_blade_head(family: BladeFamily) -> BladeHeadParameters:
    """Return the reference head of *family* (a 7-iron or a sand wedge)."""
    _require_family(family)
    if family is BladeFamily.IRON:
        return BladeHeadParameters(family, 250.0, 34.0, 62.5, 21.0)
    return BladeHeadParameters(family, 300.0, 56.0, 64.0, 29.0)


def validate_blade_head(
    family: BladeFamily,
    *,
    head_mass_g: float,
    loft_deg: float,
    lie_deg: float,
    sole_width_mm: float,
) -> BladeHeadParameters:
    """Build a head parameter set, enforcing the family's design envelope."""
    head = BladeHeadParameters(family, head_mass_g, loft_deg, lie_deg, sole_width_mm)
    ensure(head.family is family, "validated head must keep the requested family")
    for name, value in head.parameter_values().items():
        ensure(
            _PARAMETER_BOUNDS[family][name].contains(value),
            f"post-condition: {name} must be inside its bounds",
            value,
        )
    return head
