"""Registered bounds of what a study file may hold and how noisy it may be (#17175).

The limits of the paired study are multiples of a noise that its own calibration
files produce, so a wrong entry there could loosen every gate. Two registered rules
prevent that. Neither of them is an option of a command.

- A **plausible range** per scored quantity and kinematic feature, in its registered
  unit. A value outside is refused where it is read. It is a bound on typing and unit
  mistakes, not a rule about outliers: it is fixed before any data exists, and no
  value inside it is ever questioned.
- A **noise ceiling** per scored quantity: the largest admitted standard deviation of
  a null change. It is ``None`` until the owner has a number, and a pre-registration
  with an open ceiling cannot be signed.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Self

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.vocabulary import (
    SCORED_QUANTITIES,
    ContractRecord,
    require_finite,
    require_positive,
)

if TYPE_CHECKING:
    from src.shared.python.prediction_validation.measurement import (
        OutcomeMeasurement,
    )
    from src.shared.python.prediction_validation.preregistration import (
        PreRegistration,
    )
    from src.shared.python.prediction_validation.study_plan import StudyPlan

__all__ = [
    "PlausibleRange",
    "range_problem",
    "require_ceilings",
    "require_plausible",
    "require_ranges",
]

_REMEDY = "correct the entry, or mark the shot excluded with its recorded reason"


@dataclass(frozen=True)
class PlausibleRange(ContractRecord):
    """Lowest and highest value that can be a real one, both admitted."""

    lowest: float
    highest: float

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        self._normalise(
            lowest=require_finite(self.lowest, "lowest"),
            highest=require_finite(self.highest, "highest"),
        )
        if self.lowest >= self.highest:
            raise ContractError(
                f"lowest {self.lowest:g} must be below highest {self.highest:g}"
            )

    def admits(self, value: float) -> bool:
        """Whether ``value`` lies inside."""
        return self.lowest <= value <= self.highest

    @classmethod
    def of(cls, value: object) -> Self:
        """Return a range that is a record already or its document."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise ContractError(f"a range has a lowest and a highest, got {value!r}")
        return cls.from_dict(value)


def _require_names(value: object, names: Iterable[str], label: str) -> Mapping:
    wanted = set(names)
    if not isinstance(value, Mapping) or set(value) != wanted:
        raise ContractError(f"{label} must have exactly the keys {sorted(wanted)}")
    return value


def require_ranges(
    value: object, names: Iterable[str], label: str
) -> Mapping[str, PlausibleRange]:
    """Return a read-only copy of a mapping from exactly ``names`` to ranges."""
    ranges = _require_names(value, names, label)
    return MappingProxyType({n: PlausibleRange.of(ranges[n]) for n in sorted(ranges)})


def require_ceilings(value: object, label: str) -> Mapping[str, float | None]:
    """Return a read-only copy of a mapping from quantities to ceilings.

    ``None`` says that the owner has not decided yet.
    """
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} must map quantities to ceilings, got {value!r}")
    return MappingProxyType(
        {
            name: None
            if number is None
            else require_positive(number, f"{label}[{name!r}]")
            for name, number in sorted(value.items())
        }
    )


def range_problem(
    name: str, value: float, unit: str, allowed: PlausibleRange
) -> str | None:
    """Return why ``value`` cannot be a real one and what to do, or ``None``."""
    if allowed.admits(value):
        return None
    return (
        f"{name} {value:g} {unit} lies outside the registered plausible range "
        f"{allowed.lowest:g} to {allowed.highest:g} {unit}; {_REMEDY}"
    )


def require_plausible(
    plan: StudyPlan,
    preregistration: PreRegistration,
    measurements: Iterable[OutcomeMeasurement],
    kinematics: Mapping[str, Mapping[str, float]],
    source: str = "",
) -> None:
    """Refuse the first value of a study file that lies outside its range.

    Quantities and features that are not registered are for other checks to refuse.
    Warm-up shots are dropped by the plan whatever their values are, and a warm-up
    swing can be a slow one, so they are not judged.

    Args:
        plan: Study plan, which says which shots are warm-up.
        preregistration: The registered ranges and feature units.
        measurements: Records of either split role.
        kinematics: Features by shot id.
        source: File the values were read from, for the refusal.

    Raises:
        ContractError: Naming the shot, the quantity, the value and the range.
    """
    ranges = preregistration.plausible_ranges
    rule = preregistration.kinematic_regression
    where = f"{source}: " if source else ""
    dropped = plan.warm_up_ids
    for item in measurements:
        if item.quantity in ranges and item.shot_id not in dropped:
            unit = SCORED_QUANTITIES[item.quantity]
            allowed = ranges[item.quantity]
            problem = range_problem(item.quantity, item.value, unit, allowed)
            if problem is not None:
                raise ContractError(f"{where}shot {item.shot_id}: {problem}")
    for shot, features in kinematics.items():
        for name in () if shot in dropped else rule.features:
            if name in features:
                unit, allowed = rule.feature_units[name], rule.feature_ranges[name]
                problem = range_problem(name, features[name], unit, allowed)
                if problem is not None:
                    raise ContractError(f"{where}shot {shot}: {problem}")
