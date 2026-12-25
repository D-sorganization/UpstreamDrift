"""Registered bounds of what a study file may hold and how noisy it may be (#17175).

The limits of the paired study are multiples of a noise that its own calibration
files produce, so a wrong entry there could loosen every gate. Two registered rules
bound that noise. They do not prevent every such mistake: a wrong value inside its range
that leaves the noise below the ceiling still loosens the limits, by no more than the
ceiling admits. Neither rule is an option of a command.

- A **plausible range** per scored quantity and kinematic feature, in its registered
  unit. A value outside is refused where it is read. It is a bound on typing and unit
  mistakes, not a rule about outliers: it is fixed before any data exists, and no
  value inside it is ever questioned. It holds on the paired-study and on the
  open-data rung.
- A **noise ceiling** per scored quantity: the largest admitted standard deviation of
  a null change. It is ``None`` until the owner has a number, and a pre-registration
  with an open ceiling cannot be signed. :mod:`~.noise_ceilings` says where the
  ceilings come from and which ones are refused.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Self

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.vocabulary import (
    SCORED_QUANTITIES,
    ContractRecord,
    SplitRole,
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
    "REMEDY_CALIBRATION",
    "REMEDY_HELD_OUT",
    "REMEDY_OPEN_DATA",
    "range_problem",
    "remedy_for",
    "require_admitted",
    "require_ceilings",
    "require_plausible",
    "require_ranges",
]

REMEDY_CALIBRATION: Final = (
    "correct the entry, or mark the shot excluded with its recorded reason"
)
#: The data manifest is sealed by now, so no shot can be excluded any more.
REMEDY_HELD_OUT: Final = (
    "if the entry differs from the raw export, correct it and score again under the "
    "same seal; this opening stays in the log as a failed one. If the value was really "
    "measured, do not change it: no shot can be excluded after sealing, so the study "
    "gives no confirmatory result"
)
REMEDY_OPEN_DATA: Final = (
    "the run gives no number. Check the unit of the source file; a range is widened "
    "in the pre-registration, before signing, or not at all"
)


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

    @property
    def width(self) -> float:
        """Distance between the two ends, above zero."""
        return self.highest - self.lowest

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
    name: str, value: float, unit: str, allowed: PlausibleRange, remedy: str
) -> str | None:
    """Return why ``value`` cannot be a real one and what to do, or ``None``."""
    if allowed.admits(value):
        return None
    return (
        f"{name} {value:g} {unit} lies outside the registered plausible range "
        f"{allowed.lowest:g} to {allowed.highest:g} {unit}; {remedy}"
    )


def remedy_for(role: SplitRole) -> str:
    """Return what to do about a value of a paired study outside its range."""
    return REMEDY_HELD_OUT if role is SplitRole.HELD_OUT else REMEDY_CALIBRATION


def require_admitted(
    preregistration: PreRegistration,
    outcomes: Iterable[tuple[str, str, float]],
    kinematics: Iterable[tuple[str, Mapping[str, float]]],
    remedy: str,
) -> None:
    """Refuse the first value that lies outside its registered range.

    Quantities and features that are not registered are for other checks to refuse.

    Args:
        preregistration: The registered ranges and feature units.
        outcomes: Label of the shot, quantity and value in SI units.
        kinematics: Label of the shot and its features.
        remedy: What the reader of the refusal can do.

    Raises:
        ContractError: Naming the shot, the quantity, the value and the range.
    """
    ranges = preregistration.plausible_ranges
    rule = preregistration.kinematic_regression
    for label, quantity, value in outcomes:
        if quantity in ranges:
            unit = SCORED_QUANTITIES[quantity]
            problem = range_problem(quantity, value, unit, ranges[quantity], remedy)
            if problem is not None:
                raise ContractError(f"{label}: {problem}")
    for label, features in kinematics:
        for name in rule.features:
            if name in features:
                unit, allowed = rule.feature_units[name], rule.feature_ranges[name]
                problem = range_problem(name, features[name], unit, allowed, remedy)
                if problem is not None:
                    raise ContractError(f"{label}: {problem}")


def require_plausible(
    plan: StudyPlan,
    preregistration: PreRegistration,
    measurements: Iterable[OutcomeMeasurement],
    kinematics: Mapping[str, Mapping[str, float]],
    role: SplitRole,
    source: str = "",
) -> None:
    """Refuse the first value of a study file that lies outside its range.

    Warm-up shots are dropped by the plan whatever their values are, and a warm-up
    swing can be a slow one, so they are not judged.

    Args:
        plan: Study plan, which says which shots are warm-up.
        preregistration: The registered ranges and feature units.
        measurements: Records of either split role.
        kinematics: Features by shot id.
        role: Split role of the file, which decides what can be done about it.
        source: File the values were read from, for the refusal.

    Raises:
        ContractError: Naming the shot, the quantity, the value and the range.
    """
    where = f"{source}: " if source else ""
    dropped = plan.warm_up_ids
    require_admitted(
        preregistration,
        (
            (f"{where}shot {item.shot_id}", item.quantity, item.value)
            for item in measurements
            if item.shot_id not in dropped
        ),
        (
            (f"{where}shot {shot}", features)
            for shot, features in kinematics.items()
            if shot not in dropped
        ),
        remedy_for(role),
    )
