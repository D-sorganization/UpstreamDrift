"""Condition parameters of a study checked against its bench records (MPL-12).

The model never sees a bench record. It sees the condition parameters of a shaft, so
these have to describe the shaft that was measured. Every parameter needs a rule
here; one without a rule stops the seal.

Not checked, because no bench record holds them: head mass and loft, and for a plant
without a catalogue club the absolute stiffness scale, of which only the ratio to
the reference shaft has a meaning.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Final

from src.shared.python.prediction_validation.bench_record import (
    CONSISTENCY_TOLERANCE,
    DENSITY_MATCH_TOLERANCE,
    LENGTH_MATCH_TOLERANCE,
    ShaftBenchRecord,
    clamped_frequency_from_ei,
    stiffness_scale_from_bench,
)
from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.plant import PredictionPlant

__all__ = [
    "STIFFNESS_MATCH_TOLERANCE",
    "check_bench_conditions",
    "uniform_bending_stiffness",
]

#: Stiffness goes with the frequency squared, so this is the frequency tolerance of
#: the bench record's own consistency check, squared.
STIFFNESS_MATCH_TOLERANCE: Final = (1.0 + CONSISTENCY_TOLERANCE) ** 2 - 1.0

_LENGTH: Final = "club_length_m"
_MASS: Final = "shaft_mass_kg"
_STIFFNESS: Final = "shaft_stiffness_scale"
#: Parameters of the head, about which a shaft bench says nothing.
_HEAD_PARAMETERS: Final = frozenset({"head_mass_kg", "static_loft_rad"})


def uniform_bending_stiffness(record: ShaftBenchRecord) -> float:
    """Return the constant ``EI`` in N m^2 that gives the measured frequency.

    The frequency of a cantilever goes with the square root of ``EI``.
    """
    test, length = record.clamped_frequency, record.length.value
    unit = clamped_frequency_from_ei(
        (0.0, length - test.clamp_length_m),
        (1.0, 1.0),
        record.mass.value / length,
        test.tip_mass_kg,
    )
    return (test.frequency.value / unit) ** 2


def _mismatch(name: str, stated: float, measured: float, tolerance: float) -> list[str]:
    if abs(stated / measured - 1.0) <= tolerance:
        return []
    return [f"{name} is {stated:g}, the bench record gives {measured:.4g}"]


def _chain_problems(
    plant: object, record: ShaftBenchRecord, condition: Mapping[str, float]
) -> list[str] | None:
    """Check a plant with a catalogue club; ``None`` for any other plant."""
    from src.shared.python.prediction_validation.outcome_chain import (
        GripDrivenShaftPlant,
    )

    if not isinstance(plant, GripDrivenShaftPlant):
        return None
    case = plant.case
    club = replace(case.club, shaft_mass_kg=condition[_MASS])
    try:
        scale = stiffness_scale_from_bench(record, club, case.flex)
    except ContractError as exc:
        return [str(exc)]
    return _mismatch(
        _STIFFNESS, condition[_STIFFNESS], scale, STIFFNESS_MATCH_TOLERANCE
    )


def _generic_problems(
    record: ShaftBenchRecord,
    reference: ShaftBenchRecord,
    condition: Mapping[str, float],
    reference_condition: Mapping[str, float],
) -> list[str]:
    """Check length and mass directly and the stiffness against the reference."""
    known = _HEAD_PARAMETERS | {_LENGTH, _MASS, _STIFFNESS}
    problems = [
        f"{name} has no rule against a bench record"
        for name in sorted(set(condition) - known)
    ]
    for name, measured, tolerance in (
        (_LENGTH, record.length.value, LENGTH_MATCH_TOLERANCE),
        (_MASS, record.mass.value, DENSITY_MATCH_TOLERANCE),
    ):
        if name in condition:
            problems += _mismatch(name, condition[name], measured, tolerance)
    if _STIFFNESS in condition:
        ratio = uniform_bending_stiffness(record) / uniform_bending_stiffness(reference)
        problems += _mismatch(
            f"the ratio of {_STIFFNESS} to the reference shaft",
            condition[_STIFFNESS] / reference_condition[_STIFFNESS],
            ratio,
            STIFFNESS_MATCH_TOLERANCE,
        )
    return problems


def check_bench_conditions(
    plant: PredictionPlant,
    reference_shaft_id: str,
    records: Mapping[str, ShaftBenchRecord],
    conditions: Mapping[str, Mapping[str, float]],
) -> None:
    """Refuse a condition that does not describe the shaft on the bench.

    Args:
        plant: Plant that predicts from the conditions.
        reference_shaft_id: Shaft every change is measured against.
        records: Bench record by shaft id.
        conditions: Condition parameters by shaft id, for the same shafts.

    Raises:
        ContractError: If a parameter disagrees with its bench record or has no rule.
    """
    problems = []
    for shaft, condition in conditions.items():
        found = _chain_problems(plant, records[shaft], condition)
        if found is None:
            found = _generic_problems(
                records[shaft],
                records[reference_shaft_id],
                condition,
                conditions[reference_shaft_id],
            )
        problems += [f"{shaft}: {problem}" for problem in found]
    if problems:
        raise ContractError(
            f"conditions disagree with their bench record: {'; '.join(problems)}"
        )
