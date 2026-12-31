"""Conditions and fit settings that ``seal`` takes (epic #17175, MPL-12).

The conditions follow from the bench records wherever a record holds the value,
by the same rules :func:`~.bench_conditions.check_bench_conditions` applies at
sealing. Head properties are not on a shaft bench, so a person states them; the
study has one head. The fit settings are a person's choice and are only checked.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

from src.shared.python.prediction_validation.bench_conditions import (
    check_bench_conditions,
    uniform_bending_stiffness,
)
from src.shared.python.prediction_validation.bench_record import (
    ShaftBenchRecord,
    stiffness_scale_from_bench,
)
from src.shared.python.prediction_validation.calibration import CalibrationSettings
from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.paired_study import (
    _check_bench_records,
)
from src.shared.python.prediction_validation.plant import (
    PredictionPlant,
    checked_nuisance_parameters,
)
from src.shared.python.prediction_validation.study_plan import StudyPlan

__all__ = ["conditions_from_bench", "fit_settings_for", "fitted_parameters"]


def _from_bench(
    plant: PredictionPlant, record: ShaftBenchRecord, reference: ShaftBenchRecord
) -> dict[str, float]:
    """Return the values of the plant's parameters that a bench record holds.

    The grip-driven plant takes the mass of the shaft outside the grip of its
    catalogue club, at the mass per length of the bench shaft.
    """
    # Imported on use: the outcome chain loads the engines' models.
    from src.shared.python.prediction_validation.outcome_chain import (
        GripDrivenShaftPlant,
    )

    values = {"club_length_m": record.length.value}
    names = plant.condition_parameter_names
    if isinstance(plant, GripDrivenShaftPlant):
        club = plant.case.club
        span = club.length_m - club.grip_length_m
        mass = record.mass.value / record.length.value * span
        club = replace(club, shaft_mass_kg=mass)
        scale = stiffness_scale_from_bench(record, club, plant.case.flex)
        return values | {"shaft_mass_kg": mass, "shaft_stiffness_scale": scale}
    values["shaft_mass_kg"] = record.mass.value
    if "shaft_stiffness_scale" in names:
        values["shaft_stiffness_scale"] = uniform_bending_stiffness(
            record
        ) / uniform_bending_stiffness(reference)
    return values


def conditions_from_bench(
    plant: PredictionPlant,
    plan: StudyPlan,
    records: Sequence[ShaftBenchRecord],
    head: Mapping[str, float],
) -> dict[str, dict[str, float]]:
    """Return the plant's condition parameters of every shaft of the plan.

    Args:
        plant: Plant that will predict.
        plan: Study plan, which names the bench record of every shaft.
        records: Those bench records.
        head: The parameters of the plant that no bench record holds.

    Raises:
        ContractError: If the records are not the plan's measured ones, or
            ``head`` does not name exactly the parameters a record cannot give.
    """
    benched = _check_bench_records(plan, records)
    reference = benched[plan.reference_shaft_id]
    names = plant.condition_parameter_names
    from_bench = {"club_length_m", "shaft_mass_kg", "shaft_stiffness_scale"}
    needed = set(names) - from_bench
    if set(head) != needed:
        raise ContractError(
            f"plant {plant.plant_id} takes {sorted(needed)} from you and the rest "
            f"from the bench records, got {sorted(head)}"
        )
    conditions = {}
    for shaft, record in benched.items():
        measured = _from_bench(plant, record, reference) | dict(head)
        conditions[shaft] = {name: measured[name] for name in names}
    check_bench_conditions(plant, plan.reference_shaft_id, benched, conditions)
    return conditions


def fitted_parameters(plant: PredictionPlant) -> tuple[str, ...]:
    """Return the subject parameters that a calibration fits."""
    nuisance = checked_nuisance_parameters(plant)
    return tuple(n for n in plant.subject_parameter_names if n not in nuisance)


def fit_settings_for(
    plant: PredictionPlant, parameters: Mapping[str, tuple[float, float, float]]
) -> CalibrationSettings:
    """Return the settings of ``(start, low, high)`` of every fitted parameter.

    Raises:
        ContractError: If other parameters are named, or a start is not inside
            its bounds.
    """
    needed = fitted_parameters(plant)
    if set(parameters) != set(needed):
        raise ContractError(
            f"plant {plant.plant_id} fits exactly {list(needed)}, got "
            f"{list(parameters)}"
        )
    return CalibrationSettings(
        initial_guess={name: parameters[name][0] for name in needed},
        bounds={name: parameters[name][1:] for name in needed},
    )
