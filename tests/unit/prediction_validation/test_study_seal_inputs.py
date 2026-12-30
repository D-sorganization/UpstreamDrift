"""Conditions and fit settings written for ``seal``. Every number is made up."""

from __future__ import annotations

import pytest

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.manufactured_plant import (
    ManufacturedPlant,
)
from src.shared.python.prediction_validation.study_seal_inputs import (
    conditions_from_bench,
    fit_settings_for,
)
from src.sim_run.predict_inputs import FLIGHT_MODELS, build_plant
from tests.unit.prediction_validation.paired_study_fixtures import (
    BENCH,
    CONDITIONS,
    SHAFTS,
    forged_bench,
    plan_for,
    rules,
)

pytestmark = pytest.mark.unit

HEAD = {"head_mass_kg": 0.2, "static_loft_rad": 0.18}


def test_the_manufactured_plant_takes_length_and_stiffness_from_the_bench() -> None:
    found = conditions_from_bench(ManufacturedPlant(), plan_for(rules()), BENCH, HEAD)
    for shaft, condition in found.items():
        assert condition["club_length_m"] == CONDITIONS[shaft]["club_length_m"]
        assert condition["shaft_stiffness_scale"] == pytest.approx(
            CONDITIONS[shaft]["shaft_stiffness_scale"]
            / CONDITIONS["ref"]["shaft_stiffness_scale"]
        )
        assert condition["head_mass_kg"] == 0.2


def test_the_physics_plant_takes_its_scale_from_the_bench_frequency() -> None:
    plant = build_plant("grip_driven_shaft", "driver", FLIGHT_MODELS[0])
    length = plant.case.club.length_m  # type: ignore[attr-defined]
    stiffness = {"ref": 1.0, "short": 0.8, "long": 1.1, "longer": 1.2}
    benched = tuple(
        forged_bench(
            shaft,
            {shaft: {"club_length_m": length, "shaft_stiffness_scale": value}},
        )
        for shaft, value in stiffness.items()
    )
    found = conditions_from_bench(
        plant, plan_for(rules(), benched=benched), benched, {}
    )
    assert set(found) == set(SHAFTS)
    assert set(found["ref"]) == set(plant.condition_parameter_names)
    ratio = found["longer"]["shaft_stiffness_scale"]
    assert ratio / found["ref"]["shaft_stiffness_scale"] == pytest.approx(1.2, 0.01)


@pytest.mark.parametrize("head", [{}, HEAD | {"colour": 1.0}])
def test_the_head_values_must_be_exactly_those_the_bench_cannot_give(
    head: dict[str, float],
) -> None:
    with pytest.raises(ContractError, match="head_mass_kg"):
        conditions_from_bench(ManufacturedPlant(), plan_for(rules()), BENCH, head)


def test_bench_records_that_the_plan_does_not_name_are_refused() -> None:
    other = (*BENCH[:-1], forged_bench("longer", {"longer": CONDITIONS["long"]}))
    with pytest.raises(ContractError, match="the plan names"):
        conditions_from_bench(ManufacturedPlant(), plan_for(rules()), other, HEAD)


def test_a_start_outside_its_bounds_is_refused() -> None:
    plant = ManufacturedPlant()
    parameters = dict.fromkeys(plant.subject_parameter_names, (5.0, 1.0, 9.0))
    assert fit_settings_for(plant, parameters).bounds
    parameters[plant.subject_parameter_names[0]] = (10.0, 1.0, 9.0)
    with pytest.raises(ContractError, match="not inside bounds"):
        fit_settings_for(plant, parameters)
