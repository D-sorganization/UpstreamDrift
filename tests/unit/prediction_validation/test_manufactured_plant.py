"""Manufactured test plants: domain, identifiability and adaptation (#17181)."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pytest

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.manufactured_plant import (
    HAND_SPEED_FEATURE,
    REFERENCE_CONDITION,
    AdaptingGolferPlant,
    ManufacturedPlant,
)
from src.shared.python.prediction_validation.plant import PredictionPlant
from src.shared.python.prediction_validation.vocabulary import SCORED_QUANTITIES

pytestmark = pytest.mark.unit

SUBJECT = {
    "hand_speed_mps": 9.5,
    "release_gain": 4.0,
    "delivered_loft_offset_rad": 0.02,
}
LONG_HEAVY = {**REFERENCE_CONDITION, "club_length_m": 1.2, "head_mass_kg": 0.22}
#: Plausible per-shot spread, only used to scale the Jacobian rows.
SPREAD = {
    "club_speed": 0.5,
    "ball_speed": 0.8,
    "launch_angle": 0.015,
    "back_spin": 15.0,
    "carry_distance": 5.0,
}


def scaled_jacobian(
    plant: ManufacturedPlant, conditions: tuple[Mapping[str, float], ...]
) -> np.ndarray:
    """Return d(outcome / spread) / d(log-like parameter) by central difference."""
    steps = {
        "hand_speed_mps": 1.0,
        "release_gain": 1.0,
        "delivered_loft_offset_rad": 0.1,
    }
    columns = []
    for name, scale in steps.items():
        step = 1e-4 * scale
        column = []
        for condition in conditions:
            up = plant.simulate({**SUBJECT, name: SUBJECT[name] + step}, condition)
            down = plant.simulate({**SUBJECT, name: SUBJECT[name] - step}, condition)
            column += [(up[q] - down[q]) / 2e-4 / SPREAD[q] for q in SPREAD]
        columns.append(column)
    return np.array(columns).T


def test_plants_follow_the_protocol_and_say_they_are_manufactured() -> None:
    adapting = AdaptingGolferPlant(length_sensitivity=1.0, head_mass_sensitivity=1.0)
    for plant in (ManufacturedPlant(), adapting):
        assert isinstance(plant, PredictionPlant)
        assert plant.required_prerequisites == ()
        assert dict(plant.nuisance_parameters) == {}
        assert set(plant.outcome_quantities) <= set(SCORED_QUANTITIES)
        (stage,) = plant.stage_provenance()
        assert "manufactured" in stage.stage
        assert "manufactured" in stage.model_id
        assert "does not describe a golfer" in stage.notes
        assert "no claim to describe a golfer" in (type(plant).__doc__ or "")


def test_reference_values_follow_the_closed_form() -> None:
    outcomes = ManufacturedPlant().simulate(SUBJECT, REFERENCE_CONDITION)
    assert set(outcomes) == set(ManufacturedPlant.outcome_quantities)
    # At the reference condition the attack angle is zero and the kick is 0.04.
    loft = 0.18 + 0.02 + 0.04
    speed = 9.5 * 5.0
    assert outcomes["club_speed"] == pytest.approx(speed, rel=1e-12)
    assert outcomes["launch_angle"] == pytest.approx(0.85 * loft, rel=1e-12)
    assert outcomes["back_spin"] == pytest.approx(
        24.0 * speed * math.sin(loft), rel=1e-12
    )


@pytest.mark.parametrize(
    "conditions",
    [(REFERENCE_CONDITION,), (REFERENCE_CONDITION, LONG_HEAVY)],
    ids=["one_condition", "two_conditions"],
)
def test_subject_parameters_are_identifiable(
    conditions: tuple[Mapping[str, float], ...],
) -> None:
    singular = np.linalg.svd(
        scaled_jacobian(ManufacturedPlant(), conditions), compute_uv=False
    )
    # Well above a merely numerical rank of three.
    assert singular[-1] > 1e-3 * singular[0]


def test_every_condition_parameter_changes_an_outcome_nonlinearly() -> None:
    plant = ManufacturedPlant()
    for name, value in REFERENCE_CONDITION.items():
        carry = [
            plant.simulate(SUBJECT, {**REFERENCE_CONDITION, name: value * factor})[
                "carry_distance"
            ]
            for factor in (0.9, 1.0, 1.1)
        ]
        assert abs(carry[2] - carry[0]) > 1e-3
        assert abs(carry[0] - 2.0 * carry[1] + carry[2]) > 1e-6


@pytest.mark.parametrize(
    ("subject", "condition"),
    [
        ({"hand_speed_mps": 9.5}, REFERENCE_CONDITION),
        ({**SUBJECT, "extra": 1.0}, REFERENCE_CONDITION),
        ({**SUBJECT, "release_gain": math.nan}, REFERENCE_CONDITION),
        (SUBJECT, {"club_length_m": 1.1}),
        (SUBJECT, {**REFERENCE_CONDITION, "head_mass_kg": 0.0}),
        (SUBJECT, {**REFERENCE_CONDITION, "shaft_stiffness_scale": -1.0}),
        # The formulas mean nothing for a golfer who swings backwards.
        ({**SUBJECT, "hand_speed_mps": 0.0}, REFERENCE_CONDITION),
        ({**SUBJECT, "hand_speed_mps": -9.5}, REFERENCE_CONDITION),
        ({**SUBJECT, "release_gain": 0.0}, REFERENCE_CONDITION),
        ({**SUBJECT, "release_gain": -4.0}, REFERENCE_CONDITION),
        # The kick angle is divided by the stiffness and overflows.
        (SUBJECT, {**REFERENCE_CONDITION, "shaft_stiffness_scale": 1e-320}),
        # The face points away from the ball, or the ball starts down or back.
        (SUBJECT, {**REFERENCE_CONDITION, "static_loft_rad": 2.0}),
        (SUBJECT, {**REFERENCE_CONDITION, "static_loft_rad": -0.5}),
        ({**SUBJECT, "delivered_loft_offset_rad": -2.0}, REFERENCE_CONDITION),
        ({**SUBJECT, "delivered_loft_offset_rad": 1.2}, REFERENCE_CONDITION),
        # Products that overflow a float.
        ({**SUBJECT, "hand_speed_mps": 1e200}, REFERENCE_CONDITION),
        (SUBJECT, {**REFERENCE_CONDITION, "club_length_m": 1e308}),
        (SUBJECT, {**REFERENCE_CONDITION, "head_mass_kg": 1e308}),
    ],
)
def test_parameters_outside_the_domain_are_refused(
    subject: dict[str, float], condition: dict[str, float]
) -> None:
    adapting = AdaptingGolferPlant(
        length_sensitivity=1.0, head_mass_sensitivity=0.5, release_sensitivity=0.2
    )
    for plant in (ManufacturedPlant(), adapting):
        with pytest.raises(ContractError):
            plant.simulate(subject, condition)


@pytest.mark.parametrize("length", [1e-300, 1e300])
def test_an_adaptation_that_leaves_the_float_range_is_refused(length: float) -> None:
    adapting = AdaptingGolferPlant(length_sensitivity=3.0, head_mass_sensitivity=0.0)
    condition = {**REFERENCE_CONDITION, "club_length_m": length}
    for call in (adapting.simulate, adapting.observable_kinematics):
        with pytest.raises(ContractError):
            call(SUBJECT, condition)


def test_adapting_golfer_with_zero_sensitivity_is_the_fixed_hand_plant() -> None:
    rng = np.random.default_rng(17181)
    fixed = ManufacturedPlant()
    adapting = AdaptingGolferPlant(length_sensitivity=0.0, head_mass_sensitivity=0.0)
    for _ in range(50):
        factors = rng.uniform(0.8, 1.2, 7).tolist()
        subject = {
            k: v * f for (k, v), f in zip(SUBJECT.items(), factors, strict=False)
        }
        condition = {
            k: v * f
            for (k, v), f in zip(REFERENCE_CONDITION.items(), factors[3:], strict=True)
        }
        assert adapting.simulate(subject, condition) == fixed.simulate(
            subject, condition
        )


def test_adapting_golfer_swings_a_long_heavy_club_slower() -> None:
    fixed = ManufacturedPlant()
    adapting = AdaptingGolferPlant(
        length_sensitivity=1.0, head_mass_sensitivity=0.5, release_sensitivity=0.2
    )
    assert adapting.simulate(SUBJECT, REFERENCE_CONDITION) == fixed.simulate(
        SUBJECT, REFERENCE_CONDITION
    )
    assert (
        adapting.simulate(SUBJECT, LONG_HEAVY)["club_speed"]
        < fixed.simulate(SUBJECT, LONG_HEAVY)["club_speed"] - 1.0
    )


def test_sensitivity_is_validated_and_part_of_the_provenance() -> None:
    with pytest.raises(ContractError, match="length_sensitivity"):
        AdaptingGolferPlant(length_sensitivity=-0.1, head_mass_sensitivity=0.0)
    with pytest.raises(ContractError, match="head_mass_sensitivity"):
        AdaptingGolferPlant(length_sensitivity=0.0, head_mass_sensitivity=math.inf)
    digests = {
        AdaptingGolferPlant(length_sensitivity=s, head_mass_sensitivity=0.0)
        .stage_provenance()[0]
        .inputs_digest
        for s in (0.0, 0.5)
    }
    assert len(digests) == 2


def test_observed_hand_speed_moves_only_when_the_golfer_adapts() -> None:
    adapting = AdaptingGolferPlant(length_sensitivity=1.0, head_mass_sensitivity=0.0)
    fixed = ManufacturedPlant()
    for condition in (REFERENCE_CONDITION, LONG_HEAVY):
        assert fixed.observable_kinematics(SUBJECT, condition) == {
            HAND_SPEED_FEATURE: 9.5
        }
    slowed = adapting.observable_kinematics(SUBJECT, LONG_HEAVY)[HAND_SPEED_FEATURE]
    assert slowed == pytest.approx(9.5 * 1.14 / 1.2, rel=1e-12)
    with pytest.raises(ContractError):
        fixed.observable_kinematics(SUBJECT, {"club_length_m": 1.1})
