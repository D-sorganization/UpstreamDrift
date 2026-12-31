"""Synthetic study generation: determinism, split roles and labelling (#17181)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.manufactured_plant import (
    HAND_SPEED_FEATURE,
    REFERENCE_CONDITION,
    AdaptingGolferPlant,
    ManufacturedPlant,
)
from src.shared.python.prediction_validation.synthetic_study import (
    SyntheticStudyDesign,
    generate_synthetic_study,
)
from src.shared.python.prediction_validation.vocabulary import SplitRole

pytestmark = pytest.mark.unit

SUBJECTS = {
    "s1": {
        "hand_speed_mps": 9.5,
        "release_gain": 4.0,
        "delivered_loft_offset_rad": 0.02,
    },
    "s2": {
        "hand_speed_mps": 8.0,
        "release_gain": 4.4,
        "delivered_loft_offset_rad": -0.01,
    },
}
LONG = {**REFERENCE_CONDITION, "club_length_m": 1.2}
HEAVY = {**REFERENCE_CONDITION, "head_mass_kg": 0.22}


def design(**changes: Any) -> SyntheticStudyDesign:
    """Return a small two-subject design."""
    fields: dict[str, Any] = {
        "subjects": SUBJECTS,
        "calibration_conditions": {"base": REFERENCE_CONDITION},
        "baseline_condition_id": "base",
        "held_out_conditions": {"long": LONG, "heavy": HEAVY},
        "calibration_shots": 4,
        "held_out_shots": 3,
        "noise_sd": {"club_speed": 0.5, "carry_distance": 5.0},
        "seed": 11,
    }
    return SyntheticStudyDesign(**(fields | changes))


def test_same_design_gives_the_same_study_and_another_seed_does_not() -> None:
    plant = ManufacturedPlant()
    first = generate_synthetic_study(plant, design())
    assert first == generate_synthetic_study(plant, design())
    other = generate_synthetic_study(plant, design(seed=12))
    assert [m.value for m in other.calibration] != [m.value for m in first.calibration]
    assert other.true_changes == first.true_changes


def test_design_round_trips_and_ignores_mapping_order() -> None:
    record = design()
    assert SyntheticStudyDesign.from_dict(record.to_dict()) == record
    reordered = design(subjects=dict(reversed(SUBJECTS.items())))
    assert reordered.digest() == record.digest()


def test_roles_conditions_and_counts() -> None:
    study = generate_synthetic_study(ManufacturedPlant(), design())
    assert len(study.calibration) == 2 * 1 * 4 * 2
    assert len(study.held_out) == 2 * 3 * 3 * 2
    assert {m.split_role for m in study.calibration} == {SplitRole.CALIBRATION}
    assert {m.split_role for m in study.held_out} == {SplitRole.HELD_OUT}
    assert {m.condition_id for m in study.calibration} == {"base"}
    assert {m.condition_id for m in study.held_out} == {"base", "long", "heavy"}
    assert set(study.conditions) == {"base", "long", "heavy"}
    assert {m.subject_id for m in study.calibration_for("s2")} == {"s2"}


def test_calibration_and_held_out_share_no_shot_and_no_source() -> None:
    study = generate_synthetic_study(ManufacturedPlant(), design())
    for name in ("measurement_id", "source_sha256"):
        fit = {getattr(m, name) for m in study.calibration}
        assert fit.isdisjoint(getattr(m, name) for m in study.held_out)


def test_every_record_is_marked_synthetic() -> None:
    study = generate_synthetic_study(ManufacturedPlant(), design())
    for record in (*study.calibration, *study.held_out):
        assert record.dataset_id == "synthetic"
        assert "synthetic" in record.measurement_id
        assert "synthetic" in record.rights_status


def test_source_digest_depends_on_the_truth_plant() -> None:
    adapting = AdaptingGolferPlant(length_sensitivity=1.0, head_mass_sensitivity=0.0)
    first = generate_synthetic_study(ManufacturedPlant(), design()).held_out[0]
    second = generate_synthetic_study(adapting, design()).held_out[0]
    assert first.source_sha256 != second.source_sha256
    assert first.measurement_id != second.measurement_id


def test_true_changes_are_the_noise_free_differences() -> None:
    plant = ManufacturedPlant()
    study = generate_synthetic_study(plant, design())
    assert len(study.true_changes) == 2 * 2 * 2
    expected = (
        plant.simulate(SUBJECTS["s2"], LONG)["club_speed"]
        - plant.simulate(SUBJECTS["s2"], REFERENCE_CONDITION)["club_speed"]
    )
    assert study.true_changes["s2", "long", "club_speed"] == expected


def test_without_noise_the_measured_change_is_the_true_change() -> None:
    study = generate_synthetic_study(
        ManufacturedPlant(), design(noise_sd={"club_speed": 0.0})
    )
    change = study.held_out_change("s1", "heavy", "club_speed")
    assert change.change == pytest.approx(
        study.true_changes["s1", "heavy", "club_speed"], rel=1e-12
    )
    assert change.split_role is SplitRole.HELD_OUT


def test_noise_has_the_declared_spread() -> None:
    study = generate_synthetic_study(
        ManufacturedPlant(),
        design(calibration_shots=4000, noise_sd={"club_speed": 0.5}),
    )
    values = [m.value for m in study.calibration_for("s1")]
    truth = ManufacturedPlant().simulate(SUBJECTS["s1"], REFERENCE_CONDITION)
    # Five standard errors: 0.5 / sqrt(4000) and 0.5 / sqrt(8000).
    assert np.mean(values) == pytest.approx(truth["club_speed"], abs=0.04)
    assert np.std(values, ddof=1) == pytest.approx(0.5, abs=0.028)


def test_intervention_goes_from_the_baseline_to_a_held_out_condition() -> None:
    study = generate_synthetic_study(ManufacturedPlant(), design())
    spec = study.intervention("long")
    assert spec.changed_parameters() == {"club_length_m": (1.14, 1.2)}
    with pytest.raises(ContractError, match="held-out"):
        study.intervention("base")


@pytest.mark.parametrize(
    "changes",
    [
        {"subjects": {}},
        {"held_out_conditions": {}},
        {"baseline_condition_id": "long"},
        {"held_out_conditions": {"base": LONG}},
        {"calibration_conditions": {"base": LONG, "b": HEAVY, "c": HEAVY}},
        {"calibration_shots": 1},
        {"held_out_shots": 1},
        {"noise_sd": {"club_speed": -0.1}},
        {"seed": -1},
    ],
)
def test_malformed_designs_are_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ContractError):
        design(**changes)


def test_unscored_or_unproduced_quantities_are_refused() -> None:
    with pytest.raises(ScoringRefusedError):
        design(noise_sd={"wrist_torque": 1.0})
    with pytest.raises(ContractError, match="face_angle"):
        generate_synthetic_study(
            ManufacturedPlant(), design(noise_sd={"face_angle": 0.01})
        )


def test_kinematics_are_observed_per_shot_with_the_declared_noise() -> None:
    adapting = AdaptingGolferPlant(length_sensitivity=1.0, head_mass_sensitivity=0.0)
    observed = design(held_out_shots=500, kinematic_noise_sd={HAND_SPEED_FEATURE: 0.1})
    study = generate_synthetic_study(adapting, observed)
    shots = {m.measurement_id for m in (*study.calibration, *study.held_out)}
    assert set(study.kinematics) == shots
    for condition, true in (("base", 9.5), ("long", 9.5 * 1.14 / 1.2)):
        rows = study.held_out_kinematics("s1", condition)
        values = [row[HAND_SPEED_FEATURE] for row in rows]
        assert len(values) == 500
        # Five standard errors: 0.1 / sqrt(500) and 0.1 / sqrt(1000).
        assert np.mean(values) == pytest.approx(true, abs=0.023)
        assert np.std(values, ddof=1) == pytest.approx(0.1, abs=0.016)


def test_observing_kinematics_leaves_the_outcomes_alone() -> None:
    plant = ManufacturedPlant()
    plain = generate_synthetic_study(plant, design())
    observed = generate_synthetic_study(
        plant, design(kinematic_noise_sd={HAND_SPEED_FEATURE: 0.1})
    )
    assert [m.value for m in observed.held_out] == [m.value for m in plain.held_out]
    assert plain.kinematics == {}
    with pytest.raises(ContractError, match="no held-out kinematics"):
        plain.held_out_kinematics("s1", "long")


def test_study_digest_covers_the_records_and_the_kinematics() -> None:
    plant = ManufacturedPlant()
    noise = {HAND_SPEED_FEATURE: 0.1}
    study = generate_synthetic_study(plant, design(kinematic_noise_sd=noise))
    again = generate_synthetic_study(plant, design(kinematic_noise_sd=noise))
    assert study.digest() == again.digest()
    assert replace(study, kinematics={}).digest() != study.digest()
    assert replace(study, held_out=study.held_out[1:]).digest() != study.digest()


def test_kinematics_the_truth_does_not_show_are_refused() -> None:
    with pytest.raises(ContractError, match="must not be negative"):
        design(kinematic_noise_sd={HAND_SPEED_FEATURE: -0.1})
    with pytest.raises(ContractError, match="does not show"):
        generate_synthetic_study(
            ManufacturedPlant(), design(kinematic_noise_sd={"hip_turn": 0.1})
        )

    class BlindPlant(ManufacturedPlant):
        observable_kinematics = None

    with pytest.raises(ContractError, match="no observable kinematics"):
        generate_synthetic_study(
            BlindPlant(), design(kinematic_noise_sd={HAND_SPEED_FEATURE: 0.1})
        )
