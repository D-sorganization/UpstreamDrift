"""Registered plausible ranges of quantities and kinematic features (review R5).

Every study here is generated and carries a FORGED measured provenance, see
:mod:`paired_study_fixtures`.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.prediction_validation.errors import (
    ContractError,
    PreRegistrationError,
)
from src.shared.python.prediction_validation.plausible_values import (
    PlausibleRange,
    range_problem,
    require_ranges,
)
from src.shared.python.prediction_validation.preregistration import (
    DEFAULT_PREREGISTRATION_PATH,
    PreRegistration,
    load_preregistration,
)
from src.shared.python.prediction_validation.sealing import read_unblinding_log
from src.shared.python.prediction_validation.study_records import StudyRecords
from tests.unit.prediction_validation.paired_study_fixtures import (
    HAND_SPEED_RANGE,
    RANGES,
    ForgedStudy,
    FourQuantityPlant,
    forged_study,
    rules,
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("forged_plant_ledger")]

FEATURE = "lead_hand_speed_at_impact"
MPH = 2.23694
YARDS = 1.0936
#: A usual driver shot in SI units; the signed angles are near zero for some shots.
USUAL = {
    "club_speed": 45.0,
    "ball_speed": 65.0,
    "launch_angle": 0.22,
    "back_spin": 280.0,
    "carry_distance": 220.0,
    "face_angle": 0.03,
    "launch_direction": 0.03,
}
SIGNED_ANGLES = {"launch_angle", "face_angle", "launch_direction"}


def _with_shot(
    records: StudyRecords, quantity: str, value: float
) -> tuple[StudyRecords, str]:
    """Return ``records`` with one entry changed, and the shot it belongs to."""
    index = next(
        i for i, m in enumerate(records.measurements) if m.quantity == quantity
    )
    entries = list(records.measurements)
    entries[index] = replace(entries[index], value=value)
    return replace(records, measurements=tuple(entries)), entries[index].shot_id


def _with_feature(records: StudyRecords, value: float) -> tuple[StudyRecords, str]:
    shot = next(iter(records.kinematics))
    changed = {**records.kinematics, shot: {FEATURE: value}}
    return replace(records, kinematics=changed), shot


@pytest.fixture
def study(tmp_path: Path) -> ForgedStudy:
    """Return a study whose four quantities the model predicts."""
    return forged_study(tmp_path, model=FourQuantityPlant())


@pytest.mark.parametrize(
    ("name", "value", "allowed"),
    [
        ("club_speed", 0.0, "15 to 60 m/s"),
        ("club_speed", -45.0, "15 to 60 m/s"),
        ("ball_speed", 650.0, "10 to 90 m/s"),
        (FEATURE, 0.0, "2 to 14 m/s"),
        (FEATURE, 94.5, "2 to 14 m/s"),
    ],
)
def test_a_calibration_value_outside_its_range_stops_the_seal(
    study: ForgedStudy, name: str, value: float, allowed: str
) -> None:
    change = _with_feature if name == FEATURE else None
    records = study.inputs.calibration
    wrong, shot = change(records, value) if change else _with_shot(records, name, value)
    study.change(calibration=wrong)
    with pytest.raises(ContractError) as refused:
        study.seal()
    message = str(refused.value)
    assert shot in message and f"{name} {value:g} m/s" in message
    assert allowed in message and "correct the entry" in message
    assert "mark the shot excluded with its recorded reason" in message
    assert not any(study.directory.glob("prediction-*"))


@pytest.mark.parametrize("name", ["club_speed", FEATURE])
def test_a_held_out_value_outside_its_range_is_an_incomplete_reading(
    study: ForgedStudy, name: str
) -> None:
    sealed = study.seal()
    right = study.held_out
    study.held_out, shot = (
        _with_feature(right, 0.0) if name == FEATURE else _with_shot(right, name, 0.0)
    )
    with pytest.raises(ContractError, match=f"{re.escape(shot)}.*{name} 0 m/s") as why:
        study.score(sealed)
    # The manifest is sealed, so the remedy of the calibration file is none here.
    message = str(why.value)
    assert "mark the shot excluded" not in message
    assert "score again under the same seal" in message
    assert "no shot can be excluded after sealing" in message
    assert "gives no confirmatory result" in message
    log = read_unblinding_log(study.directory)
    assert log is not None and len(log.openings) == 1 and log.records == ()
    study.held_out = right
    result = study.score(sealed)
    assert len(result.scorecard.quantities) == len(RANGES)


@pytest.mark.parametrize("factor", [0.0, -1.0, 10.0])
@pytest.mark.parametrize("name", sorted(USUAL))
def test_the_draft_refuses_gross_mistakes_in_a_usual_shot(
    name: str, factor: float
) -> None:
    allowed = load_preregistration().plausible_ranges[name]
    assert allowed.admits(USUAL[name])
    # A zero or the other sign of a signed angle is a possible shot. It moves the
    # noise by little, and the ceiling is there for what it does.
    if name in SIGNED_ANGLES and (factor == 0.0 or name != "launch_angle"):
        possible = factor <= 0.0 or allowed.admits(factor * USUAL[name])
        assert allowed.admits(factor * USUAL[name]) == possible
        return
    if name == "launch_angle" and factor < 0.0:
        assert allowed.admits(-USUAL[name])
        return
    assert not allowed.admits(factor * USUAL[name])


def test_the_draft_refuses_miles_per_hour_and_admits_mishits() -> None:
    draft = load_preregistration()
    ranges = draft.plausible_ranges
    assert not ranges["club_speed"].admits(30.0 * MPH)
    assert not ranges["ball_speed"].admits(45.0 * MPH)
    hand = draft.kinematic_regression.feature_ranges[FEATURE]
    assert hand.admits(9.5) and not hand.admits(9.5 * MPH) and not hand.admits(0.0)
    # Stated limits: miles per hour below these speeds look like metres per second.
    for allowed, speed in (
        (ranges["club_speed"], 27.0),
        (ranges["ball_speed"], 40.5),
        (hand, 6.3),
    ):
        assert allowed.admits(0.98 * speed * MPH)
        assert not allowed.admits(1.01 * speed * MPH)
    # Ten percent is no gross mistake either.
    assert ranges["carry_distance"].admits(220.0 * YARDS)
    topped = {"ball_speed": 25.0, "launch_angle": -0.1, "carry_distance": 60.0}
    skied = {"launch_angle": 0.7, "back_spin": 700.0, "carry_distance": 110.0}
    for shot in (topped, skied):
        assert all(ranges[name].admits(value) for name, value in shot.items())


def test_every_registered_name_needs_a_range() -> None:
    body = rules().to_dict()
    body["sign_off"] = dict.fromkeys(body["sign_off"]) | {"status": "draft"}
    del body["plausible_ranges"]["club_speed"]
    with pytest.raises(PreRegistrationError, match="plausible_ranges"):
        PreRegistration.from_dict(body)
    body = json.loads(DEFAULT_PREREGISTRATION_PATH.read_text(encoding="utf-8"))
    body["kinematic_regression"]["feature_ranges"].popitem()
    with pytest.raises(PreRegistrationError, match="feature_ranges"):
        PreRegistration.from_dict(body)


@pytest.mark.parametrize(
    "bad",
    [
        {"lowest": 2.0, "highest": 2.0},
        {"lowest": float("nan"), "highest": 2.0},
        {"lowest": 1.0},
        [1.0, 2.0],
        None,
    ],
)
def test_a_range_needs_two_ordered_finite_ends(bad: Any) -> None:
    with pytest.raises(ContractError):
        require_ranges({"x": bad}, ("x",), "ranges")


def test_the_ends_of_a_range_are_inside() -> None:
    allowed = PlausibleRange(**HAND_SPEED_RANGE)
    for value in HAND_SPEED_RANGE.values():
        assert range_problem(FEATURE, value, "m/s", allowed, "Remedy.") is None
    problem = range_problem(FEATURE, 14.001, "m/s", allowed, "Remedy.")
    assert problem is not None and problem.endswith("; Remedy.")
