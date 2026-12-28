"""What kinematics in the wrong rows do, and what the report then says (review R5).

Values that lie in their normal range but belong to another visit cannot be found by
software. These studies show why the runbook asks a second person to compare the rows
with the collection log. Every study is generated and carries a FORGED measured
provenance, see :mod:`paired_study_fixtures`.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.prediction_validation.study_records import StudyRecords
from src.shared.python.prediction_validation.vocabulary import ClaimTier
from tests.unit.prediction_validation.paired_study_fixtures import (
    HAND_SPEED_FEATURE,
    SHOTS,
    SPARE,
    ForgedStudy,
    FourQuantityPlant,
    forged_study,
    plan_for,
    rules,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.slow,
    pytest.mark.usefixtures("forged_plant_ledger"),
]

SEEDS = range(70000, 70006)
#: The runbook quotes these: studies of a perfect model that were validated, of six.
VALIDATED = {"correct": 0, "one visit further": 6}
WEAK = "club_speed: the regression explains less than 10% of the measured changes"


def _following(records: StudyRecords, rng: np.random.Generator) -> StudyRecords:
    """Let the hand speed follow the club speed, so that it explains every change."""
    speeds = {
        item.shot_id: item.value
        for item in records.measurements
        if item.quantity == "club_speed"
    }
    return replace(
        records,
        kinematics={
            shot: {HAND_SPEED_FEATURE: 0.2 * speeds[shot] + 0.01 * rng.normal()}
            for shot in records.kinematics
        },
    )


def _one_visit_further(records: StudyRecords) -> StudyRecords:
    """Give every visit the kinematics of the next one in the file."""
    shots = list(records.kinematics)
    step = SHOTS + SPARE
    sources = shots[step:] + shots[:step]
    return replace(
        records,
        kinematics={
            shot: records.kinematics[source]
            for shot, source in zip(shots, sources, strict=True)
        },
    )


def _study(directory: Path, seed: int) -> ForgedStudy:
    document = rules()
    study = forged_study(
        directory,
        seed=seed,
        document=document,
        plan=plan_for(document),
        model=FourQuantityPlant(),
    )
    rng = np.random.default_rng([seed, 1])
    study.change(calibration=_following(study.inputs.calibration, rng))
    study.held_out = _following(study.held_out, rng)
    return study


@pytest.mark.parametrize("case", sorted(VALIDATED))
def test_how_often_a_rival_with_misplaced_rows_is_beaten(
    tmp_path: Path, case: str
) -> None:
    validated = 0
    for seed in SEEDS:
        directory = tmp_path / str(seed)
        directory.mkdir()
        study = _study(directory, seed)
        if case != "correct":
            study.held_out = _one_visit_further(study.held_out)
        result = study.score(study.seal())
        tier = result.scorecard.tier_decision.tier
        validated += tier is ClaimTier.VALIDATED
        # The only trace is the sentence on the strength of the regression.
        assert (WEAK in result.report) is (case != "correct")
    assert validated == VALIDATED[case]
