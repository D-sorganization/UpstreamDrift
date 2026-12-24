"""Records against the plan: nothing missing, nothing extra (epic #17175)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.prediction_validation.errors import (
    ContractError,
    PredictionValidationError,
    ScoringRefusedError,
    SplitLeakError,
)
from src.shared.python.prediction_validation.manufactured_plant import (
    ManufacturedPlant,
)
from src.shared.python.prediction_validation.measurement import OutcomeMeasurement
from src.shared.python.prediction_validation.schema_validation import load_schema
from src.shared.python.prediction_validation.study_records import (
    STUDY_DATA_SCHEMA_NAME,
    RawExport,
    ShotExclusion,
    StudyDataManifest,
    StudyRecords,
    check_study_records,
    verify_raw_exports,
)
from src.shared.python.prediction_validation.vocabulary import (
    SYNTHETIC_DATASET_ID,
    SplitRole,
)
from tests.unit.prediction_validation.paired_study_fixtures import (
    EXPORT,
    EXPORT_SHA,
    N_BLOCKS,
    QUANTITIES,
    SHOTS,
    SPARE,
    draw,
    plan_for,
    rules,
)

pytestmark = pytest.mark.unit

PLAN = plan_for(rules())
HELD_OUT = draw(PLAN, SplitRole.HELD_OUT, ManufacturedPlant(), 1)
FIRST = HELD_OUT.measurements[0]


def manifest(*exclusions: ShotExclusion, **changes: Any) -> StudyDataManifest:
    """Return the data manifest of the fixture plan."""
    fields: dict[str, Any] = {
        "plan_digest": PLAN.body_digest(),
        "exports": (RawExport("monitor.csv", EXPORT_SHA),),
        "exclusions": exclusions,
    }
    return StudyDataManifest(**(fields | changes))


def check(records: StudyRecords, data: StudyDataManifest | None = None) -> Any:
    """Check ``records`` as held-out data."""
    return check_study_records(
        PLAN, rules(), data or manifest(), records, SplitRole.HELD_OUT
    )


def with_first(**changes: Any) -> StudyRecords:
    """Return the records with ``changes`` to the first one."""
    records = (replace(FIRST, **changes), *HELD_OUT.measurements[1:])
    return replace(HELD_OUT, measurements=records)


def without(keep: Callable[[OutcomeMeasurement], bool]) -> StudyRecords:
    """Return only the records that ``keep`` admits."""
    return replace(
        HELD_OUT, measurements=tuple(m for m in HELD_OUT.measurements if keep(m))
    )


def test_a_complete_set_gives_every_visit() -> None:
    visits = check(HELD_OUT)
    assert len(visits) == N_BLOCKS * 3 * len(QUANTITIES)
    assert {len(visit.values) for visit in visits.values()} == {SHOTS + SPARE}
    assert not any(visit.is_ambiguous for visit in visits.values())


def test_missing_shots_are_listed() -> None:
    with pytest.raises(ScoringRefusedError) as caught:
        check(without(lambda m: m.shot_id != FIRST.shot_id))
    message = str(caught.value)
    assert message.startswith(f"{len(QUANTITIES)} planned values are missing")
    assert f"{FIRST.shot_id}#club_speed" in message


@pytest.mark.parametrize("rule", ["unregistered_shot", "capture_not_admitted"])
def test_a_registered_exclusion_accounts_for_a_shot(rule: str) -> None:
    data = manifest(ShotExclusion(FIRST.shot_id, None, rule))
    records = without(lambda m: m.shot_id != FIRST.shot_id)
    key = (FIRST.block_id, FIRST.condition_id, FIRST.quantity)
    assert len(check(records, data)[key].values) == SHOTS + SPARE - 1
    with pytest.raises(ContractError, match="excluded at collection"):
        check(HELD_OUT, data)


def test_one_quantity_can_be_missing() -> None:
    data = manifest(ShotExclusion(FIRST.shot_id, "club_speed", "missing_quantity"))
    check(without(lambda m: m != FIRST), data)
    with pytest.raises(ScoringRefusedError, match="missing"):
        check(without(lambda m: m.shot_id != FIRST.shot_id), data)


@pytest.mark.parametrize(
    ("shot", "quantity", "rule"),
    [
        ("x", None, "no_outcome_trimming"),
        ("x", None, "looked_like_an_outlier"),
        ("x", None, "missing_quantity"),
        ("x", "club_speed", "unregistered_shot"),
    ],
)
def test_only_rules_on_a_single_shot_can_exclude_one(
    shot: str, quantity: str | None, rule: str
) -> None:
    with pytest.raises(ContractError):
        ShotExclusion(shot, quantity, rule)


def test_exclusions_must_be_registered_and_planned() -> None:
    entry = ShotExclusion("nowhere/0", None, "unregistered_shot")
    with pytest.raises(ContractError, match="was not planned"):
        check(HELD_OUT, manifest(entry))
    with pytest.raises(ContractError, match="excluded twice"):
        manifest(entry, entry)
    with pytest.raises(ContractError, match="another study plan"):
        check(HELD_OUT, manifest(plan_digest="ab" * 32))
    fewer = replace(rules(), exclusions=rules().exclusions[:1])
    first = ShotExclusion(FIRST.shot_id, None, "unregistered_shot")
    with pytest.raises(ContractError, match="not registered"):
        check_study_records(PLAN, fewer, manifest(first), HELD_OUT, SplitRole.HELD_OUT)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"block_id": None}, "needs"),
        ({"epoch_id": None}, "needs"),
        ({"instrument_id": None}, "needs"),
        ({"measurement_id": "extra/shot/099#club_speed"}, "not a planned shot"),
        ({"block_id": "scored-G1-1"}, "not the planned ones"),
        ({"subject_id": "G9"}, "not the planned ones"),
        ({"condition_id": "short"}, "not the planned ones"),
        ({"source_sha256": "ab" * 32}, "raw export"),
        ({"split_role": "calibration"}, "not held_out data"),
    ],
)
def test_records_that_contradict_the_plan_are_refused(
    changes: dict[str, Any], reason: str
) -> None:
    with pytest.raises(PredictionValidationError, match=reason):
        check(with_first(**changes))


def test_warm_up_shots_are_dropped_by_index() -> None:
    block = PLAN.scored_blocks[0]
    (warm_up,) = block.warm_up_ids(FIRST.condition_id)
    extra = replace(FIRST, measurement_id=f"{warm_up}#club_speed", value=1.0)
    records = replace(HELD_OUT, measurements=(extra, *HELD_OUT.measurements))
    assert check(records) == check(HELD_OUT)


def test_kinematics_are_required_for_every_shot() -> None:
    features = dict(HELD_OUT.kinematics)
    features.pop(FIRST.shot_id)
    with pytest.raises(ContractError, match="capture_not_admitted"):
        check(replace(HELD_OUT, kinematics=features))


def test_the_digest_covers_content_and_ignores_order() -> None:
    backwards = replace(HELD_OUT, measurements=HELD_OUT.measurements[::-1])
    assert backwards.digest() == HELD_OUT.digest()
    assert with_first(value=1.0).digest() != HELD_OUT.digest()
    shot = FIRST.shot_id
    moved = dict(HELD_OUT.kinematics) | {
        shot: {n: v + 1.0 for n, v in HELD_OUT.kinematics[shot].items()}
    }
    assert replace(HELD_OUT, kinematics=moved).digest() != HELD_OUT.digest()


def test_roles_and_generated_data() -> None:
    with pytest.raises(SplitLeakError):
        HELD_OUT.require_role(SplitRole.CALIBRATION)
    HELD_OUT.require_measured()
    with pytest.raises(ScoringRefusedError, match="synthetic data"):
        with_first(dataset_id=SYNTHETIC_DATASET_ID).require_measured()


def test_raw_exports_are_hashed_again(tmp_path: Path) -> None:
    with pytest.raises(ScoringRefusedError, match="cannot read"):
        verify_raw_exports(manifest(), tmp_path)
    export = tmp_path / "monitor.csv"
    export.write_bytes(EXPORT)
    verify_raw_exports(manifest(), tmp_path)
    export.write_bytes(EXPORT + b"!")
    with pytest.raises(ScoringRefusedError, match="changed: monitor.csv"):
        verify_raw_exports(manifest(), tmp_path)


def test_the_data_manifest_round_trips_through_its_schema() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    schema = load_schema(STUDY_DATA_SCHEMA_NAME)
    jsonschema.Draft202012Validator.check_schema(schema)
    data = manifest(
        ShotExclusion(FIRST.shot_id, None, "unregistered_shot"),
        ShotExclusion(FIRST.shot_id, "back_spin", "missing_quantity"),
    )
    document = json.loads(json.dumps(data.to_dict()))
    assert StudyDataManifest.from_dict(document) == data
    assert data.counts()["unregistered_shot"] == 1
    for name, value in (("note", "x"), ("exports", [])):
        with pytest.raises(ContractError):
            StudyDataManifest.from_dict(document | {name: value})
