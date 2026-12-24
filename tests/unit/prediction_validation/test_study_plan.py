"""Study plan: structure, minimums and signature (epic #17175, MPL-12)."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.prediction_validation.errors import (
    ContractError,
    PredictionValidationError,
    PreRegistrationError,
)
from src.shared.python.prediction_validation.preregistration import (
    load_preregistration,
)
from src.shared.python.prediction_validation.schema_validation import load_schema
from src.shared.python.prediction_validation.study_plan import (
    STUDY_PLAN_SCHEMA_NAME,
    StudyPlan,
    load_study_plan,
    paired_split,
    signed_study_plan,
)
from src.shared.python.prediction_validation.vocabulary import SplitRole
from tests.unit.prediction_validation.scoring_fixtures import (
    N_BLOCKS,
    SPLIT,
    registration,
    study_plan,
)
from tests.unit.prediction_validation.study_fixtures import plan_document, sign_plan

pytestmark = pytest.mark.unit

RULES = registration()
Edit = Callable[[dict[str, Any]], object]


def draft(*edits: Edit) -> dict[str, Any]:
    """Return the fixture plan as an unsigned document with ``edits`` applied."""
    document = copy.deepcopy(study_plan(RULES).to_dict())
    document["sign_off"] = dict.fromkeys(document["sign_off"]) | {"status": "draft"}
    for edit in edits:
        edit(document)
    return document


def put(*path: Any, value: Any) -> Edit:
    """Return an edit that sets one value."""

    def edit(document: Any) -> None:
        """Set the value at ``path``."""
        for key in path[:-1]:
            document = document[key]
        document[path[-1]] = value

    return edit


def test_schema_is_valid_and_the_plan_round_trips(tmp_path: Path) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    schema = load_schema(STUDY_PLAN_SCHEMA_NAME)
    jsonschema.Draft202012Validator.check_schema(schema)
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(study_plan(RULES).to_dict()), encoding="utf-8")
    plan = load_study_plan(path, RULES)
    assert plan == study_plan(RULES)
    assert plan.is_signed
    path.write_text(json.dumps(draft()), encoding="utf-8")
    assert not load_study_plan(path, RULES).is_signed


def test_derived_design() -> None:
    plan = study_plan(RULES)
    assert plan.reference_shaft_id == "stiff"
    assert len(plan.scored_blocks) == N_BLOCKS
    assert [b.block_id for b in plan.repeat_blocks] == ["cal-0", "cal-1"]
    assert plan.planned_units == N_BLOCKS * len(plan.held_out_shaft_ids) == 40
    assert {plan.role_of(b) for b in plan.calibration_blocks} == {SplitRole.CALIBRATION}
    for name in (*plan.golfers, plan.head_id, *(s.shaft_id for s in plan.shafts)):
        assert name in plan.population


def test_shot_ids_count_warm_up_and_escape_names() -> None:
    document = draft()
    for block in document["blocks"]:
        block["shots_per_shaft"], block["warm_up_shots"] = 12, 2
    document["block_order_digest"] = _digest_of(document)
    block = StudyPlan.from_dict(document).blocks[0]
    assert block.shot_ids("a/b")[0] == "cal-0/a%2Fb/002"
    assert len(block.shot_ids("stiff")) == 10
    assert block.warm_up_ids("stiff") == ("cal-0/stiff/000", "cal-0/stiff/001")


def _digest_of(document: dict[str, Any]) -> str:
    """Return the block-order digest of the edited fixture plan."""
    return plan_document(
        document["preregistration_digest"],
        ("club_speed",),
        shafts={s["shaft_id"]: s["role"] for s in document["shafts"]},
        scored_blocks=[("S1", f"block-{i}") for i in range(N_BLOCKS)],
        calibration_blocks=[("S1", "cal-0")],
        shots=10,
        warm_up=2,
        protocol_id="fixture-shaft-v1",
    )["block_order_digest"]


def test_the_split_digest_does_not_depend_on_the_cited_document() -> None:
    # The document pins this digest and the plan cites the document.
    other = StudyPlan.from_dict(draft(put("preregistration_digest", value="1" * 64)))
    plan = study_plan(RULES)
    assert other.body_digest() != plan.body_digest()
    assert other.split.split_digest == plan.split.split_digest == SPLIT.split_digest
    assert paired_split(plan.golfers, plan.shafts) == plan.split


def _swap_first_scored_order(document: dict[str, Any]) -> None:
    sequence = document["blocks"][2]["shaft_sequence"]
    sequence[0], sequence[1] = sequence[1], sequence[0]


def _resume_epoch(document: dict[str, Any]) -> None:
    document["epochs"].append({"epoch_id": "epoch-2", "instrument_id": "monitor"})
    document["blocks"][4]["epoch_id"] = "epoch-2"


def _second_reference(document: dict[str, Any]) -> None:
    document["shafts"][1]["role"] = "reference"


REFUSED: dict[str, tuple[Edit, str]] = {
    "unknown field": (put("extra", value=1), "extra"),
    "unknown nested field": (put("blocks", 0, "note", value="x"), "note"),
    "held-out shaft without a bench digest": (
        lambda d: d["shafts"][1].pop("bench_record_digest"),
        "bench_record_digest",
    ),
    "null bench digest": (put("shafts", 1, "bench_record_digest", value=None), ""),
    "block in two epochs": (
        put("blocks", 2, "epoch_id", value=["epoch-1", "epoch-2"]),
        "epoch_id",
    ),
    "epoch that resumes": (_resume_epoch, "consecutive"),
    "unknown epoch": (put("blocks", 2, "epoch_id", value="epoch-9"), "disagree"),
    "unknown instrument": (
        put("epochs", 0, "instrument_id", value="other"),
        "unknown instrument",
    ),
    "unknown golfer": (put("blocks", 2, "golfer_id", value="S9"), "unknown golfer"),
    "unknown shaft": (put("blocks", 0, "shaft_sequence", value=["x"]), "unknown shaft"),
    "two reference shafts": (_second_reference, "exactly one reference"),
    "repeated block": (put("blocks", 1, "block_id", value="cal-0"), "repeated"),
    "another shaft order": (_swap_first_scored_order, "randomisation seed"),
    "another seed": (put("randomisation_seed", value=1), "randomisation seed"),
    "another order digest": (
        put("block_order_digest", value="1" * 64),
        "block_order_digest",
    ),
    "too few shots for scoring": (
        put("scored_shots_per_shaft", value=11),
        "fewer than the 11",
    ),
    "noise without a source": (
        put("instruments", 0, "channels", "club_speed", "shot_sd", value=0.5),
        "shot_sd_source",
    ),
    "no calibration": (lambda d: d["blocks"].__delitem__(slice(0, 2)), "calibration"),
}


@pytest.mark.parametrize("name", REFUSED)
def test_malformed_plans_are_refused(name: str) -> None:
    edit, reason = REFUSED[name]
    with pytest.raises(ContractError, match=reason):
        StudyPlan.from_dict(draft(edit))


def _one_repeat_block(document: dict[str, Any]) -> None:
    del document["blocks"][1]


def _undescribed(document: dict[str, Any]) -> None:
    channels = document["instruments"][0]["channels"]
    channels["ball_speed"] = channels.pop("club_speed")


@pytest.mark.parametrize(
    ("edit", "reason"),
    [
        (put("preregistration_digest", value="1" * 64), "another pre-registration"),
        (put("protocol_id", value="other"), "another pre-registration"),
        (_one_repeat_block, "degrees_of_freedom is 2, planned 1"),
        (put("scored_shots_per_shaft", value=9), "min_scored_shots is 10, planned 9"),
        (_undescribed, "does not say how it reports"),
    ],
)
def test_plans_that_break_the_registered_rules_are_refused(
    edit: Edit, reason: str
) -> None:
    plan = StudyPlan.from_dict(sign_plan(draft(edit)))
    with pytest.raises(PreRegistrationError, match=reason):
        plan.verify_against(RULES)


@pytest.mark.parametrize(
    ("edits", "reason"),
    [
        ({"rungs__paired_study__min_units": 41}, "min_units is 41, planned 40"),
        ({"rungs__paired_study__min_clusters": 9}, "min_clusters is 9, planned 8"),
        ({"rungs__paired_study__split_digest": None}, "does not pin"),
        ({"rungs__paired_study__split_digest": "1" * 64}, "not the one"),
        ({"rungs__paired_study__cluster": "subject"}, "clustered by 'block'"),
    ],
)
def test_registered_minimums_split_and_cluster_bind(
    edits: dict[str, Any], reason: str
) -> None:
    rules = registration(**edits)
    with pytest.raises(PreRegistrationError, match=reason):
        study_plan(rules).verify_against(rules)


def test_the_draft_document_accepts_exactly_its_own_minimums() -> None:
    rules = load_preregistration()
    rung = rules.rungs["paired_study"]
    checks = study_plan(RULES).minimums(rules).checks
    required = {check.name: check.required for check in checks}
    freedom = "min_null_change_degrees_of_freedom"
    assert required == {
        "min_units": rung.min_units,
        "min_clusters": rung.min_clusters,
        freedom: getattr(rules.paired_study, freedom),
        "min_scored_shots": rules.paired_study.min_scored_shots,
    }


def test_an_edit_after_signing_is_refused() -> None:
    document = study_plan(RULES).to_dict()
    document["head_id"] = "head-2"
    with pytest.raises(PreRegistrationError, match="body changed"):
        StudyPlan.from_dict(document).verify_against(RULES)
    with pytest.raises(PreRegistrationError, match="not signed"):
        StudyPlan.from_dict(draft()).require_signed()
    with pytest.raises(PredictionValidationError):
        signed_study_plan(draft(), signed_by="Rowan Achterberg", signed_on="soon")
