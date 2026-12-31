"""The study-plan draft built from a short description. Nothing is a measurement."""

from __future__ import annotations

from collections import Counter

import pytest

from src.shared.python.prediction_validation.errors import (
    ContractError,
    PreRegistrationError,
)
from src.shared.python.prediction_validation.preregistration import PreRegistration
from src.shared.python.prediction_validation.study_drafting import (
    StudyDescription,
    design_summary,
    draft_plan,
    registration_problem,
)
from tests.unit.prediction_validation.paired_study_fixtures import BENCH, rules

pytestmark = pytest.mark.unit

DIGESTS = {record.shaft_id: record.digest() for record in BENCH}


def described(**changes: object) -> StudyDescription:
    """Return the description of the fixture study."""
    values: dict[str, object] = {
        "study_id": "draft-study",
        "golfers": ("G1",),
        "head_id": "head-1",
        "reference_shaft": "ref",
        "held_out_shafts": ("long", "longer"),
        "calibration_shaft": "short",
        "scored_blocks": 12,
        "calibration_blocks": 2,
        "repeat_blocks": 12,
        "scored_shots": 10,
        "spare_shots": 2,
        "warm_up_shots": 1,
        "instrument_id": "monitor",
        "epoch_ids": ("day-1",),
        "derived_quantities": (),
        "seed": 17187,
    }
    return StudyDescription(**(values | changes))  # type: ignore[arg-type]


def test_the_draft_verifies_and_is_unsigned() -> None:
    document = rules()
    plan = draft_plan(described(), document, DIGESTS)
    plan.verify_against(document)
    assert not plan.is_signed and plan.sign_off.signed_by is None
    assert registration_problem(plan, document) is None
    assert len(plan.scored_blocks) == 12 and len(plan.repeat_blocks) == 12
    assert len(plan.calibration_blocks) == 14


def test_the_same_arguments_give_the_same_plan_and_another_seed_does_not() -> None:
    first, again = (draft_plan(described(), rules(), DIGESTS) for _ in range(2))
    assert first.to_dict() == again.to_dict()
    other = draft_plan(described(seed=1), rules(), DIGESTS)
    assert other.body_digest() != first.body_digest()


def test_the_three_repeat_orders_are_used_equally_often() -> None:
    plan = draft_plan(described(repeat_blocks=15), rules(), DIGESTS)
    orders = Counter(block.shaft_sequence for block in plan.repeat_blocks)
    assert orders == {
        ("ref", "ref", "short"): 5,
        ("short", "ref", "ref"): 5,
        ("ref", "short", "ref"): 5,
    }


def test_repeat_blocks_are_spread_over_the_session_or_collected_first() -> None:
    spread = draft_plan(described(), rules(), DIGESTS)
    kinds = [block.block_id.split("-")[1] for block in spread.blocks]
    assert kinds[:2] == ["cal", "cal"]
    assert kinds[2:] == ["scored", "rep"] * 12 or kinds[2:] == ["rep", "scored"] * 12
    first = draft_plan(described(repeat_placement="first"), rules(), DIGESTS)
    kinds = [block.block_id.split("-")[1] for block in first.blocks]
    assert kinds == ["cal"] * 2 + ["rep"] * 12 + ["scored"] * 12


def test_without_a_calibration_shaft_a_repeat_block_is_two_reference_visits() -> None:
    plan = draft_plan(described(calibration_shaft=None), _unpinned_rules(), {
        shaft: digest for shaft, digest in DIGESTS.items() if shaft != "short"
    })  # fmt: skip
    assert {b.shaft_sequence for b in plan.repeat_blocks} == {("ref", "ref")}
    text = "\n".join(design_summary(plan, _unpinned_rules()))
    assert "advice: without a calibration shaft" in text


def _unpinned_rules() -> PreRegistration:
    """The fixture rules with no split pinned."""
    document = rules().to_dict()
    document["rungs"]["paired_study"]["split_digest"] = None
    document["sign_off"] = dict.fromkeys(document["sign_off"]) | {"status": "draft"}
    return PreRegistration.from_dict(document)


def test_several_epochs_are_consecutive_runs_of_blocks() -> None:
    plan = draft_plan(described(epoch_ids=("am", "pm")), rules(), DIGESTS)
    names = [block.epoch_id for block in plan.blocks]
    assert names == sorted(names) and set(names) == {"am", "pm"}


def test_derived_quantities_are_declared_on_the_instrument() -> None:
    plan = draft_plan(described(derived_quantities=("back_spin",)), rules(), DIGESTS)
    channels = plan.instruments[0].channels
    assert channels["back_spin"].observation == "derived"
    assert channels["club_speed"].observation == "direct"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"repeat_blocks": 14}, "multiple of 3"),
        ({"repeat_blocks": 9}, "min_null_change_degrees_of_freedom is 12"),
        ({"scored_blocks": 11}, "min_units is 24"),
        ({"scored_shots": 9, "spare_shots": 3}, "min_scored_shots is 10"),
        ({"held_out_shafts": ("long",)}, "at least"),
        ({"derived_quantities": ("smash_factor",)}, "smash_factor"),
        ({"epoch_ids": ("a",) * 2}, "epoch"),
        ({"repeat_placement": "last"}, "repeat_placement"),
        ({"calibration_shaft": "ref"}, "ref"),
    ],
)
def test_a_design_that_cannot_work_is_refused(
    changes: dict[str, object], message: str
) -> None:
    with pytest.raises((ContractError, PreRegistrationError), match=message):
        draft_plan(described(**changes), rules(), DIGESTS)


def test_a_shaft_without_a_bench_record_is_refused() -> None:
    with pytest.raises(ContractError, match="longer"):
        draft_plan(
            described(), rules(), {k: v for k, v in DIGESTS.items() if k != "longer"}
        )


def test_too_few_calibration_shots_are_refused() -> None:
    with pytest.raises(ContractError, match="30"):
        draft_plan(described(repeat_blocks=0, calibration_blocks=1), rules(), DIGESTS)


def test_an_unpinned_split_is_the_only_problem_reported() -> None:
    unpinned = _unpinned_rules()
    plan = draft_plan(described(), unpinned, DIGESTS)
    assert "does not pin" in str(registration_problem(plan, unpinned))


def test_a_repeat_block_alone_in_its_epoch_is_planned_and_reported() -> None:
    epochs = tuple(f"e{number:02d}" for number in range(12))
    plan = draft_plan(described(epoch_ids=epochs), rules(), DIGESTS)
    plan.verify_against(rules())
    text = "\n".join(design_summary(plan, rules()))
    assert "golfer G1, epoch e05: one repeat block" in text
    assert "between-block diagnostic" in text
    shared = draft_plan(described(), rules(), DIGESTS)
    assert "one repeat block" not in "\n".join(design_summary(shared, rules()))


def test_an_unscored_quantity_may_be_declared_derived() -> None:
    plan = draft_plan(
        described(derived_quantities=("carry_distance",)), rules(), DIGESTS
    )
    assert plan.instruments[0].channels["carry_distance"].observation == "derived"


def test_the_summary_gives_what_the_lab_schedule_needs() -> None:
    plan = draft_plan(described(), rules(), DIGESTS)
    text = "\n".join(design_summary(plan, rules()))
    assert "golfer G1: 26 blocks" in text
    assert "repeat blocks: 12" in text and "registered minimum 12" in text
    assert "; 0 may be lost" in text and "one lost visit" in text
    assert "not checked by the software" in text
    assert "share a golfer" not in text


@pytest.mark.parametrize(
    ("planned", "spare"),
    # By the minimum of 12 alone 12 of 24 and 24 of 36 would be spare, but a yield of
    # 0.8 needs 20 and 29 of them.
    [(12, 0), (15, 3), (24, 4), (36, 7)],
)
def test_the_spare_repeat_blocks_respect_the_registered_yield(
    planned: int, spare: int
) -> None:
    plan = draft_plan(described(repeat_blocks=planned), rules(), DIGESTS)
    text = "\n".join(design_summary(plan, rules()))
    assert f"; {spare} may be lost before a quantity is blocked" in text
    assert ("one lost visit" in text) is (spare == 0)
