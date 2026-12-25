"""Split determinism, disjointness and leak refusal (epic #17175)."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pytest

from src.shared.python.prediction_validation.errors import (
    ContractError,
    SplitLeakError,
)
from src.shared.python.prediction_validation.split import (
    SplitPlan,
    assert_disjoint,
    assert_no_duplicate_content,
    build_split,
    declared_split,
    verify_plan,
)
from src.shared.python.prediction_validation.vocabulary import SplitRole

pytestmark = pytest.mark.unit

UNITS = {f"S{s}": [f"S{s}-u{u}" for u in range(4 + s)] for s in range(5)}
MODES = ["within_subject", "by_subject"]


def split(units: Any = UNITS, **changes: Any) -> SplitPlan:
    settings = {"held_out_fraction": 0.3, "seed": 7, "mode": "within_subject"}
    return build_split(units, **(settings | changes))


def content(plan: SplitPlan) -> dict[str, str]:
    """Return a distinct content digest per unit."""
    return {
        unit: hashlib.sha256(unit.encode()).hexdigest()
        for unit in (*plan.calibration_ids, *plan.held_out_ids)
    }


@pytest.mark.parametrize("mode", MODES)
def test_plan_ignores_input_order(mode: str) -> None:
    reference = split(mode=mode)
    rng = np.random.default_rng(11)
    for _ in range(10):
        subjects = [str(s) for s in rng.permutation(list(UNITS))]
        shuffled = {s: [str(u) for u in rng.permutation(UNITS[s])] for s in subjects}
        plan = split(shuffled, mode=mode)
        assert plan == reference
        assert plan.split_digest == reference.split_digest


@pytest.mark.parametrize("mode", MODES)
def test_plan_covers_every_unit_once(mode: str) -> None:
    plan = split(mode=mode)
    assert_disjoint(plan)
    everything = sorted(unit for ids in UNITS.values() for unit in ids)
    assert sorted((*plan.calibration_ids, *plan.held_out_ids)) == everything


def test_within_subject_holds_out_the_first_in_hash_order() -> None:
    plan = split()
    for ids in UNITS.values():
        ordered = sorted(ids, key=lambda u: hashlib.sha256(f"7:{u}".encode()).digest())
        count = -(-3 * len(ids) // 10)
        assert set(plan.held_out_ids) & set(ids) == set(ordered[:count])


def test_by_subject_holds_out_whole_subjects() -> None:
    plan = split(mode="by_subject")
    held = [s for s, ids in UNITS.items() if set(ids) <= set(plan.held_out_ids)]
    assert len(held) == 2  # ceil(0.3 * 5)
    assert set(plan.held_out_ids) == {unit for s in held for unit in UNITS[s]}


def test_digest_depends_on_every_setting() -> None:
    digests = {
        split().split_digest,
        split(seed=8).split_digest,
        split(held_out_fraction=0.31).split_digest,
        split(mode="by_subject").split_digest,
    }
    assert len(digests) == 4


@pytest.mark.parametrize(
    ("fraction", "n_units", "expected"),
    [
        (0.07, 100, 7),  # 0.07 * 100 is 7.000000000000001 in floats
        (0.5, 2, 1),
        (0.3, 2, 1),
        (1e-9, 5, 1),
        (0.8, 5, 4),
    ],
)
def test_held_out_count(fraction: float, n_units: int, expected: int) -> None:
    units = {"S": [f"u{i}" for i in range(n_units)]}
    assert len(split(units, held_out_fraction=fraction).held_out_ids) == expected


@pytest.mark.parametrize(
    ("units", "changes"),
    [
        (UNITS, {"held_out_fraction": 0.0}),
        (UNITS, {"held_out_fraction": 1.0}),
        (UNITS, {"held_out_fraction": float("nan")}),
        (UNITS, {"held_out_fraction": 0.9}),
        (UNITS, {"seed": -1}),
        (UNITS, {"seed": 1.5}),
        (UNITS, {"mode": "random"}),
        ({}, {}),
        ({"A": ["a"], "B": ["b", "c"]}, {}),
        ({"A": []}, {}),
        ({"A": []}, {"mode": "by_subject"}),
        ({"A": ["a", "b"]}, {"mode": "by_subject"}),
        ({"A": ["a", "a"]}, {}),
        ({"A": ["a", "b"], "B": ["b", "c"]}, {}),
        ({"A": "ab"}, {}),
        ({"A": ["a", " "]}, {}),
    ],
)
def test_unusable_inputs_are_refused(units: Any, changes: dict[str, Any]) -> None:
    with pytest.raises(ContractError):
        split(units, **changes)


def test_overlapping_roles_are_refused() -> None:
    with pytest.raises(SplitLeakError, match="b"):
        SplitPlan(("a", "b"), ("b", "c"), split().mode, 7, 0.3)


def test_role_of() -> None:
    plan = split()
    assert plan.role_of(plan.held_out_ids[0]) is SplitRole.HELD_OUT
    assert plan.role_of(plan.calibration_ids[0]) is SplitRole.CALIBRATION
    with pytest.raises(ContractError, match="not part"):
        plan.role_of("elsewhere")


def test_content_shared_across_roles_is_refused() -> None:
    plan = split()
    digests = content(plan)
    assert_no_duplicate_content(plan, digests)
    first, second = plan.calibration_ids[:2]
    assert_no_duplicate_content(plan, digests | {first: digests[second]})
    held = plan.held_out_ids[0]
    with pytest.raises(SplitLeakError, match="same content"):
        assert_no_duplicate_content(plan, digests | {held: digests[first]})


@pytest.mark.parametrize("role", ["calibration_ids", "held_out_ids"])
def test_unit_without_valid_content_digest_is_refused(role: str) -> None:
    plan = split()
    unit = getattr(plan, role)[0]
    digests = content(plan)
    with pytest.raises(ContractError):
        assert_no_duplicate_content(plan, digests | {unit: "0" * 64})
    del digests[unit]
    with pytest.raises(SplitLeakError, match="without a content digest"):
        assert_no_duplicate_content(plan, digests)


@pytest.mark.parametrize("mode", MODES)
def test_recorded_plan_verifies_after_a_round_trip(mode: str) -> None:
    plan = split(mode=mode)
    restored = SplitPlan.from_dict(json.loads(json.dumps(plan.to_dict())))
    assert restored == plan
    assert restored.split_digest == plan.split_digest
    verify_plan(restored, UNITS)


def test_hand_edited_plan_is_refused() -> None:
    document = split().to_dict()
    calibration, held = document["calibration_ids"], document["held_out_ids"]
    calibration[0], held[0] = held[0], calibration[0]
    with pytest.raises(SplitLeakError, match="differs"):
        verify_plan(SplitPlan.from_dict(document), UNITS)


def test_plan_with_changed_settings_or_units_is_refused() -> None:
    reseeded = SplitPlan.from_dict(split().to_dict() | {"seed": 8})
    with pytest.raises(SplitLeakError, match="differs"):
        verify_plan(reseeded, UNITS)
    dropped = split().to_dict()
    del dropped["calibration_ids"][0]
    with pytest.raises(SplitLeakError, match="differs"):
        verify_plan(SplitPlan.from_dict(dropped), UNITS)


def test_declared_split_states_its_membership_without_a_seed() -> None:
    plan = declared_split(["s:a"], ["s:c", "s:b"])
    assert plan.mode == "declared_by_design"
    assert (plan.seed, plan.held_out_fraction) == (None, None)
    assert plan.role_of("s:b") is SplitRole.HELD_OUT
    assert plan == declared_split(["s:a"], ["s:b", "s:c"])
    assert plan.split_digest != declared_split(["s:a"], ["s:b"]).split_digest
    assert SplitPlan.from_dict(json.loads(json.dumps(plan.to_dict()))) == plan
    with pytest.raises(SplitLeakError):
        declared_split(["s:a"], ["s:a", "s:b"])


def test_declared_split_cannot_pass_as_a_hash_split() -> None:
    with pytest.raises(ContractError):
        split(mode="declared_by_design")
    with pytest.raises(ContractError):
        verify_plan(declared_split(["S1-u0"], ["S1-u1"]), UNITS)
