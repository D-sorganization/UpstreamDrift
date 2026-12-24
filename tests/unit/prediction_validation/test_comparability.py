"""Comparability is decided from metadata alone (epic #17175, MPL-12)."""

from __future__ import annotations

import typing
from dataclasses import fields, replace
from typing import Any

import pytest

from src.shared.python.prediction_validation.comparability import (
    ExcludedPair,
    ExclusionCode,
    PairMetadata,
    VisitMetadata,
    count_by_code,
    exclusion_code,
)
from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.study_plan import Observation
from src.shared.python.prediction_validation.vocabulary import PredictionStatus

pytestmark = pytest.mark.unit

VISIT = VisitMetadata(10, False, frozenset({"e1"}), frozenset({"monitor"}))
PAIR = PairMetadata(
    receipt_status=PredictionStatus.PREDICTED,
    has_bench_record=True,
    observation=Observation.DIRECT,
    epoch_id="e1",
    instrument_id="monitor",
    shots_needed=10,
    reference=VISIT,
    held_out=VISIT,
)
CASES: list[tuple[dict[str, Any], ExclusionCode]] = [
    ({"receipt_status": PredictionStatus.BLOCKED}, ExclusionCode.STATUS_NOT_USABLE),
    ({"has_bench_record": False}, ExclusionCode.MISSING_BENCH_RECORD),
    ({"observation": Observation.DERIVED}, ExclusionCode.DERIVED_QUANTITY),
]
VISIT_CASES: list[tuple[dict[str, Any], ExclusionCode]] = [
    ({"is_ambiguous": True}, ExclusionCode.AMBIGUOUS_SHOT_MATCH),
    ({"epoch_ids": frozenset({"e1", "e2"})}, ExclusionCode.EPOCH_CROSSING),
    ({"instrument_ids": frozenset({"radar"})}, ExclusionCode.EPOCH_CROSSING),
    ({"n_valid": 9}, ExclusionCode.TOO_FEW_VALID_SHOTS),
]


def test_a_clean_pair_is_comparable() -> None:
    assert exclusion_code(PAIR) is None


@pytest.mark.parametrize(("changes", "code"), CASES)
def test_pair_reasons(changes: dict[str, Any], code: ExclusionCode) -> None:
    assert exclusion_code(replace(PAIR, **changes)) is code


@pytest.mark.parametrize("side", ["reference", "held_out"])
@pytest.mark.parametrize(("changes", "code"), VISIT_CASES)
def test_visit_reasons(side: str, changes: dict[str, Any], code: ExclusionCode) -> None:
    visit = replace(VISIT, **changes)
    assert exclusion_code(replace(PAIR, **{side: visit})) is code


def test_every_code_is_reachable_and_counted() -> None:
    assert {code for _, code in (*CASES, *VISIT_CASES)} == set(ExclusionCode)
    pair = ExcludedPair("G1", "b1", "long", "club_speed", ExclusionCode.EPOCH_CROSSING)
    counts = count_by_code([pair, pair])
    assert counts[ExclusionCode.EPOCH_CROSSING] == 2
    assert sum(counts.values()) == 2 and set(counts) == set(ExclusionCode)
    with pytest.raises(ContractError):
        replace(pair, code="looks_wrong")


def test_no_metadata_field_can_carry_an_outcome() -> None:
    # A measured value or a residual is a float; no field admits one.
    for record in (PairMetadata, VisitMetadata):
        types = typing.get_type_hints(record)
        assert {f.name for f in fields(record)} == set(types)
        assert float not in types.values() and Any not in types.values()
