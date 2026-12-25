"""Vocabulary, field checks and digest rules (epic #17175)."""

from __future__ import annotations

import math
from types import MappingProxyType
from typing import Any

import pytest

from src.shared.python.motion_matching.full_body_spec import canonical_sha256
from src.shared.python.prediction_validation import vocabulary as vocab
from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
)

pytestmark = pytest.mark.unit

REQUIRED_QUANTITIES = {
    "club_speed",
    "ball_speed",
    "launch_angle",
    "launch_direction",
    "face_angle",
    "back_spin",
    "side_spin",
    "carry_distance",
    "attack_angle",
    "club_path",
    "dynamic_loft",
    "spin_axis",
}


def test_scored_quantities_match_the_vendored_tools_metrics() -> None:
    schema = pytest.importorskip("shared.python.launch_monitor.schema")
    metrics = schema.METRICS
    for name, unit in vocab.SCORED_QUANTITIES.items():
        assert name in metrics
        assert metrics[name].canonical_unit == unit


def test_scored_quantities_cover_the_contract_and_are_read_only() -> None:
    assert set(vocab.SCORED_QUANTITIES) == REQUIRED_QUANTITIES
    assert isinstance(vocab.SCORED_QUANTITIES, MappingProxyType)


def test_enum_values_are_the_contract_words() -> None:
    assert {t.value for t in vocab.ClaimTier} == {
        "verified",
        "validated",
        "experimental",
    }
    assert [(r.value, r.level) for r in vocab.EvidenceRung] == [
        ("synthetic", 1),
        ("open_data", 2),
        ("bench", 3),
        ("paired_study", 4),
    ]
    assert {v.value for v in vocab.ScorecardVerdict} == {
        "passed",
        "failed",
        "blocked",
        "insufficient_data",
    }
    assert {r.value for r in vocab.SplitRole} == {"calibration", "held_out"}
    assert {s.value for s in vocab.PredictionStatus} == {"predicted", "blocked"}
    assert {vocab.EvidenceRung.PAIRED_STUDY} == vocab.PROMOTING_RUNGS
    assert {
        vocab.AdaptationAssumption.FIXED_HAND_MOTION
    } == vocab.ADMITTED_ADAPTATION_ASSUMPTIONS


@pytest.mark.parametrize(
    "name", ["wrist_torque", "hip_joint_power", "muscle_force", "smash_factor", "", "x"]
)
def test_internal_loads_and_unknown_names_are_never_scorable(name: str) -> None:
    assert not vocab.is_scorable_quantity(name)
    with pytest.raises(ScoringRefusedError):
        vocab.require_scorable(name)


def test_scorable_name_is_returned() -> None:
    assert vocab.is_scorable_quantity("ball_speed")
    assert vocab.require_scorable("ball_speed") == "ball_speed"
    assert not vocab.is_scorable_quantity(None)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, True, "1.0", None])
def test_require_finite_refuses(bad: Any) -> None:
    with pytest.raises(ContractError):
        vocab.require_finite(bad, "x")


def test_require_finite_refuses_an_integer_beyond_float_range() -> None:
    with pytest.raises(ContractError):
        vocab.require_finite(10**400, "x")


@pytest.mark.parametrize(
    ("dataset_id", "expected"),
    [("synthetic", True), (" Synthetic ", True), ("multisense_golf", False)],
)
def test_synthetic_dataset_is_recognised(dataset_id: str, expected: bool) -> None:
    assert vocab.is_synthetic_dataset(dataset_id) is expected


def test_require_finite_folds_negative_zero() -> None:
    assert math.copysign(1.0, vocab.require_finite(-0.0, "x")) == 1.0


@pytest.mark.parametrize("bad", [0, 1.0, True, "2"])
def test_require_count_refuses(bad: Any) -> None:
    with pytest.raises(ContractError):
        vocab.require_count(bad, "n", 1)


@pytest.mark.parametrize("bad", ["", "abc", "0" * 64, "A" * 64, "a" * 64 + "\n", None])
def test_require_sha256_refuses(bad: Any) -> None:
    with pytest.raises(ContractError):
        vocab.require_sha256(bad, "digest")


def test_text_tuple_refuses_a_bare_string() -> None:
    with pytest.raises(ContractError):
        vocab.require_text_tuple("blocked", "blockers")


def test_record_digest_uses_the_house_canonical_hash() -> None:
    document = {"b": [1.5, None], "a": "x"}
    assert vocab.record_digest(document) == canonical_sha256(document)
    assert vocab.record_digest({"a": "x", "b": [1.5, None]}) == canonical_sha256(
        document
    )


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_record_digest_refuses_non_finite_numbers_with_a_pointer(bad: float) -> None:
    with pytest.raises(ContractError, match="/a~1b/1"):
        vocab.record_digest({"a/b": [1.0, bad]})


def test_record_digest_refuses_non_json_values() -> None:
    with pytest.raises(ContractError):
        vocab.record_digest({"a": object()})
