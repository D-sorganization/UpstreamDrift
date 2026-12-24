"""Cross-engine comparison is verification only (epic #17175, issue #17182)."""

from __future__ import annotations

import copy
import inspect
import json
from typing import Any

import pytest

from src.shared.python.prediction_validation import cross_engine
from src.shared.python.prediction_validation.cross_engine import (
    AgreementTolerance,
    ComparisonStatus,
    CrossEngineComparison,
    compare_predicted_changes,
)
from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.receipt import (
    PredictedChange,
    PredictionReceipt,
)
from src.shared.python.prediction_validation.vocabulary import SCORED_QUANTITIES
from tests.unit.prediction_validation.test_claim_record import claim
from tests.unit.prediction_validation.test_intervention import spec

pytestmark = pytest.mark.unit


def receipt(plant_id: str, intervention: Any = None, **changes: float) -> Any:
    """Return a predicted receipt of ``plant_id`` with the given changes."""
    values = changes or {"club_speed": 0.5}
    return PredictionReceipt(
        status="predicted",
        intervention=intervention or spec(),
        plant_id=plant_id,
        plant_version="1",
        adaptation_assumption="fixed_hand_motion",
        parameter_source="declared_prior",
        calibration_digest=None,
        changes=tuple(
            PredictedChange(
                quantity=name,
                unit=SCORED_QUANTITIES[name],
                baseline_value=40.0,
                predicted_value=40.0 + value,
                change=(40.0 + value) - 40.0,
                expected_interval=(value - 1.0, value + 1.0),
                predictive_interval=None,
                interval_level=0.9,
                historical_error=None,
            )
            for name, value in values.items()
        ),
        claims=tuple(claim(quantity=name) for name in values),
        blockers=(),
        stages=(),
        seed=1,
        n_samples=10,
        interval_level=0.9,
        noise_model=None,
    )


def blocked(plant_id: str, intervention: Any = None) -> PredictionReceipt:
    """Return a blocked receipt of ``plant_id``."""
    return PredictionReceipt.blocked(
        intervention=intervention or spec(),
        plant_id=plant_id,
        plant_version="1",
        blockers=["open prerequisite F1", "open prerequisite F2"],
    )


def tolerance(
    quantity: str = "club_speed",
    absolute: float | None = 0.1,
    relative: float | None = None,
) -> AgreementTolerance:
    """Return a tolerance, absolute 0.1 by default."""
    return AgreementTolerance(quantity, absolute, relative)


def compare(*receipts: Any, **tolerance_fields: Any) -> CrossEngineComparison:
    """Compare ``receipts`` under one club-speed tolerance."""
    return compare_predicted_changes(receipts, [tolerance(**tolerance_fields)])


@pytest.mark.parametrize(
    "receipts",
    [
        (),
        (receipt("a"),),
        (receipt("a"), receipt("a", club_speed=0.6)),
        (receipt("a"), receipt("b"), receipt("b")),
        (receipt("a"), receipt("b", spec(intervention_id="other"))),
        (receipt("a"), blocked("b", spec(intervention_id="other"))),
        (receipt("a"), blocked("b", spec(adaptation_assumption="reoptimized"))),
        (receipt("a"), "not a receipt"),
    ],
)
def test_refuses_receipts_that_do_not_answer_one_question(receipts: tuple) -> None:
    with pytest.raises(ContractError):
        compare_predicted_changes(receipts, [tolerance()])


def test_mixed_adaptation_assumptions_are_named() -> None:
    other = blocked("b", spec(adaptation_assumption="fixed_joint_torques"))
    with pytest.raises(ContractError, match="adaptation assumption"):
        compare(receipt("a"), other)


@pytest.mark.parametrize(
    "arguments",
    [
        ("club_speed", None, None),
        ("club_speed", 0.0, None),
        ("club_speed", 0.0, 0.0),
        ("club_speed", -0.1, 0.5),
        ("club_speed", float("inf"), None),
        ("club_speed", None, float("nan")),
        ("wrist_torque", 1.0, None),
    ],
)
def test_tolerance_refuses(arguments: tuple) -> None:
    with pytest.raises(ContractError):
        AgreementTolerance(*arguments)


def test_duplicate_tolerance_is_refused() -> None:
    with pytest.raises(ContractError):
        compare_predicted_changes(
            [receipt("a"), receipt("b")], [tolerance(), tolerance(absolute=9.0)]
        )


def test_agreement_within_absolute_tolerance() -> None:
    result = compare(receipt("a"), receipt("b", club_speed=0.55), relative=0.5)
    assert result.status is ComparisonStatus.AGREE
    (row,) = result.rows
    assert dict(row.changes) == pytest.approx({"a": 0.5, "b": 0.55})
    assert row.spread == pytest.approx(0.05)
    assert row.largest_pairwise_difference == row.spread
    assert row.reference_magnitude == pytest.approx(0.525)
    assert row.agrees and row.rule == "absolute"


def test_agreement_by_the_relative_rule_only() -> None:
    result = compare(receipt("a"), receipt("b", club_speed=0.75), relative=0.5)
    (row,) = result.rows
    assert row.spread > 0.1
    assert result.status is ComparisonStatus.AGREE and row.rule == "relative"


def test_reference_is_the_mean_absolute_change() -> None:
    result = compare(receipt("a"), receipt("b", club_speed=-0.5), relative=0.5)
    assert result.rows[0].reference_magnitude == pytest.approx(0.5)
    assert result.status is ComparisonStatus.DISAGREE


def test_disagreement_is_reported_with_numbers() -> None:
    result = compare(
        receipt("a"), receipt("b", club_speed=0.9), receipt("c"), relative=0.1
    )
    assert result.status is ComparisonStatus.DISAGREE
    document = result.to_dict()
    assert document["rows"][0]["spread"] == pytest.approx(0.4)
    assert document["rows"][0]["agrees"] is False
    assert document["rows"][0]["rule"] is None
    assert set(document["rows"][0]["changes"]) == {"a", "b", "c"}


def test_one_disagreeing_quantity_decides_the_status() -> None:
    result = compare_predicted_changes(
        [
            receipt("a", club_speed=0.5, ball_speed=1.0),
            receipt("b", club_speed=0.5, ball_speed=3.0),
        ],
        [tolerance(), tolerance("ball_speed")],
    )
    assert [row.agrees for row in result.rows] == [False, True]
    assert result.status is ComparisonStatus.DISAGREE


def test_blocked_receipt_blocks_and_leaves_no_numbers() -> None:
    result = compare(receipt("a"), blocked("b"))
    assert result.status is ComparisonStatus.BLOCKED
    assert result.blockers == (
        "b: open prerequisite F1",
        "b: open prerequisite F2",
    )
    document = result.to_dict()
    assert document["rows"] == [] and document["not_compared"] == []
    assert "spread" not in json.dumps(document)
    assert CrossEngineComparison.from_dict(document) == result


def test_not_compared_quantities_are_listed_with_reasons() -> None:
    result = compare_predicted_changes(
        [
            receipt("a", club_speed=0.5, ball_speed=1.0, back_spin=2.0),
            receipt("b", club_speed=0.5, ball_speed=1.0),
        ],
        [tolerance(), tolerance("carry_distance")],
    )
    reasons = {item.quantity: item.reason for item in result.not_compared}
    assert set(reasons) == {"back_spin", "ball_speed", "carry_distance"}
    assert "not predicted by b" in reasons["back_spin"]
    assert "no tolerance" in reasons["back_spin"]
    assert reasons["ball_speed"] == "no tolerance declared"
    assert reasons["carry_distance"] == "not predicted by a, b"
    assert [row.quantity for row in result.rows] == ["club_speed"]


def test_nothing_comparable_is_blocked_not_agreement() -> None:
    result = compare_predicted_changes([receipt("a"), receipt("b")], [])
    assert result.status is ComparisonStatus.BLOCKED
    assert result.rows == () and result.blockers
    assert [item.quantity for item in result.not_compared] == ["club_speed"]


def test_round_trip_digest_and_symmetry() -> None:
    receipts = [receipt("a"), receipt("b", club_speed=0.6), receipt("c")]
    tolerances = [tolerance(), tolerance("ball_speed")]
    result = compare_predicted_changes(receipts, tolerances)
    reversed_result = compare_predicted_changes(receipts[::-1], tolerances[::-1])
    assert reversed_result == result
    assert reversed_result.digest() == result.digest()
    document = json.loads(json.dumps(result.to_dict()))
    assert document["schema"] == "ud-prediction-cross-engine/v1"
    restored = CrossEngineComparison.from_dict(document)
    assert restored == result
    assert restored.digest() == result.digest()
    assert hash(restored) == hash(result)
    assert [plant.receipt_digest for plant in restored.plants] == [
        item.digest() for item in receipts
    ]


def test_never_promotes_a_tier() -> None:
    for result in (
        compare(receipt("a"), receipt("b")),
        compare(receipt("a"), blocked("b")),
    ):
        assert result.claim_effect == "verification_only"
        assert result.promotes_tier is False
        assert result.supported_claims == ()


def _set(path: tuple, value: Any) -> Any:
    def tamper(document: dict[str, Any]) -> None:
        node: Any = document
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value

    return tamper


@pytest.mark.parametrize(
    "tamper",
    [
        _set(("claim_effect",), "promotes"),
        _set(("promotes_tier",), True),
        _set(("promotes_tier",), 0),
        _set(("supported_claims",), [claim().to_dict()]),
        _set(("supported_claims",), None),
        _set(("schema",), "ud-prediction-cross-engine/v2"),
        _set(("status",), "agree"),
        _set(("rows", 0, "agrees"), True),
        _set(("rows", 0, "rule"), "absolute"),
        _set(("rows", 0, "spread"), 0.0),
        _set(("rows", 0, "changes"), {"a": 0.5}),
        _set(("rows",), []),
        _set(("blockers",), ["b: something"]),
        _set(("plants",), []),
        _set(("extra",), 1),
    ],
)
def test_from_dict_refuses_tampered_documents(tamper: Any) -> None:
    honest = compare(receipt("a"), receipt("b", club_speed=0.9)).to_dict()
    document = copy.deepcopy(honest)
    tamper(document)
    with pytest.raises(ContractError):
        CrossEngineComparison.from_dict(document)


def test_module_has_no_route_to_a_claim() -> None:
    source = inspect.getsource(cross_engine)
    assert "ClaimRecord" not in source
    assert "with_promoted_claims" not in source


@pytest.mark.parametrize("relative", [1.0, 2.0, 5.0])
def test_a_relative_tolerance_that_could_accept_opposite_signs_is_refused(
    relative: float,
) -> None:
    """Mixed signs give a spread of at least the mean absolute change."""
    with pytest.raises(ContractError, match="relative tolerance must be below"):
        AgreementTolerance("club_speed", relative=relative)


def test_opposite_signs_never_agree_by_the_relative_rule() -> None:
    result = compare(
        receipt("a", club_speed=0.5), receipt("b", club_speed=-0.5), relative=0.999
    )
    assert result.status is ComparisonStatus.DISAGREE
