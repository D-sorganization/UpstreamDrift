"""Fail-closed invariants of the prediction receipt (epic #17175)."""

from __future__ import annotations

import inspect
import json
import math
from dataclasses import replace
from typing import Any

import pytest
from src.shared.python.prediction_validation import receipt as receipt_module
from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.receipt import (
    HistoricalError,
    NoiseModel,
    PredictedChange,
    PredictionReceipt,
    PromotionEvidence,
    StageProvenance,
)
from src.shared.python.prediction_validation.schema_validation import load_schema
from src.shared.python.prediction_validation.vocabulary import EvidenceRung

from tests.unit.prediction_validation.test_claim_record import VALIDATED, claim
from tests.unit.prediction_validation.test_intervention import spec

pytestmark = pytest.mark.unit

DIGEST = "ab" * 32
STAGE = StageProvenance("shaft", "manufactured", "1", DIGEST, "")
NO_OP = spec(intervention_condition={"stiffness_scale": 1.0, "mass_kg": 0.06})


def change(**changes: Any) -> PredictedChange:
    """Return a club-speed change of 0.5 m/s with ``changes`` applied."""
    fields: dict[str, Any] = {
        "quantity": "club_speed",
        "unit": "m/s",
        "baseline_value": 45.0,
        "predicted_value": 45.5,
        "change": 0.5,
        "expected_interval": (0.3, 0.7),
        "predictive_interval": (-0.5, 1.5),
        "interval_level": 0.9,
        "historical_error": HistoricalError(DIGEST, EvidenceRung.OPEN_DATA, 0.4, 12),
    }
    return PredictedChange(**(fields | changes))


def predicted_fields(**changes: Any) -> dict[str, Any]:
    """Return constructor arguments of a valid predicted receipt."""
    fields: dict[str, Any] = {
        "status": "predicted",
        "intervention": spec(),
        "plant_id": "manufactured",
        "plant_version": "1",
        "adaptation_assumption": "fixed_hand_motion",
        "parameter_source": "least_squares_fit",
        "calibration_digest": DIGEST,
        "changes": (change(),),
        "claims": (claim(),),
        "blockers": (),
        "stages": (STAGE,),
        "seed": 7,
        "n_samples": 200,
        "interval_level": 0.9,
        "noise_model": NoiseModel(10, 10, {"club_speed": 0.5}),
    }
    return fields | changes


def predicted(**changes: Any) -> PredictionReceipt:
    """Return a predicted receipt with ``changes`` applied."""
    return PredictionReceipt(**predicted_fields(**changes))


def blocked_receipt() -> PredictionReceipt:
    """Return a blocked receipt."""
    return PredictionReceipt.blocked(
        intervention=spec(adaptation_assumption="reoptimized"),
        plant_id="manufactured",
        plant_version="1",
        blockers=["adaptation assumption not admitted"],
        stages=[STAGE],
    )


def promoted_receipt() -> PredictionReceipt:
    """Return a receipt with a validated claim and its promotion evidence."""
    return promoted(predicted())


def promoted(receipt: PredictionReceipt, **changes: Any) -> PredictionReceipt:
    """Write a promotion by hand, which any caller can do."""
    fields: dict[str, Any] = {
        "claims": (claim(**VALIDATED),),
        "scorecard_digest": DIGEST,
        "evidence_rung": EvidenceRung.PAIRED_STUDY,
    } | changes
    evidence = PromotionEvidence(fields["scorecard_digest"], fields["evidence_rung"])
    return replace(receipt, claims=tuple(fields["claims"]), promotion=evidence)


@pytest.mark.parametrize("build", [predicted, blocked_receipt, promoted_receipt])
def test_round_trip(build: Any) -> None:
    receipt = build()
    restored = PredictionReceipt.from_dict(json.loads(json.dumps(receipt.to_dict())))
    assert restored == receipt
    assert restored.digest() == receipt.digest()
    assert hash(restored) == hash(receipt)


def test_blocked_receipt_has_no_numbers() -> None:
    document = blocked_receipt().to_dict()
    assert document["status"] == "blocked"
    assert document["changes"] == [] and document["claims"] == []
    for name in ("seed", "n_samples", "interval_level", "noise_model", "promotion"):
        assert document[name] is None


@pytest.mark.parametrize(
    "extra",
    [
        {"changes": (change(),)},
        {"claims": (claim(),)},
        {"blockers": ()},
        {"blockers": ("",)},
        {"blockers": "one string"},
        {"seed": 1},
        {"n_samples": 10},
        {"interval_level": 0.9},
        {"noise_model": NoiseModel(2, 2, {"club_speed": 0.5})},
        {"promotion": PromotionEvidence(DIGEST, EvidenceRung.PAIRED_STUDY)},
    ],
)
def test_blocked_receipt_refuses(extra: dict[str, Any]) -> None:
    fields = predicted_fields(
        status="blocked",
        changes=(),
        claims=(),
        blockers=("open prerequisite",),
        seed=None,
        n_samples=None,
        interval_level=None,
        noise_model=None,
    )
    assert PredictionReceipt(**fields).status == "blocked"
    with pytest.raises(ContractError):
        PredictionReceipt(**(fields | extra))


@pytest.mark.parametrize(
    "extra",
    [
        {"blockers": ("open prerequisite",)},
        {"changes": (), "claims": ()},
        {"claims": ()},
        {"claims": (claim(), claim())},
        {"claims": (claim(quantity="ball_speed"),)},
        {"changes": (change(), change()), "claims": (claim(), claim())},
        {"claims": (claim(tier="verified", evidence_reference="x"),)},
        {"claims": (claim(adaptation_assumption="reoptimized"),)},
        {"claims": (claim(**VALIDATED),)},
        {"promotion": PromotionEvidence(DIGEST, EvidenceRung.PAIRED_STUDY)},
        {"parameter_source": None, "calibration_digest": None},
        {"parameter_source": "guess"},
        {"parameter_source": ["guess"]},
        {"parameter_source": "declared_prior"},
        {"calibration_digest": None},
        {"adaptation_assumption": "reoptimized"},
        {"seed": None},
        {"seed": -1},
        {"n_samples": 0},
        {"interval_level": 0.95},
        {"interval_level": None},
        {"noise_model": None},
        {"noise_model": NoiseModel(2, 2, {"ball_speed": 0.5})},
        {"changes": (change(predictive_interval=None),)},
        {"changes": ({"quantity": "club_speed"},)},
        {"intervention": NO_OP},
        {"plant_id": ""},
        {"status": "maybe"},
    ],
)
def test_predicted_receipt_refuses(extra: dict[str, Any]) -> None:
    with pytest.raises(ContractError):
        predicted(**extra)


def test_non_admitted_assumption_cannot_be_predicted() -> None:
    with pytest.raises(ContractError, match="not admitted"):
        predicted(
            intervention=spec(adaptation_assumption="reoptimized"),
            adaptation_assumption="reoptimized",
            claims=(claim(adaptation_assumption="reoptimized"),),
        )


def test_no_op_receipt_must_be_exactly_zero() -> None:
    zero = change(predicted_value=45.0, change=0.0, expected_interval=(0.0, 0.0))
    assert predicted(intervention=NO_OP, changes=(zero,)).changes == (zero,)
    wide = change(predicted_value=45.0, change=0.0, expected_interval=(0.0, 1e-12))
    with pytest.raises(ContractError, match="no-op"):
        predicted(intervention=NO_OP, changes=(wide,))


def test_declared_prior_without_noise_model() -> None:
    receipt = predicted(
        parameter_source="declared_prior",
        calibration_digest=None,
        noise_model=None,
        changes=(change(predictive_interval=None, historical_error=None),),
    )
    assert PredictionReceipt.from_dict(receipt.to_dict()) == receipt


def test_promotion_keeps_the_original_receipt_unchanged() -> None:
    original = predicted()
    promoted = promoted_receipt()
    assert promoted.promotion is not None
    assert promoted.claims[0].tier == "validated"
    assert original.claims[0].tier == "experimental"
    assert original.promotion is None


@pytest.mark.parametrize(
    "extra",
    [
        {"evidence_rung": EvidenceRung.OPEN_DATA},
        {"evidence_rung": EvidenceRung.SYNTHETIC},
        {"evidence_rung": EvidenceRung.BENCH},
        {"scorecard_digest": "0" * 64},
        {"scorecard_digest": ""},
        {"claims": [claim()]},
        {"claims": []},
        {"receipt": blocked_receipt()},
    ],
)
def test_promotion_refuses(extra: dict[str, Any]) -> None:
    arguments = dict(extra)
    with pytest.raises(ContractError):
        promoted(arguments.pop("receipt", predicted()), **arguments)


def test_no_public_route_promotes_and_the_documents_say_what_a_tier_is_worth() -> None:
    # Review R3, finding 15: a public method took claims and a scorecard digest.
    assert not hasattr(PredictionReceipt, "with_promoted_claims")
    for text in (
        inspect.getdoc(receipt_module),
        load_schema("prediction-receipt-v1")["description"],
        load_schema("prediction-scorecard-v1")["description"],
    ):
        assert text is not None
        assert "proves nothing about its" in text and "promote_receipt" in text


@pytest.mark.parametrize(
    "extra",
    [
        {"quantity": "wrist_torque", "unit": "N*m"},
        {"unit": "mph"},
        {"change": 0.6},
        {"baseline_value": math.nan},
        {"expected_interval": (0.7, 0.3)},
        {"expected_interval": (0.3, math.inf)},
        {"expected_interval": (0.3,)},
        {"predictive_interval": "ab"},
        {"interval_level": 1.0},
        {"historical_error": 0.4},
    ],
)
def test_predicted_change_refuses(extra: dict[str, Any]) -> None:
    with pytest.raises(ContractError):
        change(**extra)


@pytest.mark.parametrize(
    "arguments",
    [
        (0, 2, {"club_speed": 0.5}),
        (2, 2.5, {"club_speed": 0.5}),
        (2, 2, {"club_speed": -0.5}),
        (2, 2, {"wrist_torque": 0.5}),
        (2, 2, {}),
    ],
)
def test_noise_model_refuses(arguments: tuple[Any, Any, Any]) -> None:
    with pytest.raises(ContractError):
        NoiseModel(*arguments)


def test_stage_and_history_refuse_bad_fields() -> None:
    with pytest.raises(ContractError):
        StageProvenance("shaft", "m", "1", "not-a-digest", "")
    with pytest.raises(ContractError):
        StageProvenance("", "m", "1", DIGEST, "")
    with pytest.raises(ContractError):
        HistoricalError(DIGEST, EvidenceRung.OPEN_DATA, -0.1, 3)
    with pytest.raises(ContractError):
        HistoricalError(DIGEST, EvidenceRung.OPEN_DATA, 0.1, 0)
