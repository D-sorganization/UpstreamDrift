"""Scoped claim record rules (epic #17175)."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

from src.shared.python.prediction_validation.claim_record import ClaimRecord
from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.vocabulary import ClaimTier

pytestmark = pytest.mark.unit


def claim(**changes: Any) -> ClaimRecord:
    """Return an experimental club-speed claim with ``changes`` applied."""
    fields: dict[str, Any] = {
        "tier": "experimental",
        "quantity": "club_speed",
        "population": "one adult right-handed golfer, driver",
        "tolerance": None,
        "tolerance_unit": None,
        "evidence_reference": None,
        "adaptation_assumption": "fixed_hand_motion",
    }
    return ClaimRecord(**(fields | changes))


VALIDATED: dict[str, Any] = {
    "tier": "validated",
    "tolerance": 0.5,
    "tolerance_unit": "m/s",
    "evidence_reference": "scorecard-1",
}


@pytest.mark.parametrize(
    "changes",
    [
        {},
        VALIDATED,
        {
            "tier": "verified",
            "quantity": "wrist_joint_torque",
            "evidence_reference": "inverse-dynamics identity test",
        },
    ],
)
def test_round_trip(changes: dict[str, Any]) -> None:
    record = claim(**changes)
    document = json.loads(json.dumps(record.to_dict()))
    assert ClaimRecord.from_dict(document) == record
    assert ClaimRecord.from_dict(document).digest() == record.digest()
    assert hash(record) == hash(ClaimRecord.from_dict(document))


@pytest.mark.parametrize(
    "changes",
    [
        {"tolerance": None, "tolerance_unit": None},
        {"tolerance": 0.0},
        {"tolerance": -1.0},
        {"tolerance": math.inf},
        {"tolerance": math.nan},
        {"tolerance_unit": None},
        {"tolerance_unit": "mph"},
        {"evidence_reference": None},
        {"evidence_reference": "  "},
        {"quantity": "wrist_joint_torque"},
    ],
)
def test_validated_claim_needs_full_support(changes: dict[str, Any]) -> None:
    with pytest.raises(ContractError):
        claim(**(VALIDATED | changes))


@pytest.mark.parametrize(
    "changes",
    [
        {"tier": "proven"},
        {"tier": "verified"},
        {"quantity": "wrist_joint_torque"},
        {"population": ""},
        {"evidence_reference": ""},
        {"adaptation_assumption": "none"},
        {"tolerance": 0.5},
    ],
)
def test_other_invalid_claims_are_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ContractError):
        claim(**changes)


def test_only_verified_claims_stay_off_the_scorecard() -> None:
    assert claim().attachable_to_scorecard
    assert claim(**VALIDATED).attachable_to_scorecard
    verified = claim(tier=ClaimTier.VERIFIED, evidence_reference="test")
    assert not verified.attachable_to_scorecard


@pytest.mark.parametrize("edit", ["missing", "unknown", "schema"])
def test_from_dict_is_strict(edit: str) -> None:
    document = claim().to_dict()
    if edit == "missing":
        del document["tolerance"]
    elif edit == "unknown":
        document["note"] = "x"
    else:
        document["schema"] = "ud-claim-record/v2"
    with pytest.raises(ContractError):
        ClaimRecord.from_dict(document)
