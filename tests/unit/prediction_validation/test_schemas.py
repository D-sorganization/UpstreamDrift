"""Committed JSON schemas agree with the records and fail closed (epic #17175)."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from typing import Any

import pytest

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.schema_validation import (
    SCHEMA_BASE_URI,
    load_schema,
    validate_document,
)
from src.shared.python.prediction_validation.vocabulary import SCORED_QUANTITIES
from tests.unit.prediction_validation.test_claim_record import VALIDATED, claim
from tests.unit.prediction_validation.test_intervention import spec
from tests.unit.prediction_validation.test_measurement import shot
from tests.unit.prediction_validation.test_receipt import (
    blocked_receipt,
    change,
    predicted,
    promoted_receipt,
)

jsonschema = pytest.importorskip("jsonschema")

pytestmark = pytest.mark.unit

CLAIM = "prediction-claim-record-v1"
SPEC = "prediction-intervention-spec-v1"
MEASUREMENT = "prediction-outcome-measurement-v1"
RECEIPT = "prediction-receipt-v1"
Edit = Callable[[dict[str, Any]], object]


def _set(*path: Any, value: Any) -> Edit:
    def edit(document: Any) -> None:
        for key in path[:-1]:
            document = document[key]
        document[path[-1]] = value

    return edit


def _drop(name: str) -> Edit:
    return lambda document: document.pop(name)


@pytest.mark.parametrize("name", [CLAIM, SPEC, MEASUREMENT, RECEIPT])
def test_schema_is_valid_draft_2020_12(name: str) -> None:
    schema = load_schema(name)
    jsonschema.Draft202012Validator.check_schema(schema)
    assert schema["$id"] == f"{SCHEMA_BASE_URI}{name}.json"
    assert schema["additionalProperties"] is False


@pytest.mark.parametrize(
    ("name", "record"),
    [
        (CLAIM, claim()),
        (CLAIM, claim(**VALIDATED)),
        (CLAIM, claim(tier="verified", quantity="torque", evidence_reference="t")),
        (SPEC, spec()),
        (MEASUREMENT, shot()),
        (RECEIPT, predicted()),
        (RECEIPT, blocked_receipt()),
        (RECEIPT, promoted_receipt()),
    ],
)
def test_record_output_validates(name: str, record: Any) -> None:
    validate_document(name, json.loads(json.dumps(record.to_dict())))


@pytest.mark.parametrize(("quantity", "unit"), sorted(SCORED_QUANTITIES.items()))
def test_every_scored_quantity_validates_only_in_its_unit(
    quantity: str, unit: str
) -> None:
    document = shot(quantity=quantity, unit=unit).to_dict()
    validate_document(MEASUREMENT, document)
    with pytest.raises(ContractError):
        validate_document(MEASUREMENT, document | {"unit": "mph"})


def test_schema_quantities_equal_the_vocabulary() -> None:
    definition = load_schema(CLAIM)["$defs"]["scoredQuantity"]
    assert set(definition["enum"]) == set(SCORED_QUANTITIES)


@pytest.mark.parametrize(
    ("name", "document", "edit", "pointer"),
    [
        (CLAIM, claim().to_dict(), _set("tier", value="proven"), "/tier"),
        (CLAIM, claim().to_dict(), _drop("population"), ""),
        (CLAIM, claim().to_dict(), _set("quantity", value="torque"), "/quantity"),
        (CLAIM, claim().to_dict(), _set("tolerance", value=1.0), "/tolerance_unit"),
        (
            CLAIM,
            claim(**VALIDATED).to_dict(),
            _set("evidence_reference", value=None),
            "/evidence_reference",
        ),
        (
            SPEC,
            spec().to_dict(),
            _set("baseline_condition", "mass_kg", value=math.nan),
            "/baseline_condition/mass_kg",
        ),
        (SPEC, spec().to_dict(), _drop("adaptation_assumption"), ""),
        (SPEC, spec().to_dict(), _set("extra", value=1), ""),
        (MEASUREMENT, shot().to_dict(), _set("value", value=math.inf), "/value"),
        (MEASUREMENT, shot().to_dict(), _drop("source_sha256"), ""),
        (
            MEASUREMENT,
            shot().to_dict(),
            _set("source_sha256", value="0" * 64),
            "/source_sha256",
        ),
        (
            RECEIPT,
            blocked_receipt().to_dict(),
            _set("changes", value=[change().to_dict()]),
            "/changes",
        ),
        (RECEIPT, blocked_receipt().to_dict(), _set("seed", value=1), "/seed"),
        (
            RECEIPT,
            blocked_receipt().to_dict(),
            _set("blockers", value=[]),
            "/blockers",
        ),
        (
            RECEIPT,
            predicted().to_dict(),
            _set("blockers", value=["open"]),
            "/blockers",
        ),
        (
            RECEIPT,
            predicted().to_dict(),
            _set("claims", 0, value=claim(**VALIDATED).to_dict()),
            "/claims/0/tier",
        ),
        (
            RECEIPT,
            promoted_receipt().to_dict(),
            _set("promotion", "evidence_rung", value="open_data"),
            "/promotion",
        ),
        (
            RECEIPT,
            predicted().to_dict(),
            _set("changes", 0, "expected_interval", 1, value=math.nan),
            "/changes/0/expected_interval/1",
        ),
        (RECEIPT, predicted().to_dict(), _drop("stages"), ""),
    ],
)
def test_invalid_documents_are_refused_at_the_pointer(
    name: str, document: dict[str, Any], edit: Edit, pointer: str
) -> None:
    validate_document(name, document)
    edit(document)
    with pytest.raises(ContractError, match=rf"at '{pointer}'"):
        validate_document(name, document)


@pytest.mark.parametrize("name", ["", "../pyproject", "no-such-schema-v1", "A"])
def test_unknown_schema_names_are_refused(name: str) -> None:
    with pytest.raises(ContractError):
        load_schema(name)
    with pytest.raises(ContractError):
        validate_document(name, {})


def test_loaded_schema_is_a_private_copy() -> None:
    load_schema(CLAIM).clear()
    assert load_schema(CLAIM)["title"]
