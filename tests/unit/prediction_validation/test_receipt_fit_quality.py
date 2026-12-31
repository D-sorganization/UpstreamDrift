"""Fit quality on prediction receipts: optional, and only for a predicted fit."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.intervention import InterventionSpec
from src.shared.python.prediction_validation.manufactured_plant import (
    REFERENCE_CONDITION,
    SUBJECT_PARAMETERS,
    ManufacturedPlant,
)
from src.shared.python.prediction_validation.plant import (
    ParameterEstimate,
    plant_identity,
)
from src.shared.python.prediction_validation.prediction import (
    PredictionSettings,
    predict_intervention,
)
from src.shared.python.prediction_validation.receipt import PredictionReceipt
from src.shared.python.prediction_validation.schema_validation import (
    validate_document,
)

pytestmark = pytest.mark.unit

SCHEMA = "prediction-receipt-v1"
QUALITY = {
    "n_calibration_units": 10,
    "reduced_chi_square": 1.25,
    "scale_degrees_of_freedom": 30,
}


def receipt(adaptation: str = "fixed_hand_motion", **changes: Any) -> PredictionReceipt:
    """Return a receipt computed from a fit, or from the changed estimate."""
    plant = ManufacturedPlant()
    fields: dict[str, Any] = {
        "names": SUBJECT_PARAMETERS,
        "mean": (9.5, 4.2, 0.02),
        "covariance": np.diag([0.04, 0.02, 0.0001]),
        "source": "least_squares_fit",
        "calibration_digest": "ab" * 32,
        "plant_identity": plant_identity(plant),
        **QUALITY,
    }
    return predict_intervention(
        plant,
        ParameterEstimate(**(fields | changes)),
        InterventionSpec(
            intervention_id="longer",
            kind="club_change",
            description="Test change",
            baseline_condition=REFERENCE_CONDITION,
            intervention_condition={**REFERENCE_CONDITION, "club_length_m": 1.2},
            adaptation_assumption=adaptation,
        ),
        PredictionSettings(
            n_samples=20,
            seed=3,
            interval_level=0.9,
            population="manufactured test subjects",
            prerequisites=(),
        ),
    )


def test_the_quality_reaches_the_document_and_survives_a_round_trip() -> None:
    fitted = receipt()
    document = fitted.to_dict()
    assert {name: document[name] for name in QUALITY} == QUALITY
    validate_document(SCHEMA, document)
    assert PredictionReceipt.from_dict(document) == fitted


def test_a_document_without_the_quality_still_loads() -> None:
    document = receipt().to_dict()
    for name in QUALITY:
        del document[name]
    validate_document(SCHEMA, document)
    loaded = PredictionReceipt.from_dict(document)
    assert all(getattr(loaded, name) is None for name in QUALITY)


@pytest.mark.parametrize("name", sorted(QUALITY))
def test_a_blocked_receipt_has_no_quality(name: str) -> None:
    blocked = receipt(adaptation="reoptimized")
    assert blocked.status == "blocked"
    document = blocked.to_dict()
    assert document[name] is None
    validate_document(SCHEMA, document)
    document[name] = QUALITY[name]
    with pytest.raises(ContractError, match="invalid at"):
        validate_document(SCHEMA, document)
    with pytest.raises(ContractError, match="only a predicted least_squares_fit"):
        PredictionReceipt.from_dict(document)


@pytest.mark.parametrize(
    "changes",
    [
        {"n_calibration_units": 0},
        {"n_calibration_units": None},
        {"reduced_chi_square": -0.1},
        {"reduced_chi_square": float("nan")},
        {"scale_degrees_of_freedom": 0},
        {"scale_degrees_of_freedom": 2.5},
    ],
)
def test_an_impossible_quality_is_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ContractError):
        replace(receipt(), **changes)
