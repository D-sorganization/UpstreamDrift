"""Ledger resolution and noise with few degrees of freedom in a prediction (MPL-5)."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from src.shared.python.prediction_validation.gate_statistics import (
    student_t_variates,
)
from src.shared.python.prediction_validation.manufactured_plant import (
    SUBJECT_PARAMETERS,
    ManufacturedPlant,
)
from src.shared.python.prediction_validation.plant import ParameterEstimate
from src.shared.python.prediction_validation.prediction import (
    PredictionSettings,
    predict_intervention,
)
from src.shared.python.prediction_validation.receipt import NoiseModel
from src.shared.python.prediction_validation.vocabulary import PredictionStatus
from tests.unit.prediction_validation.paired_study_fixtures import (
    CONDITIONS,
    GOLFER,
)
from tests.unit.prediction_validation.scoring_fixtures import spec

pytestmark = pytest.mark.unit
SHOTS = 10


class SilentRustFlight(ManufacturedPlant):
    """Names the Rust flight among its stages and declares no finding."""

    def stage_provenance(self) -> Any:
        """Name the flight stage of the outcome chain."""
        (first, *others) = super().stage_provenance()
        flight = "physics.ball_simulator.BallFlightSimulator"
        return (replace(first, model_id=flight), *others)


def _predict(plant: ManufacturedPlant, freedom: int | None) -> Any:
    size = len(SUBJECT_PARAMETERS)
    estimate = ParameterEstimate(
        names=SUBJECT_PARAMETERS,
        mean=tuple(GOLFER.values()),
        covariance=tuple(
            tuple(1e-18 * (i == j) for j in range(size)) for i in range(size)
        ),
        source="declared_prior",
        calibration_digest=None,
        n_calibration_units=0,
    )
    quantities = plant.outcome_quantities
    degrees = None if freedom is None else dict.fromkeys(quantities, freedom)
    settings = PredictionSettings(
        n_samples=20_000,
        seed=4,
        interval_level=0.9,
        population="a test",
        noise_model=NoiseModel(SHOTS, SHOTS, dict.fromkeys(quantities, 1.0), degrees),
    )
    question = spec(
        baseline_condition=CONDITIONS["ref"],
        intervention_condition=CONDITIONS["long"],
    )
    return predict_intervention(plant, estimate, question, settings)


def test_a_stage_blocks_an_ordinary_prediction() -> None:
    assert _predict(ManufacturedPlant(), None).status is PredictionStatus.PREDICTED
    receipt = _predict(SilentRustFlight(), None)
    assert receipt.status is PredictionStatus.BLOCKED
    assert any(reason.startswith("UD-A-10") for reason in receipt.blockers)


@pytest.mark.parametrize("freedom", [4, 12])
def test_few_degrees_of_freedom_widen_the_predictive_interval(freedom: int) -> None:
    known, estimated = (_predict(ManufacturedPlant(), n) for n in (None, freedom))
    shot_noise = math.sqrt(2.0 / SHOTS)
    for old, new in zip(known.changes, estimated.changes, strict=True):
        assert new.expected_interval == old.expected_interval
        # Each bound keeps its probability and moves to the Student t quantile.
        normal = (np.array(old.predictive_interval) - old.change) / shot_noise
        wider = new.change + shot_noise * student_t_variates(normal, freedom)
        assert new.predictive_interval == pytest.approx(tuple(wider), rel=1e-5)
