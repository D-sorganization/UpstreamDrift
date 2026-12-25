"""Calibration repeatability pooling and refusals (issue #17177)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.shared.python.prediction_validation.errors import (
    ContractError,
    SplitLeakError,
)
from src.shared.python.prediction_validation.repeatability import (
    calibration_repeatability,
)
from tests.unit.prediction_validation.test_measurement import shot, side

pytestmark = pytest.mark.unit


def test_held_out_record_is_refused() -> None:
    records = [*side("a", [1.0, 2.0]), shot("h", split_role="held_out")]
    with pytest.raises(SplitLeakError, match="h"):
        calibration_repeatability(records)


def test_pooling_matches_a_hand_computed_value() -> None:
    # Cell 1: 44, 46       -> sum of squares 2, 1 degree of freedom.
    # Cell 2: 50, 53, 56   -> sum of squares 18, 2 degrees of freedom.
    # Cell 3: one shot     -> no information.
    # Pooled: sqrt((2 + 18) / 3). The cell means differ and must not matter.
    records = [
        *side("a", [44.0, 46.0]),
        *side("b", [50.0, 53.0, 56.0], condition_id="stiff"),
        shot("c", subject_id="S02", value=90.0),
    ]
    expected = math.sqrt(20.0 / 3.0)
    assert calibration_repeatability(records) == {
        "club_speed": pytest.approx(expected, rel=1e-12)
    }


def test_quantities_are_pooled_separately() -> None:
    records = [
        *side("a", [44.0, 46.0]),
        *side("a", [100.0, 110.0], quantity="carry_distance", unit="m"),
    ]
    result = calibration_repeatability(records)
    assert result == {
        "club_speed": pytest.approx(math.sqrt(2.0)),
        "carry_distance": pytest.approx(math.sqrt(50.0)),
    }


def test_equal_pseudonyms_in_two_datasets_are_two_subjects() -> None:
    records = [
        *side("a", [44.0, 46.0]),
        *side("a", [64.0, 66.0], dataset_id="other"),
    ]
    assert calibration_repeatability(records)["club_speed"] == pytest.approx(
        math.sqrt(2.0)
    )


def test_result_does_not_depend_on_record_order() -> None:
    rng = np.random.default_rng(3)
    records = [
        shot(f"{subject}{i}", subject_id=subject, value=float(rng.normal(45.0, 1.0)))
        for subject in ("S01", "S02", "S03")
        for i in range(5)
    ]
    reference = calibration_repeatability(records)
    for _ in range(5):
        order = rng.permutation(len(records))
        assert calibration_repeatability([records[i] for i in order]) == reference


def test_quantity_without_a_repeated_cell_is_refused() -> None:
    records = [
        *side("a", [44.0, 46.0]),
        shot("a0", quantity="ball_speed", value=60.0),
        shot("b0", quantity="ball_speed", value=61.0, condition_id="stiff"),
    ]
    with pytest.raises(ContractError, match="ball_speed"):
        calibration_repeatability(records)


def test_zero_spread_repeated_shot_and_empty_input_are_refused() -> None:
    with pytest.raises(ContractError, match="no spread"):
        calibration_repeatability(side("a", [45.0, 45.0]))
    with pytest.raises(ContractError, match="twice"):
        calibration_repeatability([shot("a"), shot("a")])
    with pytest.raises(ContractError, match="empty"):
        calibration_repeatability([])
