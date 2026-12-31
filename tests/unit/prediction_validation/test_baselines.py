"""Baselines: zero change and calibration-only ridge regression (epic #17175)."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pytest

from src.shared.python.prediction_validation.baselines import (
    KinematicRecord,
    KinematicRegression,
    fit_kinematic_regression,
    kinematic_regression_change,
    no_change_prediction,
)
from src.shared.python.prediction_validation.errors import (
    ContractError,
    SplitLeakError,
)
from tests.unit.prediction_validation.test_measurement import shot

pytestmark = pytest.mark.unit

# Mean 0 and standard deviation 1, so standardising changes nothing.
X = [[-1.0], [1.0]]
Y = [1.0, 3.0]


def record(index: int, speed: float, **changes: Any) -> KinematicRecord:
    """Return a calibration record whose outcome is ``speed``."""
    fields = {
        "measurement_id": f"m{index}",
        "value": speed,
        "split_role": "calibration",
    }
    return KinematicRecord(shot(**(fields | changes)), {"hand_speed": index})


def test_no_change_predicts_zero() -> None:
    assert no_change_prediction() == 0.0


def test_ridge_coefficients_by_hand() -> None:
    # z'z = 2 and z'y = 2, so b = 2 / (2 + lambda); the intercept stays mean(y).
    assert KinematicRegression.fit(X, Y, 0.0).coefficients == pytest.approx((1.0,))
    model = KinematicRegression.fit(X, Y, 2.0)
    assert model.coefficients == pytest.approx((0.5,))
    assert model.intercept == pytest.approx(2.0)
    assert model.predict([[1.0], [3.0]]) == pytest.approx([2.5, 3.5])


def test_features_are_standardised_with_calibration_statistics() -> None:
    model = KinematicRegression.fit([[10.0], [30.0]], Y, 2.0, ["hand_speed"])
    assert model.feature_mean == (20.0,)
    assert model.feature_scale == (10.0,)
    # The same fit in other units gives the same prediction.
    assert model.predict([[30.0]]) == pytest.approx([2.5])


def test_unpenalised_fit_recovers_a_linear_law() -> None:
    x = np.random.default_rng(1).normal(size=(20, 3))
    y = 4.0 + x @ [1.0, -2.0, 0.5]
    model = KinematicRegression.fit(x, y, 0.0)
    probe = np.array([[0.3, 0.1, -2.0]])
    assert model.predict(probe) == pytest.approx(4.0 + probe @ [1.0, -2.0, 0.5])


# 0.1 has a computed standard deviation that is tiny but not exactly zero.
@pytest.mark.parametrize("constant", [0.0, 0.1, 1e9])
def test_constant_feature_is_dropped_and_reported(constant: float) -> None:
    x = [[-1.0, constant], [1.0, constant], [0.0, constant]]
    model = KinematicRegression.fit(x, [1.0, 3.0, 2.0], 0.0, ["speed", "height"])
    assert model.dropped_features == ("height",)
    assert model.coefficients[1] == 0.0
    # Even a different value at prediction time has no effect.
    assert model.predict([[1.0, constant + 5.0]]) == pytest.approx([3.0])


def test_only_constant_features_predict_the_mean() -> None:
    model = KinematicRegression.fit([[5.0], [5.0]], Y, 1.0)
    assert model.dropped_features == ("feature_0",)
    assert model.predict([[7.0]]) == pytest.approx([2.0])


@pytest.mark.parametrize(
    ("features", "outcomes", "ridge_lambda"),
    [
        ([[math.nan], [1.0]], Y, 1.0),
        (X, [1.0, math.inf], 1.0),
        (X, [1.0, 2.0, 3.0], 1.0),
        ([-1.0, 1.0], Y, 1.0),
        ([[1.0]], [1.0], 1.0),
        (np.zeros((2, 0)), Y, 1.0),
        ([["a"], ["b"]], Y, 1.0),
        (X, Y, -1.0),
        (X, Y, math.nan),
        # Collinear columns have no unique unpenalised fit.
        ([[-1.0, -2.0], [1.0, 2.0], [0.0, 0.0]], [1.0, 3.0, 2.0], 0.0),
    ],
)
def test_fit_refuses(features: Any, outcomes: Any, ridge_lambda: float) -> None:
    with pytest.raises(ContractError):
        KinematicRegression.fit(features, outcomes, ridge_lambda)


@pytest.mark.parametrize("names", [["a", "b"], [""]])
def test_fit_refuses_bad_feature_names(names: list[str]) -> None:
    with pytest.raises(ContractError):
        KinematicRegression.fit(X, Y, 1.0, names)


@pytest.mark.parametrize("features", [[[1.0, 2.0]], [[math.nan]], [1.0], [[]]])
def test_predict_refuses(features: Any) -> None:
    with pytest.raises(ContractError):
        KinematicRegression.fit(X, Y, 1.0).predict(features)


def test_regression_round_trip() -> None:
    model = KinematicRegression.fit(X, Y, 2.0)
    restored = KinematicRegression.from_dict(json.loads(json.dumps(model.to_dict())))
    assert restored == model
    assert restored.digest() == model.digest()


def test_change_is_prediction_minus_baseline_mean() -> None:
    model = KinematicRegression.fit(X, Y, 2.0)
    assert kinematic_regression_change(model, [1.0], 2.2) == pytest.approx(0.3)
    # Two shots, predicted 2.5 and 3.5, are averaged.
    assert kinematic_regression_change(model, [[1.0], [3.0]], 2.2) == pytest.approx(0.8)
    with pytest.raises(ContractError):
        kinematic_regression_change(model, [1.0], math.nan)


def test_fit_from_records() -> None:
    model = fit_kinematic_regression(
        [record(0, 40.0), record(2, 44.0)], ["hand_speed"], 0.0
    )
    assert model.feature_names == ("hand_speed",)
    assert model.predict([[1.0]]) == pytest.approx([42.0])


def test_held_out_record_never_reaches_the_fit() -> None:
    records = [record(0, 40.0), record(1, 42.0), record(2, 44.0, split_role="held_out")]
    with pytest.raises(SplitLeakError, match="m2"):
        fit_kinematic_regression(records, ["hand_speed"], 1.0)


@pytest.mark.parametrize(
    "records",
    [
        [],
        [record(0, 40.0), record(1, 60.0, quantity="ball_speed")],
        [record(0, 40.0), record(0, 40.0)],
    ],
)
def test_fit_from_records_refuses(records: list[KinematicRecord]) -> None:
    with pytest.raises(ContractError):
        fit_kinematic_regression(records, ["hand_speed"], 1.0)


def test_fit_from_records_refuses_a_missing_feature() -> None:
    with pytest.raises(ContractError, match="lacks"):
        fit_kinematic_regression([record(0, 40.0), record(1, 41.0)], ["height"], 1.0)
