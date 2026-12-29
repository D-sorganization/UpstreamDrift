"""Baselines a model must beat on the same held-out units (epic #17175, MPL-10).

``no_change`` predicts that the intervention does nothing.
``kinematic_regression`` predicts the outcome from measured kinematics without
any physics. It is fitted on calibration records only.

``doubled_prediction`` is twice the model's own predicted change. It is derived
from the prediction while scoring and never supplied with a unit. A model beats
it when the measured change is shown to be below one and a half times the
prediction, which a prediction shrunk towards zero cannot do.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.shared.python.prediction_validation.errors import (
    ContractError,
    SplitLeakError,
)
from src.shared.python.prediction_validation.measurement import OutcomeMeasurement
from src.shared.python.prediction_validation.vocabulary import (
    ContractRecord,
    SplitRole,
    require_count,
    require_finite,
    require_finite_mapping,
    require_text_tuple,
)

__all__ = [
    "DERIVED_BASELINES",
    "DOUBLED_PREDICTION",
    "KINEMATIC_REGRESSION",
    "MIN_CALIBRATION_ROWS",
    "NO_CHANGE",
    "REQUIRED_BASELINES",
    "KinematicRecord",
    "KinematicRegression",
    "doubled_prediction_change",
    "fit_kinematic_regression",
    "kinematic_regression_change",
    "no_change_prediction",
]

NO_CHANGE: Final = "no_change"
KINEMATIC_REGRESSION: Final = "kinematic_regression"
#: Every scorecard compares the model with both of these.
REQUIRED_BASELINES: Final[tuple[str, ...]] = (NO_CHANGE, KINEMATIC_REGRESSION)

DOUBLED_PREDICTION: Final = "doubled_prediction"
#: Comparisons computed from the model's own prediction. A unit that carries a
#: value under one of these names is refused.
DERIVED_BASELINES: Final[tuple[str, ...]] = (DOUBLED_PREDICTION,)

#: One row has no spread, so nothing can be standardised or fitted.
MIN_CALIBRATION_ROWS: Final = 2
#: A constant column can have a tiny non-zero computed standard deviation, so
#: "zero variance" is judged relative to the size of the column.
_RELATIVE_ZERO_SPREAD: Final = 1e-12


def no_change_prediction() -> float:
    """Return the change predicted by the ``no_change`` baseline: zero."""
    return 0.0


def doubled_prediction_change(model_change: float) -> float:
    """Return the change predicted by the ``doubled_prediction`` comparison."""
    return 2.0 * require_finite(model_change, "model_change")


def _finite_array(value: ArrayLike, name: str, *ndims: int) -> NDArray[np.float64]:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{name} must be a numeric array: {exc}") from exc
    if array.ndim not in ndims:
        raise ContractError(f"{name} must have {ndims} dimensions, got {array.ndim}")
    if not np.all(np.isfinite(array)):
        raise ContractError(f"{name} must be finite")
    return array


@dataclass(frozen=True)
class KinematicRegression(ContractRecord):
    """Ridge regression of one outcome on standardised kinematic features.

    With ``z = (x - feature_mean) / feature_scale`` the fit minimises
    ``sum((y - intercept - z @ b)^2) + ridge_lambda * sum(b^2)``. The intercept
    is not penalised. A feature that does not vary in calibration has
    coefficient zero and is listed in ``dropped_features``.

    Attributes:
        feature_names: Features in column order.
        feature_mean: Calibration means.
        feature_scale: Calibration standard deviations (population form); one
            for a dropped feature.
        coefficients: Coefficients of the standardised features.
        intercept: Calibration mean of the outcome.
        dropped_features: Names of the features without variance.
        ridge_lambda: Penalty on the sum of squared coefficients.
        n_calibration_rows: Rows behind the fit.
    """

    feature_names: tuple[str, ...]
    feature_mean: tuple[float, ...]
    feature_scale: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: float
    dropped_features: tuple[str, ...]
    ridge_lambda: float
    n_calibration_rows: int

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        names = require_text_tuple(self.feature_names, "feature_names")
        if not names or len(set(names)) != len(names):
            raise ContractError(f"feature_names must be unique, got {names}")
        dropped = require_text_tuple(self.dropped_features, "dropped_features")
        if not set(dropped) <= set(names):
            raise ContractError(f"dropped_features are not features: {dropped}")
        for name in ("feature_mean", "feature_scale", "coefficients"):
            vector = _finite_array(getattr(self, name), name, 1)
            if len(vector) != len(names):
                raise ContractError(f"{name} must have {len(names)} entries")
            self._normalise(**{name: tuple(vector.tolist())})
        if min(self.feature_scale) <= 0.0:
            raise ContractError("feature_scale must be positive")
        ridge_lambda = require_finite(self.ridge_lambda, "ridge_lambda")
        if ridge_lambda < 0.0:
            raise ContractError("ridge_lambda must not be negative")
        self._normalise(
            feature_names=names,
            dropped_features=dropped,
            intercept=require_finite(self.intercept, "intercept"),
            ridge_lambda=ridge_lambda,
            n_calibration_rows=require_count(
                self.n_calibration_rows, "n_calibration_rows", MIN_CALIBRATION_ROWS
            ),
        )

    @classmethod
    def fit(
        cls,
        features: ArrayLike,
        outcomes: ArrayLike,
        ridge_lambda: float,
        feature_names: Sequence[str] | None = None,
    ) -> Self:
        """Fit on calibration rows.

        The arrays carry no split role. Use :func:`fit_kinematic_regression` to
        fit from records, which refuses held-out data.

        Args:
            features: Array of shape ``(rows, features)``.
            outcomes: One outcome per row.
            ridge_lambda: Non-negative penalty from the pre-registration.
            feature_names: Column names; ``feature_0`` and so on by default.

        Raises:
            ContractError: On non-finite values, mismatched shapes, too few
                rows, or collinear features without a penalty.
        """
        x = _finite_array(features, "features", 2)
        y = _finite_array(outcomes, "outcomes", 1)
        rows, columns = x.shape
        if rows != len(y):
            raise ContractError(f"{rows} feature rows but {len(y)} outcomes")
        if rows < MIN_CALIBRATION_ROWS or columns < 1:
            raise ContractError(
                f"a fit needs at least {MIN_CALIBRATION_ROWS} calibration rows "
                f"and one feature, got shape {x.shape}"
            )
        names = (
            tuple(f"feature_{index}" for index in range(columns))
            if feature_names is None
            else tuple(feature_names)
        )
        if len(names) != columns:
            raise ContractError(f"{len(names)} feature names for {columns} columns")
        penalty = require_finite(ridge_lambda, "ridge_lambda")
        if penalty < 0.0:
            raise ContractError("ridge_lambda must not be negative")
        mean = x.mean(axis=0)
        spread = x.std(axis=0)
        varies = spread > _RELATIVE_ZERO_SPREAD * np.abs(x).max(axis=0)
        scale = np.where(varies, spread, 1.0)
        standardised = ((x - mean) / scale)[:, varies]
        coefficients = np.zeros(columns)
        coefficients[varies] = _solve_ridge(standardised, y - y.mean(), penalty)
        return cls(
            feature_names=names,
            feature_mean=tuple(mean.tolist()),
            feature_scale=tuple(scale.tolist()),
            coefficients=tuple(coefficients.tolist()),
            intercept=float(y.mean()),
            dropped_features=tuple(
                name for name, keep in zip(names, varies, strict=True) if not keep
            ),
            ridge_lambda=penalty,
            n_calibration_rows=rows,
        )

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return one predicted outcome per row of ``(rows, features)``."""
        x = _finite_array(features, "features", 2)
        if x.shape[0] < 1 or x.shape[1] != len(self.feature_names):
            raise ContractError(
                f"features must have shape (rows, {len(self.feature_names)}), "
                f"got {x.shape}"
            )
        standardised = (x - np.array(self.feature_mean)) / np.array(self.feature_scale)
        predicted: NDArray[np.float64] = self.intercept + standardised @ np.array(
            self.coefficients
        )
        return predicted


def _solve_ridge(
    standardised: NDArray[np.float64],
    centred_outcomes: NDArray[np.float64],
    penalty: float,
) -> NDArray[np.float64]:
    """Solve the normal equations; refuse a system with no unique solution."""
    columns = standardised.shape[1]
    if columns == 0:
        return np.zeros(0)
    system = standardised.T @ standardised + penalty * np.eye(columns)
    if np.linalg.matrix_rank(system, hermitian=True) < columns:
        raise ContractError(
            "the features are collinear on the calibration rows; "
            "a unique fit needs a larger ridge_lambda"
        )
    solution = np.linalg.solve(system, standardised.T @ centred_outcomes)
    return np.asarray(solution, dtype=np.float64)


@dataclass(frozen=True)
class KinematicRecord(ContractRecord):
    """One measured outcome with the kinematic features of the same shot."""

    outcome: OutcomeMeasurement
    features: Mapping[str, float] = field(hash=False)

    def __post_init__(self) -> None:
        """Validate and freeze the fields."""
        if not isinstance(self.outcome, OutcomeMeasurement):
            raise ContractError("outcome must be an OutcomeMeasurement")
        self._normalise(features=require_finite_mapping(self.features, "features"))

    @classmethod
    def _decode(cls, values: dict[str, object]) -> dict[str, object]:
        outcome = values["outcome"]
        if not isinstance(outcome, Mapping):
            raise ContractError("outcome must be a document")
        return {**values, "outcome": OutcomeMeasurement.from_dict(outcome)}


def fit_kinematic_regression(
    records: Sequence[KinematicRecord],
    feature_names: Sequence[str],
    ridge_lambda: float,
) -> KinematicRegression:
    """Fit the baseline from calibration records.

    Raises:
        SplitLeakError: If any record is held out.
        ContractError: On mixed quantities, a repeated measurement, a missing
            feature, or anything :meth:`KinematicRegression.fit` refuses.
    """
    leaked = sorted(
        record.outcome.measurement_id
        for record in records
        if record.outcome.split_role is not SplitRole.CALIBRATION
    )
    if leaked:
        raise SplitLeakError(f"held-out records reached the baseline fit: {leaked}")
    if not records:
        raise ContractError("the baseline fit needs calibration records")
    quantities = {record.outcome.quantity for record in records}
    if len(quantities) != 1:
        raise ContractError(f"records mix quantities: {sorted(quantities)}")
    identities = {(r.outcome.dataset_id, r.outcome.measurement_id) for r in records}
    if len(identities) != len(records):
        raise ContractError("a calibration measurement is repeated")
    names = require_text_tuple(feature_names, "feature_names")
    for record in records:
        missing = sorted(set(names) - set(record.features))
        if missing:
            raise ContractError(
                f"{record.outcome.measurement_id} lacks features {missing}"
            )
    return KinematicRegression.fit(
        [[record.features[name] for name in names] for record in records],
        [record.outcome.value for record in records],
        ridge_lambda,
        names,
    )


def kinematic_regression_change(
    model: KinematicRegression,
    held_out_features: ArrayLike,
    baseline_condition_mean: float,
) -> float:
    """Return the change the regression predicts for one held-out unit.

    Args:
        model: Regression fitted on calibration data.
        held_out_features: Kinematics measured under the intervention, as one
            feature vector or as ``(shots, features)``; shots are averaged.
        baseline_condition_mean: Mean outcome in the unit's baseline condition.

    Returns:
        Mean predicted outcome minus ``baseline_condition_mean``.
    """
    rows = np.atleast_2d(_finite_array(held_out_features, "held_out_features", 1, 2))
    baseline = require_finite(baseline_condition_mean, "baseline_condition_mean")
    return require_finite(
        float(model.predict(rows).mean()) - baseline, "predicted change"
    )
