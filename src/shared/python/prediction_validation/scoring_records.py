"""Result records of the error metrics (epic #17175, MPL-10).

Each record checks its own numbers against each other, so a stored result cannot
contradict itself. :mod:`~.scoring` computes them and re-exports every name.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar, Final

from src.shared.python.prediction_validation.baselines import (
    KINEMATIC_REGRESSION,
    NO_CHANGE,
)
from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.vocabulary import (
    ContractRecord,
    require_count,
    require_finite,
    require_open_fraction,
    require_pair,
    require_positive,
    require_records,
    require_scored_unit,
    require_text,
)

__all__ = [
    "CONSISTENCY_TOLERANCE",
    "BaselineBenchmark",
    "BaselineComparison",
    "ErrorSummary",
    "IntervalCoverage",
    "QuantityMetrics",
    "ReductionInterval",
    "SignAgreement",
    "skill_from_errors",
]

#: Rounding allowed when a record is compared with its own numbers.
CONSISTENCY_TOLERANCE: Final = 1e-9


def _non_negative(value: object, name: str) -> float:
    number = require_finite(value, name)
    if number < 0.0:
        raise ContractError(f"{name} must not be negative, got {number}")
    return number


@dataclass(frozen=True)
class SignAgreement(ContractRecord):
    """Share of clear measured changes whose direction the model got right.

    Attributes:
        n_eligible: Units whose measured change exceeds twice its standard error.
        fraction: Share with the same sign; ``None`` without an eligible unit.
    """

    n_eligible: int
    fraction: float | None

    def __post_init__(self) -> None:
        """Validate the fields."""
        count = require_count(self.n_eligible, "n_eligible", 0)
        if (count == 0) != (self.fraction is None):
            raise ContractError("fraction is given exactly when units are eligible")
        if self.fraction is not None:
            fraction = _non_negative(self.fraction, "fraction")
            if fraction > 1.0:
                raise ContractError(f"fraction must be at most 1, got {fraction}")
            self._normalise(fraction=fraction)


@dataclass(frozen=True)
class IntervalCoverage(ContractRecord):
    """How often the predictive interval contained the measured change.

    Attributes:
        n_units: Units judged.
        n_covered: Units whose measured change lies in the interval.
        empirical: ``n_covered / n_units``.
        nominal: Nominal level of the intervals.
        band_low: Smallest accepted count.
        band_high: Largest accepted count.
        band_method: How :func:`~.gate_statistics.coverage_band` found the band.
    """

    n_units: int
    n_covered: int
    empirical: float
    nominal: float
    band_low: int
    band_high: int
    band_method: str

    def __post_init__(self) -> None:
        """Validate the fields."""
        total = require_count(self.n_units, "n_units", 1)
        for name in ("n_covered", "band_low", "band_high"):
            if require_count(getattr(self, name), name, 0) > total:
                raise ContractError(f"{name} exceeds the number of units")
        if self.band_low > self.band_high:
            raise ContractError("the coverage band is reversed")
        require_text(self.band_method, "band_method")
        if self.empirical != self.n_covered / total:
            raise ContractError("empirical is not n_covered / n_units")
        self._normalise(
            empirical=_non_negative(self.empirical, "empirical"),
            nominal=require_open_fraction(self.nominal, "nominal"),
        )


@dataclass(frozen=True)
class ReductionInterval(ContractRecord):
    """Squared-error reduction with a Student t interval on cluster means.

    Attributes:
        estimate: Mean of the cluster means; clusters weigh equally, so it can
            differ from the difference of the two mean squared errors.
        low: Lower bound.
        high: Upper bound.
        confidence: Two-sided confidence.
        n_clusters: Clusters behind the interval.
    """

    estimate: float
    low: float
    high: float
    confidence: float
    n_clusters: int

    def __post_init__(self) -> None:
        """Validate the fields."""
        low, high = require_pair((self.low, self.high), "reduction interval")
        estimate = require_finite(self.estimate, "estimate")
        if not low <= estimate <= high:
            raise ContractError("the estimate lies outside its interval")
        self._normalise(
            estimate=estimate,
            low=low,
            high=high,
            confidence=require_open_fraction(self.confidence, "confidence"),
            n_clusters=require_count(self.n_clusters, "n_clusters", 2),
        )


def skill_from_errors(mse_candidate: float, mse_reference: float) -> float | None:
    """Return ``1 - mse_candidate / mse_reference``; ``None`` for a zero reference."""
    return None if mse_reference == 0.0 else 1.0 - mse_candidate / mse_reference


@dataclass(frozen=True)
class BaselineComparison(ContractRecord):
    """Model against one baseline on the same units.

    Attributes:
        baseline: Baseline name.
        mse_model: Mean squared error of the model.
        mse_baseline: Mean squared error of the baseline.
        skill: ``1 - mse_model / mse_baseline``, or ``None`` when the baseline
            has no error.
        mse_reduction: Baseline minus model squared error with its interval;
            positive when the model is better.
    """

    baseline: str
    mse_model: float
    mse_baseline: float
    skill: float | None
    mse_reduction: ReductionInterval

    def __post_init__(self) -> None:
        """Validate the fields."""
        require_text(self.baseline, "baseline")
        if not isinstance(self.mse_reduction, ReductionInterval):
            raise ContractError("mse_reduction must be a ReductionInterval")
        baseline_error = _non_negative(self.mse_baseline, "mse_baseline")
        if (baseline_error == 0.0) != (self.skill is None):
            raise ContractError("skill is undefined exactly when mse_baseline is zero")
        expected = skill_from_errors(self.mse_model, baseline_error)
        if self.skill is not None and expected is not None:
            skill = require_finite(self.skill, "skill")
            if not math.isclose(skill, expected, abs_tol=CONSISTENCY_TOLERANCE):
                raise ContractError("skill contradicts the mean squared errors")
            self._normalise(skill=skill)
        self._normalise(
            mse_model=_non_negative(self.mse_model, "mse_model"),
            mse_baseline=baseline_error,
        )

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        reduction = ReductionInterval.from_dict(values["mse_reduction"])
        return {**values, "mse_reduction": reduction}


@dataclass(frozen=True)
class QuantityMetrics(ContractRecord):
    """Every number computed for one scored quantity, in its SI unit.

    ``accuracy_multiplier`` is the registered rule rather than a measurement. It
    is kept here so that the accuracy limit can be checked against
    ``noise_floor``. ``interval_sharpness`` has no unit.
    """

    rmse: float
    mae: float
    bias: float
    noise_floor: float
    accuracy_multiplier: float
    interval_sharpness: float
    sign_agreement: SignAgreement
    coverage: IntervalCoverage
    comparisons: tuple[BaselineComparison, ...]

    def __post_init__(self) -> None:
        """Validate the fields."""
        if not isinstance(self.sign_agreement, SignAgreement):
            raise ContractError("sign_agreement must be a SignAgreement")
        if not isinstance(self.coverage, IntervalCoverage):
            raise ContractError("coverage must be an IntervalCoverage")
        self._normalise(
            rmse=_non_negative(self.rmse, "rmse"),
            mae=_non_negative(self.mae, "mae"),
            bias=require_finite(self.bias, "bias"),
            noise_floor=require_positive(self.noise_floor, "noise_floor"),
            accuracy_multiplier=require_positive(
                self.accuracy_multiplier, "accuracy_multiplier"
            ),
            interval_sharpness=_non_negative(
                self.interval_sharpness, "interval_sharpness"
            ),
            comparisons=require_records(
                self.comparisons, BaselineComparison, "comparisons"
            ),
        )
        for item in self.comparisons:
            if not math.isclose(
                item.mse_model, self.rmse**2, rel_tol=CONSISTENCY_TOLERANCE
            ):
                raise ContractError(f"{item.baseline}: mse_model is not rmse squared")

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        return {
            **values,
            "sign_agreement": SignAgreement.from_dict(values["sign_agreement"]),
            "coverage": IntervalCoverage.from_dict(values["coverage"]),
            "comparisons": BaselineComparison._decode_many(
                values["comparisons"], "comparisons"
            ),
        }


@dataclass(frozen=True)
class ErrorSummary(ContractRecord):
    """Error of one baseline."""

    rmse: float
    mae: float
    bias: float

    def __post_init__(self) -> None:
        """Validate the fields."""
        self._normalise(
            rmse=_non_negative(self.rmse, "rmse"),
            mae=_non_negative(self.mae, "mae"),
            bias=require_finite(self.bias, "bias"),
        )


@dataclass(frozen=True)
class BaselineBenchmark(ContractRecord):
    """The two baselines compared with each other where no model could be run.

    It says how hard the data set is for a future model. It has no model
    prediction and therefore supports no claim, which the record enforces.

    Attributes:
        quantity: Scored quantity.
        unit: Its SI unit.
        n_units: Held-out units.
        n_clusters: Independent clusters.
        no_change: Error of the ``no_change`` baseline.
        kinematic_regression: Error of the ``kinematic_regression`` baseline.
        regression_skill: ``1 - mse_regression / mse_no_change``, or ``None``.
        mse_reduction: No-change minus regression squared error with its
            interval.
        supports_claim: Always false.
    """

    schema: ClassVar[str] = "ud-baseline-benchmark/v1"

    quantity: str
    unit: str
    n_units: int
    n_clusters: int
    no_change: ErrorSummary
    kinematic_regression: ErrorSummary
    regression_skill: float | None
    mse_reduction: ReductionInterval
    supports_claim: bool = False

    def __post_init__(self) -> None:
        """Validate the fields."""
        if self.supports_claim is not False:
            raise ContractError("a baseline benchmark supports no claim")
        require_scored_unit(self.quantity, self.unit)
        require_count(self.n_units, "n_units", 1)
        require_count(self.n_clusters, "n_clusters", 2)
        for name in (NO_CHANGE, KINEMATIC_REGRESSION):
            if not isinstance(getattr(self, name), ErrorSummary):
                raise ContractError(f"{name} must be an ErrorSummary")
        if not isinstance(self.mse_reduction, ReductionInterval):
            raise ContractError("mse_reduction must be a ReductionInterval")
        if self.regression_skill is not None:
            require_finite(self.regression_skill, "regression_skill")

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        return {
            **values,
            NO_CHANGE: ErrorSummary.from_dict(values[NO_CHANGE]),
            KINEMATIC_REGRESSION: ErrorSummary.from_dict(values[KINEMATIC_REGRESSION]),
            "mse_reduction": ReductionInterval.from_dict(values["mse_reduction"]),
        }
