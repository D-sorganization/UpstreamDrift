"""Error metrics over held-out units of one quantity (epic #17175, MPL-10).

Every function takes units of a single quantity in SI units and refuses an empty
or mixed sequence. Nothing here chooses a threshold: the limits come from the
:class:`~.protocol.ScoringProtocol`, and the scorecard applies them.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, ClassVar, Final

import numpy as np
from numpy.typing import NDArray

from src.shared.python.prediction_validation.baselines import (
    KINEMATIC_REGRESSION,
    NO_CHANGE,
    REQUIRED_BASELINES,
    no_change_prediction,
)
from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
    SplitLeakError,
)
from src.shared.python.prediction_validation.gate_statistics import (
    cluster_mean_interval,
    coverage_band,
    interval_sharpness,
)
from src.shared.python.prediction_validation.intervention import InterventionSpec
from src.shared.python.prediction_validation.measurement import MeasuredChange
from src.shared.python.prediction_validation.protocol import (
    GateSettings,
    ResolvedThreshold,
    ScoringProtocol,
)
from src.shared.python.prediction_validation.receipt import (
    PredictedChange,
    PredictionReceipt,
)
from src.shared.python.prediction_validation.vocabulary import (
    SCORED_QUANTITIES,
    AdaptationAssumption,
    ContractRecord,
    PredictionStatus,
    SplitRole,
    require_count,
    require_finite,
    require_finite_mapping,
    require_open_fraction,
    require_pair,
    require_positive,
    require_records,
    require_scored_unit,
    require_text,
)

__all__ = [
    "CONSISTENCY_TOLERANCE",
    "SIGN_ELIGIBILITY_STANDARD_ERRORS",
    "BaselineBenchmark",
    "BaselineComparison",
    "BaselineUnit",
    "ErrorSummary",
    "IntervalCoverage",
    "QuantityMetrics",
    "ReductionInterval",
    "ScoredUnit",
    "SignAgreement",
    "benchmark_baselines",
    "bias",
    "compare_with_baseline",
    "compute_metrics",
    "duplicate_unit_ids",
    "interval_coverage",
    "leaked_unit_ids",
    "mae",
    "noise_floor",
    "rmse",
    "sharpness",
    "sign_agreement",
    "skill_score",
]

#: Rounding allowed when a record is compared with its own numbers.
CONSISTENCY_TOLERANCE: Final = 1e-9
#: A measured change must exceed this many standard errors to have a sign.
SIGN_ELIGIBILITY_STANDARD_ERRORS: Final = 2.0


def _non_negative(value: object, name: str) -> float:
    number = require_finite(value, name)
    if number < 0.0:
        raise ContractError(f"{name} must not be negative, got {number}")
    return number


@dataclass(frozen=True)
class BaselineUnit(ContractRecord):
    """One held-out comparison with baseline predictions but no model prediction.

    Attributes:
        unit_id: Identifier within the split plan.
        cluster_id: Independent cluster: the subject, or the randomised block of
            a study with one subject.
        measured: Measured change.
        baseline_changes: Predicted change per baseline name.
    """

    unit_id: str
    cluster_id: str
    measured: MeasuredChange
    baseline_changes: Mapping[str, float] = field(hash=False)

    def __post_init__(self) -> None:
        """Validate and freeze the fields."""
        _check_unit(self)

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        return {**values, "measured": MeasuredChange.from_dict(values["measured"])}


@dataclass(frozen=True)
class ScoredUnit(ContractRecord):
    """One held-out comparison of a model prediction with a measurement.

    The unit holds the receipt itself. The prediction, its interval, the plant
    and the assumption are read from it, so none of them can be restated.

    Attributes:
        receipt: Prediction for the intervention that was measured.
        measured: Measured change.
        cluster_id: Independent cluster: the subject, or the randomised block of
            a study with one subject.
        baseline_changes: Predicted change per baseline name.

    Raises:
        ContractError: If a field is malformed.
        ScoringRefusedError: If the receipt is blocked, answers a no-op, or has
            no predictive interval for the measured quantity.
    """

    receipt: PredictionReceipt
    measured: MeasuredChange
    cluster_id: str
    baseline_changes: Mapping[str, float] = field(hash=False)

    def __post_init__(self) -> None:
        """Validate and freeze the fields."""
        if not isinstance(self.receipt, PredictionReceipt):
            raise ContractError("receipt must be a PredictionReceipt")
        _check_unit(self)
        name = f"{self.unit_id} {self.quantity}"
        if self.receipt.status is not PredictionStatus.PREDICTED:
            reasons = "; ".join(self.receipt.blockers)
            raise ScoringRefusedError(f"{name}: the prediction is blocked: {reasons}")
        if self._question.is_no_op:
            raise ScoringRefusedError(f"{name}: a no-op must not be scored")
        if self._predicted.predictive_interval is None:
            raise ScoringRefusedError(f"{name}: the receipt has no predictive interval")

    @property
    def unit_id(self) -> str:
        """Id of the measured change, with the cluster unless the id implies it."""
        if self.cluster_id in (self.subject_id, self.measured.block_id):
            return self.measured.unit_id
        return f"{self.measured.unit_id}@{self.cluster_id}"

    @property
    def subject_id(self) -> str:
        """Subject of the measured change."""
        return self.measured.subject_id

    @property
    def quantity(self) -> str:
        """Quantity of the measured change."""
        return self.measured.quantity

    @property
    def _question(self) -> InterventionSpec:
        """Intervention the receipt answers."""
        return self.receipt.intervention

    @property
    def _predicted(self) -> PredictedChange:
        """Predicted change of the measured quantity."""
        for change in self.receipt.changes:
            if change.quantity == self.quantity:
                return change
        raise ScoringRefusedError(
            f"{self.unit_id}: the receipt does not predict {self.quantity}"
        )

    @property
    def model_change(self) -> float:
        """Change the model predicted."""
        return self._predicted.change

    @property
    def model_predictive_interval(self) -> tuple[float, float]:
        """Predictive interval, which includes shot-to-shot noise."""
        return require_pair(self._predicted.predictive_interval, "predictive_interval")

    @property
    def interval_level(self) -> float:
        """Nominal level of the predictive interval."""
        return require_open_fraction(self.receipt.interval_level, "interval_level")

    @property
    def plant(self) -> tuple[str, str]:
        """Id and version of the plant that predicted."""
        return self.receipt.plant_id, self.receipt.plant_version

    @property
    def adaptation_assumption(self) -> AdaptationAssumption:
        """Assumed golfer response behind the prediction."""
        return self.receipt.adaptation_assumption

    @property
    def populations(self) -> frozenset[str]:
        """Populations the receipt's claims name."""
        return frozenset(claim.population for claim in self.receipt.claims)

    @property
    def intervention_kind(self) -> str:
        """Kind of change that was predicted."""
        return self._question.kind

    @property
    def intervention_digest(self) -> str:
        """Digest of the question the receipt answers."""
        return self._question.digest()

    @property
    def receipt_digest(self) -> str:
        """Digest of the whole receipt."""
        return self.receipt.digest()

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        return {
            **values,
            "receipt": PredictionReceipt.from_dict(values["receipt"]),
            "measured": MeasuredChange.from_dict(values["measured"]),
        }


def _check_unit(unit: BaselineUnit | ScoredUnit) -> None:
    if not isinstance(unit.measured, MeasuredChange):
        raise ContractError("measured must be a MeasuredChange")
    require_text(unit.cluster_id, "cluster_id")
    require_text(unit.unit_id, "unit_id")
    changes = require_finite_mapping(unit.baseline_changes, "baseline_changes")
    # A non-zero "no change" would be an easier opponent under a trusted name.
    if changes.get(NO_CHANGE, no_change_prediction()) != no_change_prediction():
        raise ContractError(f"{unit.unit_id}: the {NO_CHANGE} baseline must be zero")
    object.__setattr__(unit, "baseline_changes", changes)


AnyUnit = BaselineUnit | ScoredUnit


def leaked_unit_ids(
    units: Iterable[AnyUnit], calibration_unit_ids: frozenset[str]
) -> tuple[str, ...]:
    """Return units that calibration also used.

    The identifiers of the underlying measurement count too, so renaming a unit
    does not hide a leak.
    """
    return tuple(
        sorted(
            {
                unit.unit_id
                for unit in units
                if {unit.unit_id, unit.measured.unit_id, unit.measured.cell_id}
                & calibration_unit_ids
            }
        )
    )


def duplicate_unit_ids(units: Sequence[AnyUnit]) -> tuple[str, ...]:
    """Return units counted more than once for the same quantity."""
    names = Counter((unit.unit_id, unit.measured.quantity) for unit in units)
    records = Counter(unit.measured for unit in units)
    return tuple(
        sorted(
            {
                unit.unit_id
                for unit in units
                if names[(unit.unit_id, unit.measured.quantity)] > 1
                or records[unit.measured] > 1
            }
        )
    )


def _require_one_quantity(units: Sequence[AnyUnit]) -> str:
    quantities = {unit.measured.quantity for unit in units}
    if len(quantities) != 1:
        raise ScoringRefusedError(
            f"metrics need units of exactly one quantity, got {sorted(quantities)}"
        )
    return quantities.pop()


def _measured(units: Sequence[AnyUnit]) -> NDArray[np.float64]:
    return np.array([unit.measured.change for unit in units])


def _model_errors(units: Sequence[ScoredUnit]) -> NDArray[np.float64]:
    _require_one_quantity(units)
    return np.array([unit.model_change for unit in units]) - _measured(units)


def _baseline_errors(units: Sequence[AnyUnit], baseline: str) -> NDArray[np.float64]:
    _require_one_quantity(units)
    missing = sorted(u.unit_id for u in units if baseline not in u.baseline_changes)
    if missing:
        raise ScoringRefusedError(f"baseline {baseline!r} is missing from {missing}")
    predicted = np.array([unit.baseline_changes[baseline] for unit in units])
    return predicted - _measured(units)


def _mean_square(errors: NDArray[np.float64]) -> float:
    return float(np.mean(errors**2))


def rmse(units: Sequence[ScoredUnit]) -> float:
    """Return the root-mean-square error of the model."""
    return float(np.sqrt(_mean_square(_model_errors(units))))


def mae(units: Sequence[ScoredUnit]) -> float:
    """Return the mean absolute error of the model."""
    return float(np.mean(np.abs(_model_errors(units))))


def bias(units: Sequence[ScoredUnit]) -> float:
    """Return the mean of model minus measured change."""
    return float(np.mean(_model_errors(units)))


def noise_floor(units: Sequence[AnyUnit], threshold: ResolvedThreshold) -> float:
    """Return the root-mean-square standard error of the measured changes.

    It uses the repeatability resolved before held-out data was read, never the
    variance of the held-out shots.
    """
    return float(np.sqrt(_mean_square(_change_noise(units, threshold))))


def _change_noise(
    units: Sequence[AnyUnit], threshold: ResolvedThreshold
) -> NDArray[np.float64]:
    """Return the standard error of each measured change."""
    quantity = _require_one_quantity(units)
    if threshold.quantity != quantity:
        raise ScoringRefusedError(
            f"threshold for {threshold.quantity!r} applied to {quantity!r}"
        )
    return np.array(
        [
            threshold.change_noise_sd(u.measured.n_baseline, u.measured.n_intervention)
            for u in units
        ]
    )


def sharpness(
    units: Sequence[ScoredUnit], threshold: ResolvedThreshold, level: float
) -> float:
    """Return the median interval width over the width that noise alone needs."""
    bounds = np.array([unit.model_predictive_interval for unit in units])
    noise = _change_noise(units, threshold)
    return interval_sharpness(bounds[:, 1] - bounds[:, 0], noise, level=level)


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


def sign_agreement(units: Sequence[ScoredUnit]) -> SignAgreement:
    """Return sign agreement; a predicted change of zero never agrees."""
    _require_one_quantity(units)
    measured = _measured(units)
    errors = np.array([unit.measured.standard_error for unit in units])
    eligible = np.abs(measured) > SIGN_ELIGIBILITY_STANDARD_ERRORS * errors
    count = int(eligible.sum())
    if count == 0:
        return SignAgreement(0, None)
    predicted = np.array([unit.model_change for unit in units])
    agrees = np.sign(predicted[eligible]) == np.sign(measured[eligible])
    return SignAgreement(count, float(agrees.mean()))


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


#: Quantities of one study share a design, so their band is simulated once.
_coverage_band = lru_cache(maxsize=32)(coverage_band)


def interval_coverage(
    units: Sequence[ScoredUnit], protocol: ScoringProtocol
) -> IntervalCoverage:
    """Return the empirical coverage with its acceptance band.

    The band allows for units of one cluster erring together and for several
    quantities being judged at once.

    ``shadow_tracker.evaluation.compute_empirical_coverage`` is not reused: it
    judges coverage with a fixed tolerance and does not return the covered count
    that the band needs.
    """
    _require_one_quantity(units)
    measured = _measured(units)
    bounds = np.array([unit.model_predictive_interval for unit in units])
    covered = int(((bounds[:, 0] <= measured) & (measured <= bounds[:, 1])).sum())
    gates = protocol.gates
    band = _coverage_band(
        tuple(sorted(Counter(unit.cluster_id for unit in units).values())),
        level=protocol.interval_level,
        confidence=protocol.quantity_band_confidence,
        within_cluster_correlation=gates.within_cluster_correlation,
        draws=gates.coverage_band_draws,
        seed=gates.coverage_band_seed,
    )
    return IntervalCoverage(
        n_units=len(units),
        n_covered=covered,
        empirical=covered / len(units),
        nominal=protocol.interval_level,
        band_low=band.low,
        band_high=band.high,
        band_method=band.method,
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


def _reduction_interval(
    reference: NDArray[np.float64],
    candidate: NDArray[np.float64],
    units: Sequence[AnyUnit],
    confidence: float,
) -> ReductionInterval:
    """Return the squared-error reduction from ``reference`` to ``candidate``."""
    clusters = [unit.cluster_id for unit in units]
    if len(set(clusters)) < 2:
        raise ScoringRefusedError("a cluster interval needs at least two clusters")
    interval = cluster_mean_interval(
        reference**2 - candidate**2,
        clusters,
        confidence=confidence,
    )
    return ReductionInterval(
        estimate=interval.estimate,
        low=interval.low,
        high=interval.high,
        confidence=confidence,
        n_clusters=interval.n_clusters,
    )


def _skill(mse_candidate: float, mse_reference: float) -> float | None:
    return None if mse_reference == 0.0 else 1.0 - mse_candidate / mse_reference


def skill_score(units: Sequence[ScoredUnit], baseline: str) -> float | None:
    """Return ``1 - mse_model / mse_baseline``; ``None`` for a perfect baseline."""
    return _skill(
        _mean_square(_model_errors(units)),
        _mean_square(_baseline_errors(units, baseline)),
    )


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
        expected = _skill(self.mse_model, baseline_error)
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


def compare_with_baseline(
    units: Sequence[ScoredUnit], baseline: str, confidence: float
) -> BaselineComparison:
    """Compare the model with one baseline, with an interval over clusters.

    Args:
        units: Units of one quantity.
        baseline: Baseline name.
        confidence: Two-sided confidence of the interval; the scorecard uses
            :attr:`~.protocol.ScoringProtocol.quantity_baseline_confidence`.
    """
    model = _model_errors(units)
    reference = _baseline_errors(units, baseline)
    return BaselineComparison(
        baseline=baseline,
        mse_model=_mean_square(model),
        mse_baseline=_mean_square(reference),
        skill=skill_score(units, baseline),
        mse_reduction=_reduction_interval(reference, model, units, confidence),
    )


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


def compute_metrics(
    units: Sequence[ScoredUnit], protocol: ScoringProtocol
) -> QuantityMetrics:
    """Return all metrics of one quantity under the protocol's settings."""
    threshold = protocol.threshold_for(_require_one_quantity(units))
    confidence = protocol.quantity_baseline_confidence
    return QuantityMetrics(
        rmse=rmse(units),
        mae=mae(units),
        bias=bias(units),
        noise_floor=noise_floor(units, threshold),
        accuracy_multiplier=threshold.accuracy_multiplier,
        interval_sharpness=sharpness(units, threshold, protocol.interval_level),
        sign_agreement=sign_agreement(units),
        coverage=interval_coverage(units, protocol),
        comparisons=tuple(
            compare_with_baseline(units, name, confidence)
            for name in protocol.baselines
        ),
    )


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


def _summary(errors: NDArray[np.float64]) -> ErrorSummary:
    return ErrorSummary(
        rmse=float(np.sqrt(_mean_square(errors))),
        mae=float(np.mean(np.abs(errors))),
        bias=float(np.mean(errors)),
    )


def benchmark_baselines(
    units: Sequence[BaselineUnit],
    gates: GateSettings,
    calibration_unit_ids: frozenset[str],
) -> BaselineBenchmark:
    """Compare ``kinematic_regression`` with ``no_change`` on held-out units.

    Raises:
        SplitLeakError: If a unit is not held out or was used in calibration.
        ScoringRefusedError: On repeated units, a missing baseline, mixed
            quantities, or fewer units or clusters than the gates require.
    """
    quantity = _require_one_quantity(units)
    leaked = set(leaked_unit_ids(units, calibration_unit_ids)) | {
        unit.unit_id for unit in units if unit.measured.split_role != SplitRole.HELD_OUT
    }
    if leaked:
        raise SplitLeakError(f"units are not held out: {sorted(leaked)}")
    repeated = duplicate_unit_ids(units)
    if repeated:
        raise ScoringRefusedError(f"units are counted twice: {list(repeated)}")
    n_clusters = len({unit.cluster_id for unit in units})
    if len(units) < gates.min_units or n_clusters < gates.min_clusters:
        raise ScoringRefusedError(
            f"{quantity}: {len(units)} units in {n_clusters} clusters; the protocol "
            f"needs {gates.min_units} units in {gates.min_clusters} clusters"
        )
    ordered = sorted(units, key=lambda unit: unit.unit_id)
    errors = {name: _baseline_errors(ordered, name) for name in REQUIRED_BASELINES}
    reference, regression = errors[NO_CHANGE], errors[KINEMATIC_REGRESSION]
    return BaselineBenchmark(
        quantity=quantity,
        unit=SCORED_QUANTITIES[quantity],
        n_units=len(units),
        n_clusters=n_clusters,
        no_change=_summary(reference),
        kinematic_regression=_summary(regression),
        regression_skill=_skill(_mean_square(regression), _mean_square(reference)),
        mse_reduction=_reduction_interval(
            reference, regression, ordered, gates.baseline_test_confidence
        ),
    )
