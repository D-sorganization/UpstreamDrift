"""Error metrics over held-out units of one quantity (epic #17175, MPL-10).

Every function takes units of a single quantity in SI units and refuses an empty
or mixed sequence. Nothing here chooses a threshold: the limits come from the
:class:`~.protocol.ScoringProtocol`, and the scorecard applies them.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from src.shared.python.prediction_validation.baselines import (
    DERIVED_BASELINES,
    KINEMATIC_REGRESSION,
    NO_CHANGE,
    REQUIRED_BASELINES,
    doubled_prediction_change,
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
from src.shared.python.prediction_validation.scoring_records import (
    CONSISTENCY_TOLERANCE,
    BaselineBenchmark,
    BaselineComparison,
    ErrorSummary,
    IntervalCoverage,
    QuantityMetrics,
    ReductionInterval,
    SignAgreement,
    skill_from_errors,
)
from src.shared.python.prediction_validation.vocabulary import (
    SCORED_QUANTITIES,
    AdaptationAssumption,
    ContractRecord,
    PredictionStatus,
    SplitRole,
    require_finite_mapping,
    require_open_fraction,
    require_pair,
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

#: A measured change must exceed this many standard errors to have a sign.
SIGN_ELIGIBILITY_STANDARD_ERRORS: Final = 2.0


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
    if baseline in DERIVED_BASELINES:
        return _derived_changes(units, baseline) - _measured(units)
    missing = sorted(u.unit_id for u in units if baseline not in u.baseline_changes)
    if missing:
        raise ScoringRefusedError(f"baseline {baseline!r} is missing from {missing}")
    predicted = np.array([unit.baseline_changes[baseline] for unit in units])
    return predicted - _measured(units)


def _derived_changes(units: Sequence[AnyUnit], baseline: str) -> NDArray[np.float64]:
    """Return the doubled model change of each unit.

    The value comes from the receipt alone. A caller's number under this name is
    refused even if it is right, because the comparison bounds the size of the
    prediction only while nobody can choose it.
    """
    supplied = sorted(u.unit_id for u in units if baseline in u.baseline_changes)
    if supplied:
        raise ScoringRefusedError(
            f"{baseline!r} is derived from the prediction and must not be supplied: "
            f"{supplied}"
        )
    changes = []
    for unit in units:
        if not isinstance(unit, ScoredUnit):
            raise ScoringRefusedError(f"{unit.unit_id}: {baseline!r} needs a model")
        changes.append(doubled_prediction_change(unit.model_change))
    return np.array(changes)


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


def skill_score(units: Sequence[ScoredUnit], baseline: str) -> float | None:
    """Return ``1 - mse_model / mse_baseline``; ``None`` for a perfect baseline."""
    return skill_from_errors(
        _mean_square(_model_errors(units)),
        _mean_square(_baseline_errors(units, baseline)),
    )


def compare_with_baseline(
    units: Sequence[ScoredUnit], baseline: str, confidence: float
) -> BaselineComparison:
    """Compare the model with one baseline, with an interval over clusters.

    With predictions ``p`` and measured changes ``y`` the squared-error reduction
    is ``p * (2 * y - p)`` against ``no_change`` and ``p * (3 * p - 2 * y)``
    against :data:`~.baselines.DOUBLED_PREDICTION`. The first is positive on
    average when the slope of ``y`` on ``p`` through the origin exceeds 0.5, the
    second when it is below 1.5. Only the two together say that the size of the
    change was predicted: the first alone is passed most easily by a prediction
    shrunk towards zero.

    Args:
        units: Units of one quantity.
        baseline: Baseline name, or a name in
            :data:`~.baselines.DERIVED_BASELINES`.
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
            for name in (*protocol.baselines, *protocol.gates.derived_comparisons)
        ),
    )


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
        regression_skill=skill_from_errors(
            _mean_square(regression), _mean_square(reference)
        ),
        mse_reduction=_reduction_interval(
            reference, regression, ordered, gates.baseline_test_confidence
        ),
    )
