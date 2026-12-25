"""Predicted outcome changes for declared interventions (MPL-4, MPL-15).

Both conditions are evaluated with the same parameter draws, so the parameter
uncertainty common to both cancels in the change. A question that cannot be
answered gets a ``blocked`` receipt with reasons and no numbers.

Using a :class:`~.plant.PredictionPlant` here: ``simulate`` refuses parameters
outside its domain by raising a ``PredictionValidationError``, normally
``ContractError``. Any such refusal, for the mean or for a single draw, blocks the
receipt and becomes its reason. Every other exception, including a plain
``ValueError``, is a defect of the plant and propagates to the caller, because a
blocked receipt would disguise it as a scientific refusal.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from src.shared.python.prediction_validation.claim_record import ClaimRecord
from src.shared.python.prediction_validation.errors import (
    ContractError,
    PredictionValidationError,
)
from src.shared.python.prediction_validation.gate_statistics import (
    student_t_variates,
)
from src.shared.python.prediction_validation.intervention import InterventionSpec
from src.shared.python.prediction_validation.plant import (
    ParameterEstimate,
    PredictionPlant,
    checked_nuisance_parameters,
    plant_identity,
)
from src.shared.python.prediction_validation.prerequisites import (
    Prerequisite,
    path_blockers,
)
from src.shared.python.prediction_validation.receipt import (
    NoiseModel,
    PredictedChange,
    PredictionReceipt,
)
from src.shared.python.prediction_validation.vocabulary import (
    ADMITTED_ADAPTATION_ASSUMPTIONS,
    LEAST_SQUARES_FIT,
    SCORED_QUANTITIES,
    ClaimTier,
    PredictionStatus,
    require_count,
    require_finite,
    require_scorable,
    require_text,
)

__all__ = ["PredictionSettings", "predict_intervention", "predict_sweep"]

FloatArray = NDArray[np.float64]

#: Absorbs rounding in ``2 / (1 - level)``, for example at level 0.9.
_COUNT_ROUNDING: Final = 1e-9
#: Relative rounding allowed when a declared nuisance variance is compared.
_VARIANCE_ROUNDING: Final = 1e-9


@dataclass(frozen=True, kw_only=True)
class PredictionSettings:
    """Sampling, interval and labelling choices of a prediction.

    Attributes:
        n_samples: Parameter draws, at least ``2 / (1 - interval_level)``. Each
            interval bound then lies between two draws. The stated coverage
            holds at that minimum too; more draws make the bounds steadier.
        seed: Seed of the parameter draws and the shot noise.
        interval_level: Coverage level of both intervals, inside (0, 1).
        population: Who the claims cover.
        noise_model: Shot noise behind predictive intervals, if any.
        prerequisites: Audit findings to gate on; ``None`` reads the committed
            ledger.

    Raises:
        ContractError: If a value is out of range.
    """

    n_samples: int
    seed: int
    interval_level: float
    population: str
    noise_model: NoiseModel | None = None
    prerequisites: tuple[Prerequisite, ...] | None = None

    def __post_init__(self) -> None:
        """Validate the fields."""
        level = require_finite(self.interval_level, "interval_level")
        if not 0.0 < level < 1.0:
            raise ContractError(f"interval_level must be inside (0, 1), got {level}")
        minimum = math.ceil(2.0 / (1.0 - level) - _COUNT_ROUNDING)
        require_count(self.n_samples, "n_samples", minimum)
        require_count(self.seed, "seed", 0)
        require_text(self.population, "population")
        if self.noise_model is not None and not isinstance(
            self.noise_model, NoiseModel
        ):
            raise ContractError("noise_model must be a NoiseModel or None")


@dataclass(frozen=True)
class _Run:
    """Inputs and random draws shared by every spec of one call."""

    plant: PredictionPlant
    estimate: ParameterEstimate
    settings: PredictionSettings
    blockers: tuple[str, ...]
    #: The mean in row 0, then one row per draw; empty when blocked.
    parameters: FloatArray
    #: Standard normal variates, one column per outcome quantity.
    noise: FloatArray
    #: Outcomes by baseline condition; a sweep usually has only one baseline.
    baselines: dict[tuple[tuple[str, float], ...], FloatArray] = field(
        default_factory=dict
    )

    def outcomes(self, condition: Mapping[str, float]) -> FloatArray:
        """Simulate every parameter row; columns follow the plant's outcomes."""
        names = self.estimate.names
        quantities = self.plant.outcome_quantities
        rows = []
        for values in self.parameters.tolist():
            result = self.plant.simulate(
                dict(zip(names, values, strict=True)), condition
            )
            missing = [name for name in quantities if name not in result]
            if missing:
                raise ContractError(f"the plant returned no {missing}")
            rows.append([float(result[name]) for name in quantities])
        return np.array(rows)

    def baseline_outcomes(self, condition: Mapping[str, float]) -> FloatArray:
        """Return the outcomes under a baseline, simulated once per call."""
        key = tuple(sorted(condition.items()))
        if key not in self.baselines:
            self.baselines[key] = self.outcomes(condition)
        return self.baselines[key]


def _identity_blockers(
    plant: PredictionPlant, estimate: ParameterEstimate
) -> tuple[str, ...]:
    """Refuse parameters fitted on another plant or another configuration."""
    if estimate.plant_identity is None:
        return ()
    identity = plant_identity(plant)
    if estimate.plant_identity == identity:
        return ()
    return (
        f"the estimate was fitted on plant {estimate.plant_identity}, but this "
        f"plant is {identity}",
    )


def _nuisance_blockers(
    plant: PredictionPlant, estimate: ParameterEstimate
) -> tuple[str, ...]:
    """Refuse an estimate that takes away part of a numerical allowance.

    Shifting the mean or correlating the allowance with another parameter
    narrows it just as a smaller variance does.
    """
    blockers: tuple[str, ...] = ()
    for name, (mean, spread) in checked_nuisance_parameters(plant).items():
        index = estimate.names.index(name)
        row = estimate.covariance[index]
        faults = []
        if row[index] < spread**2 * (1.0 - _VARIANCE_ROUNDING):
            faults.append(f"variance {row[index]:.6g} is below {spread**2:.6g}")
        if estimate.mean[index] != mean:
            faults.append(f"mean {estimate.mean[index]:.6g} is not {mean:.6g}")
        if any(value != 0.0 for i, value in enumerate(row) if i != index):
            faults.append("it is correlated with another parameter")
        if faults:
            blockers += (
                f"{name} is a numerical allowance of the plant and must keep its "
                f"declared distribution: {', '.join(faults)}",
            )
    return blockers


def _start_run(
    plant: PredictionPlant, estimate: ParameterEstimate, settings: PredictionSettings
) -> _Run:
    for quantity in plant.outcome_quantities:
        require_scorable(quantity)
    # The ledger knows the findings of the plant and its stages; it may declare more.
    blockers = path_blockers(
        plant.plant_id,
        tuple(plant.required_prerequisites),
        tuple(stage.model_id for stage in plant.stage_provenance()),
        settings.prerequisites,
    )
    if set(estimate.names) != set(plant.subject_parameter_names):
        blockers += (
            f"the estimate covers {sorted(estimate.names)}, but the plant needs "
            f"exactly {sorted(plant.subject_parameter_names)}",
        )
    else:
        blockers += _nuisance_blockers(plant, estimate)
    blockers += _identity_blockers(plant, estimate)
    n_outcomes = len(plant.outcome_quantities)
    parameters: FloatArray = np.empty((0, len(estimate.names)))
    noise: FloatArray = np.empty((0, n_outcomes))
    if not blockers:
        rng = np.random.default_rng(settings.seed)
        # Parameters first, so adding a noise model leaves expected_interval as is.
        draws = estimate.sample(rng, settings.n_samples)
        parameters = np.vstack([np.array(estimate.mean), draws])
        noise = rng.standard_normal((settings.n_samples, n_outcomes))
    return _Run(plant, estimate, settings, blockers, parameters, noise)


def _spec_blockers(run: _Run, spec: InterventionSpec) -> tuple[str, ...]:
    blockers = run.blockers
    if spec.adaptation_assumption not in ADMITTED_ADAPTATION_ASSUMPTIONS:
        admitted = sorted(item.value for item in ADMITTED_ADAPTATION_ASSUMPTIONS)
        blockers += (
            f"adaptation assumption {spec.adaptation_assumption.value!r} is not "
            f"admitted; admitted: {admitted}",
        )
    given = set(spec.baseline_condition)
    needed = set(run.plant.condition_parameter_names)
    if given != needed:
        blockers += (
            "the conditions must set exactly the plant's condition parameters; "
            f"missing {sorted(needed - given)}, unknown {sorted(given - needed)}",
        )
    return blockers


def _non_finite_blockers(
    quantities: Sequence[str], outcomes: FloatArray, side: str
) -> tuple[str, ...]:
    finite = [bool(np.isfinite(column).all()) for column in outcomes.T]
    return tuple(
        f"simulated {name} is not finite under the {side} condition"
        for name, is_finite in zip(quantities, finite, strict=True)
        if not is_finite
    )


def _blocked(
    run: _Run, spec: InterventionSpec, blockers: Sequence[str]
) -> PredictionReceipt:
    return PredictionReceipt.blocked(
        intervention=spec,
        plant_id=run.plant.plant_id,
        plant_version=run.plant.plant_version,
        blockers=blockers,
        parameter_source=run.estimate.source,
        calibration_digest=run.estimate.calibration_digest,
        stages=run.plant.stage_provenance(),
    )


def _interval(samples: FloatArray, level: float) -> tuple[float, float]:
    """Return the equal-tailed interval of ``samples``.

    The Weibull definition is the unbiased one for order statistics: a further
    draw falls inside with probability ``level`` for any number of draws. NumPy's
    default gives 82 % at 20 draws and 86 % at 40 for a nominal 90 %.
    """
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(samples, [tail, 1.0 - tail], method="weibull")
    return float(low), float(high)


def _change_noise_sd(
    settings: PredictionSettings, spec: InterventionSpec, quantity: str
) -> float | None:
    """Return the noise of a measured mean difference; ``None`` if not modelled."""
    model = settings.noise_model
    if model is None or quantity not in model.repeatability_sd:
        return None
    if spec.is_no_op:
        # The identity contract: a no-op receipt has zero-width intervals.
        return 0.0
    shots = 1.0 / model.shots_baseline + 1.0 / model.shots_intervention
    return model.repeatability_sd[quantity] * math.sqrt(shots)


def _noise_variates(run: _Run, column: int, quantity: str) -> FloatArray:
    """Return standard draws, wider if the noise was estimated from few changes."""
    model = run.settings.noise_model
    freedom = None if model is None else model.degrees_of_freedom
    draws = run.noise[:, column]
    if freedom is None or quantity not in freedom:
        return draws
    return student_t_variates(draws, freedom[quantity])


def _changes(
    run: _Run, spec: InterventionSpec, before: FloatArray, after: FloatArray
) -> tuple[PredictedChange, ...]:
    level = run.settings.interval_level
    differences = after - before
    changes = []
    for column, quantity in enumerate(run.plant.outcome_quantities):
        sampled = differences[1:, column]
        noise_sd = _change_noise_sd(run.settings, spec, quantity)
        predictive = (
            None
            if noise_sd is None
            else _interval(
                sampled + noise_sd * _noise_variates(run, column, quantity), level
            )
        )
        changes.append(
            PredictedChange(
                quantity=quantity,
                unit=SCORED_QUANTITIES[quantity],
                baseline_value=float(before[0, column]),
                predicted_value=float(after[0, column]),
                change=float(differences[0, column]),
                expected_interval=_interval(sampled, level),
                predictive_interval=predictive,
                interval_level=level,
                historical_error=None,
            )
        )
    return tuple(changes)


def _claim(run: _Run, spec: InterventionSpec, quantity: str) -> ClaimRecord:
    return ClaimRecord(
        tier=ClaimTier.EXPERIMENTAL,
        quantity=quantity,
        population=run.settings.population,
        tolerance=None,
        tolerance_unit=None,
        evidence_reference=None,
        adaptation_assumption=spec.adaptation_assumption,
    )


def _fit_description(estimate: ParameterEstimate) -> dict[str, Any]:
    """Return the receipt fields that describe a fit; a prior has none."""
    if estimate.source != LEAST_SQUARES_FIT:
        return {}
    return {
        "n_calibration_units": estimate.n_calibration_units,
        "reduced_chi_square": estimate.reduced_chi_square,
        "scale_degrees_of_freedom": estimate.scale_degrees_of_freedom,
    }


def _answer(run: _Run, spec: InterventionSpec) -> PredictionReceipt:
    blockers = _spec_blockers(run, spec)
    if blockers:
        return _blocked(run, spec, blockers)
    try:
        before = run.baseline_outcomes(spec.baseline_condition)
        after = run.outcomes(spec.intervention_condition)
    except PredictionValidationError as error:
        return _blocked(run, spec, (f"the plant refused to simulate: {error}",))
    quantities = run.plant.outcome_quantities
    blockers = _non_finite_blockers(
        quantities, before, "baseline"
    ) + _non_finite_blockers(quantities, after, "intervention")
    if blockers:
        return _blocked(run, spec, blockers)
    settings = run.settings
    return PredictionReceipt(
        status=PredictionStatus.PREDICTED,
        intervention=spec,
        plant_id=run.plant.plant_id,
        plant_version=run.plant.plant_version,
        adaptation_assumption=spec.adaptation_assumption,
        parameter_source=run.estimate.source,
        calibration_digest=run.estimate.calibration_digest,
        changes=_changes(run, spec, before, after),
        claims=tuple(_claim(run, spec, quantity) for quantity in quantities),
        blockers=(),
        stages=run.plant.stage_provenance(),
        seed=settings.seed,
        n_samples=settings.n_samples,
        interval_level=settings.interval_level,
        noise_model=settings.noise_model,
        **_fit_description(run.estimate),
    )


def predict_intervention(
    plant: PredictionPlant,
    estimate: ParameterEstimate,
    spec: InterventionSpec,
    settings: PredictionSettings,
) -> PredictionReceipt:
    """Predict the change of every plant outcome for one intervention.

    The change is evaluated at the estimate's mean. ``expected_interval`` is the
    equal-tailed interval of the changes sampled with common random numbers;
    ``predictive_interval`` adds the shot noise of a measured mean difference, with
    Student t draws where the noise model gives degrees of freedom.

    A fit is only valid for the plant it was made with: an estimate that names
    another plant identity, or that narrows a nuisance parameter of the plant,
    is blocked.

    Args:
        plant: Outcome model.
        estimate: Subject parameters with their covariance.
        spec: Declared change of condition.
        settings: Sampling, interval and labelling choices.

    Returns:
        A ``predicted`` receipt with one ``experimental`` claim per change, or a
        ``blocked`` receipt that names every reason found and has no numbers.
    """
    return _answer(_start_run(plant, estimate, settings), spec)


def predict_sweep(
    plant: PredictionPlant,
    estimate: ParameterEstimate,
    specs: Sequence[InterventionSpec],
    settings: PredictionSettings,
) -> tuple[PredictionReceipt, ...]:
    """Return one receipt per spec, in order, from a single estimate.

    All points share the same draws, so differences between points are not
    sampling noise, and each receipt equals the one :func:`predict_intervention`
    returns for its spec. A blocked point does not affect the others.

    Raises:
        ContractError: If there is no spec, or two share an ``intervention_id``.
    """
    items = tuple(specs)
    identifiers = {spec.intervention_id for spec in items}
    if not items or len(identifiers) != len(items):
        raise ContractError("a sweep needs specs with unique intervention ids")
    run = _start_run(plant, estimate, settings)
    return tuple(_answer(run, spec) for spec in items)
