"""Least-squares calibration of one subject's plant parameters (MPL-6, #17181).

Only calibration-role measurements may reach the fit. A fit that did not
converge, ended on a bound, cannot identify every parameter or contradicts the
declared noise is refused; it is never returned as an estimate.

The covariance is a linearisation, and few shots leave parameter errors so large
that the curvature of the plant makes it too narrow. A design is therefore checked
before the fit: at a fixed set of points in the bounds, the chi-square a few
standard deviations away is compared with its quadratic approximation, and the
worst point decides. The verdict follows from the plant, the conditions, the shot
counts, the noise, the bounds and the settings. It does not see the start point
and, with declared noise, no measured value, so all studies of a design are
accepted or refused alike. That matters: a rule that depends on the noise accepts
a selected part of the studies, in which intervals lose their coverage. For the
same reason nothing checks the linearity again at the fit. With pooled weights the
noise itself is estimated, so a design close to the tolerance is accepted for some
studies only; leave a margin there with narrower bounds or more shots.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
from types import MappingProxyType
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult, least_squares
from scipy.stats import chi2

from src.shared.python.estimation.fit_uncertainty import (
    least_squares_parameter_uncertainty,
)
from src.shared.python.prediction_validation.errors import (
    ContractError,
    PredictionValidationError,
    SplitLeakError,
)
from src.shared.python.prediction_validation.measurement import (
    OutcomeMeasurement,
    measurement_set_digest,
)
from src.shared.python.prediction_validation.plant import (
    ParameterEstimate,
    PredictionPlant,
    checked_design_budget,
    checked_nuisance_parameters,
    plant_identity,
)
from src.shared.python.prediction_validation.vocabulary import (
    LEAST_SQUARES_FIT,
    SplitRole,
    record_digest,
    require_count,
    require_finite,
    require_finite_mapping,
    require_open_fraction,
    require_positive,
)

__all__ = ["CalibrationSettings", "calibrate_subject"]

#: Tighter than SciPy's default so noise-free data returns the exact parameters.
_CONVERGENCE_TOLERANCE: Final = 1e-12
#: Above the error of a central-difference Jacobian (about 1e-10), which would
#: otherwise make two confounded parameters look identifiable.
_RANK_TOLERANCE: Final = 1e-7
_DEFAULT_MAX_EVALUATIONS: Final = 200
#: Weights estimated from few shots understate the parameter covariance. On the
#: manufactured plant, 9 degrees of freedom gave nominal 90 % intervals 85 to 87 %
#: coverage; from 30 on it matched declared noise.
_MIN_POOLED_FREEDOM: Final = 30
#: A correct model with correctly declared noise is refused once in a thousand.
_DEFAULT_MISFIT_QUANTILE: Final = 0.999
#: Close to the 1.645 standard deviations that bound a 90 % interval, and beyond.
_DEFAULT_PROBE_SDS: Final = 2.0
#: From 4000 studies per design of the manufactured plant, with the subject at the
#: weakest checked point. Deviation there, then the lowest coverage of any nominal
#: 90 % interval: 1.35, 86.5 % (two shots); 0.48, 88.7 % (six); 0.37, 87.9 %
#: (eight); 0.25, 89.4 % (twelve). The exact 99.9 % binomial range starts at 88.4 %.
#: ``test_documented_calibration_evidence.py`` repeats them. No other plant has
#: been tested.
_DEFAULT_DESIGN_TOLERANCE: Final = 0.25
#: The design is checked at the centre of the bounds and at the corners of their
#: middle half. The outer quarters are room for the solver and for noise.
_DESIGN_FRACTIONS: Final = (0.25, 0.75)
#: Step of the central differences in parameters scaled to [0, 1]. Truncation and
#: round-off are both about 1e-10, far below the rank tolerance.
_DESIGN_STEP: Final = 1e-5

_LINEARITY_FIELDS: Final = ("linearity_probe_sds", "linearity_design_tolerance")

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class CalibrationSettings:
    """Start point, bounds and weighting of a calibration.

    Attributes:
        initial_guess: Start value of every fitted subject parameter, which is
            every one the plant does not declare a nuisance parameter.
        bounds: Finite ``(low, high)`` of every fitted parameter, containing the
            start value strictly. Their widths also scale the parameters. The
            design must support a subject anywhere in the middle half of every
            pair, so wider bounds need more shots. Register the range the
            subjects can have, with a quarter of the width to spare on each side.
        noise_sd: Per-shot standard deviation by quantity, used as weights. With
            ``None`` the pooled within-condition standard deviation of the
            calibration shots is used, because an unweighted sum would add
            metres to radians. That needs at least 30 degrees of freedom per
            quantity; with fewer the fit is refused.
        max_evaluations: Cap on residual evaluations.
        misfit_quantile: With declared ``noise_sd``, a fit is refused when its
            chi-square exceeds this quantile of the chi-square distribution at
            values minus fitted parameters. Unused with pooled weights. At the
            default, with five quantities and three parameters, a declared noise
            is caught in half of all fits when it is too small by a factor of 1.30
            with 12 shots and 1.19 with 28, and in 95 % at 1.53 and 1.32. Below
            that the intervals are too narrow by about the same factor. Pooled
            weights do not have this weakness. The covariance is not widened by a
            reduced chi-square above one, because half of all correct declarations
            give one, and their intervals would then be too wide.
        linearity_probe_sds: Distance of the linearity probes along each
            principal axis of the covariance, in standard deviations.
        linearity_design_tolerance: Accepted relative deviation of the chi-square
            increase from its quadratic approximation, at the worst point of the
            design check.

    Raises:
        ContractError: If a value is not finite or the bounds do not enclose the
            start value.
    """

    initial_guess: Mapping[str, float] = field(hash=False)
    bounds: Mapping[str, tuple[float, float]] = field(hash=False)
    noise_sd: Mapping[str, float] | None = field(default=None, hash=False)
    max_evaluations: int = _DEFAULT_MAX_EVALUATIONS
    misfit_quantile: float = _DEFAULT_MISFIT_QUANTILE
    linearity_probe_sds: float = _DEFAULT_PROBE_SDS
    linearity_design_tolerance: float = _DEFAULT_DESIGN_TOLERANCE

    def __post_init__(self) -> None:
        """Validate and freeze the fields."""
        guess = require_finite_mapping(self.initial_guess, "initial_guess")
        if not isinstance(self.bounds, Mapping) or set(self.bounds) != set(guess):
            raise ContractError("bounds must name exactly the initial_guess parameters")
        bounds: dict[str, tuple[float, float]] = {}
        for name, start in guess.items():
            pair = self.bounds[name]
            if not isinstance(pair, list | tuple) or len(pair) != 2:
                raise ContractError(f"bounds[{name!r}] must be a (low, high) pair")
            low, high = (require_finite(bound, f"bounds[{name!r}]") for bound in pair)
            if not low < start < high:
                raise ContractError(
                    f"{name}: start {start} is not inside bounds ({low}, {high})"
                )
            bounds[name] = (low, high)
        object.__setattr__(self, "initial_guess", guess)
        object.__setattr__(self, "bounds", MappingProxyType(bounds))
        if self.noise_sd is not None:
            noise = require_finite_mapping(self.noise_sd, "noise_sd")
            if min(noise.values()) <= 0.0:
                raise ContractError("every noise_sd must be positive to be a weight")
            object.__setattr__(self, "noise_sd", noise)
        require_count(self.max_evaluations, "max_evaluations", 1)
        quantile = require_open_fraction(self.misfit_quantile, "misfit_quantile")
        object.__setattr__(self, "misfit_quantile", quantile)
        for name in _LINEARITY_FIELDS:
            object.__setattr__(self, name, require_positive(getattr(self, name), name))

    def to_document(self) -> dict[str, object]:
        """Return every setting that can change the fit, JSON-safe."""
        return {
            "initial_guess": dict(self.initial_guess),
            "bounds": {name: list(pair) for name, pair in self.bounds.items()},
            "noise_sd": None if self.noise_sd is None else dict(self.noise_sd),
            "max_evaluations": self.max_evaluations,
            "misfit_quantile": self.misfit_quantile,
            **{name: getattr(self, name) for name in _LINEARITY_FIELDS},
        }


def _check_measurements(
    plant: PredictionPlant,
    measurements: Sequence[OutcomeMeasurement],
    conditions: Mapping[str, Mapping[str, float]],
) -> None:
    """Refuse a set that may not, or cannot, calibrate ``plant``."""
    # The leak check comes first: no other fault may mask it.
    leaked = [m for m in measurements if m.split_role is not SplitRole.CALIBRATION]
    if leaked:
        raise SplitLeakError(
            f"{len(leaked)} held-out records reached the calibration, first "
            f"{leaked[0].measurement_id!r}"
        )
    if not measurements:
        raise ContractError("calibration needs at least one measurement")
    subjects = sorted({m.subject_id for m in measurements})
    if len(subjects) != 1:
        raise ContractError(f"calibration mixes subjects: {subjects}")
    unproduced = {m.quantity for m in measurements} - set(plant.outcome_quantities)
    if unproduced:
        raise ContractError(f"the plant does not produce {sorted(unproduced)}")
    used = {m.condition_id for m in measurements}
    if used - set(conditions):
        raise ContractError(f"unknown conditions: {sorted(used - set(conditions))}")
    for condition_id in sorted(used):
        if set(conditions[condition_id]) != set(plant.condition_parameter_names):
            raise ContractError(
                f"condition {condition_id!r} must set exactly "
                f"{sorted(plant.condition_parameter_names)}"
            )


@dataclass(frozen=True)
class _Weights:
    """Noise that weights a fit; ``freedom`` is ``None`` when it was declared."""

    noise_sd: Mapping[str, float]
    freedom: int | None


def _pooled_weights(measurements: Sequence[OutcomeMeasurement]) -> _Weights:
    """Return the pooled within-condition standard deviation by quantity.

    The freedom is the smallest of any quantity, because one quantity may alone
    determine a parameter.
    """
    cells: dict[tuple[str, str], list[float]] = defaultdict(list)
    for m in measurements:
        cells[m.quantity, m.condition_id].append(m.value)
    squares: dict[str, float] = defaultdict(float)
    freedom: dict[str, int] = defaultdict(int)
    for (quantity, _), values in cells.items():
        squares[quantity] += float(np.var(values)) * len(values)
        freedom[quantity] += len(values) - 1
    for quantity, count in freedom.items():
        if count < _MIN_POOLED_FREEDOM or squares[quantity] == 0.0:
            raise ContractError(
                f"{quantity}: the shot-to-shot spread has {count} degrees of "
                f"freedom and must be non-zero with at least {_MIN_POOLED_FREEDOM} "
                "to weight a fit; supply noise_sd"
            )
    return _Weights(
        {name: math.sqrt(squares[name] / freedom[name]) for name in freedom},
        min(freedom.values()),
    )


def _weights(
    measurements: Sequence[OutcomeMeasurement], settings: CalibrationSettings
) -> _Weights:
    if settings.noise_sd is None:
        return _pooled_weights(measurements)
    missing = {m.quantity for m in measurements} - set(settings.noise_sd)
    if missing:
        raise ContractError(f"noise_sd does not cover {sorted(missing)}")
    return _Weights(settings.noise_sd, None)


class _Residuals:
    """Weighted residuals as a function of fitted parameters scaled to ``[0, 1]``.

    Nuisance parameters are held at their declared mean.
    """

    def __init__(
        self,
        plant: PredictionPlant,
        measurements: Sequence[OutcomeMeasurement],
        conditions: Mapping[str, Mapping[str, float]],
        settings: CalibrationSettings,
    ) -> None:
        self._plant = plant
        nuisance = checked_nuisance_parameters(plant)
        self._held = {name: mean for name, (mean, _) in nuisance.items()}
        self.names: tuple[str, ...] = tuple(
            name for name in plant.subject_parameter_names if name not in nuisance
        )
        #: Reason of the plant's latest refusal, for the message of a failed fit.
        self.refusal: str | None = None
        self._conditions = {
            key: conditions[key]
            for key in sorted({m.condition_id for m in measurements})
        }
        self._keys = [(m.condition_id, m.quantity) for m in measurements]
        self._cells = dict(sorted(Counter(self._keys).items()))
        self._values = np.array([m.value for m in measurements])
        self.weights = _weights(measurements, settings)
        noise = self.weights.noise_sd
        self._noise = np.array([noise[m.quantity] for m in measurements])
        bounds = np.array([settings.bounds[name] for name in self.names])
        self._low = bounds[:, 0]
        self.span: FloatArray = bounds[:, 1] - bounds[:, 0]
        guess = np.array([settings.initial_guess[name] for name in self.names])
        self.start: FloatArray = (guess - self._low) / self.span

    def parameters(self, scaled: FloatArray) -> FloatArray:
        """Return the parameters in their own units."""
        return self._low + scaled * self.span

    def describe(self, scaled: FloatArray) -> str:
        """Return the parameters as text for a message."""
        values = self.parameters(scaled).tolist()
        return ", ".join(
            f"{name}={value:.4g}"
            for name, value in zip(self.names, values, strict=True)
        )

    def __call__(self, scaled: FloatArray) -> FloatArray:
        """Return the residuals, infinite where the plant refuses to simulate.

        The solver answers an infinite trial point with a shorter step. It still
        fails when the start point or a point of the Jacobian is infinite.
        """
        return (self._simulated(scaled, self._keys) - self._values) / self._noise

    def expected(self, scaled: FloatArray) -> FloatArray:
        """Return the simulated value of every shot in units of its noise.

        Differences between two points equal those of the residuals. The order is
        that of the sorted conditions and quantities, so nothing in the result
        depends on a measured value or on the names of the shots.
        """
        noise = [self.weights.noise_sd[name] for _, name in self._cells]
        values = self._simulated(scaled, tuple(self._cells)) / noise
        return np.repeat(values, tuple(self._cells.values()))

    @property
    def simulations_per_point(self) -> int:
        """Simulations that one parameter point costs."""
        return len(self._conditions)

    def _simulated(
        self, scaled: FloatArray, keys: Sequence[tuple[str, str]]
    ) -> FloatArray:
        values = self.parameters(scaled).tolist()
        subject = {**self._held, **dict(zip(self.names, values, strict=True))}
        try:
            outcomes = {
                key: self._plant.simulate(subject, condition)
                for key, condition in self._conditions.items()
            }
        except PredictionValidationError as error:
            self.refusal = str(error)
            return np.full(len(keys), math.inf)
        return np.array([outcomes[key][name] for key, name in keys])


def _solve(residuals: _Residuals, settings: CalibrationSettings) -> OptimizeResult:
    try:
        optimum = least_squares(
            residuals,
            residuals.start,
            jac="3-point",
            bounds=(0.0, 1.0),
            ftol=_CONVERGENCE_TOLERANCE,
            xtol=_CONVERGENCE_TOLERANCE,
            gtol=_CONVERGENCE_TOLERANCE,
            max_nfev=settings.max_evaluations,
        )
    except (ValueError, np.linalg.LinAlgError) as error:
        reason = "" if residuals.refusal is None else f"; {residuals.refusal}"
        raise ContractError(f"the calibration fit failed: {error}{reason}") from error
    if not optimum.success:
        raise ContractError(f"the calibration did not converge: {optimum.message}")
    if not np.all(np.isfinite(np.asarray(optimum.jac, dtype=float))):
        raise ContractError("the calibration ended with a non-finite Jacobian")
    return optimum


def _covariance(optimum: OptimizeResult, residuals: _Residuals) -> FloatArray:
    """Return the covariance of the parameters scaled to ``[0, 1]``.

    Raises:
        ContractError: If the data cannot support one.

    With declared noise the residuals are in units of a known standard deviation,
    so the covariance is the inverse of ``J^T J``. Multiplying it by the fitted
    residual variance would replace that known scale by chance. With pooled
    weights the scale is estimated, and the factor stays.
    """
    if residuals.weights.freedom is None:
        optimum = _with_unit_residual_variance(optimum)
    uncertainty = least_squares_parameter_uncertainty(
        optimum, rank_rtol=_RANK_TOLERANCE
    )
    if uncertainty.status == "estimated" and uncertainty.covariance is not None:
        return uncertainty.covariance
    held = [residuals.names[index] for index in uncertainty.at_bound]
    raise ContractError(
        f"the calibration cannot identify every parameter ({uncertainty.status}): "
        f"rank {uncertainty.rank} of {len(residuals.names)} from "
        f"{uncertainty.n_residuals} values, at a bound: {held}"
    )


def _with_unit_residual_variance(optimum: OptimizeResult) -> OptimizeResult:
    """Return the optimum with the cost at which the residual variance is one.

    The shared helper has no other way to be told that the noise is known.
    """
    values, parameters = np.shape(optimum.jac)
    rescaled = OptimizeResult()
    rescaled.update(optimum)
    rescaled["cost"] = 0.5 * (values - parameters)
    return rescaled


def _reduced_chi_square(
    optimum: OptimizeResult, residuals: _Residuals, settings: CalibrationSettings
) -> float:
    """Return the reduced chi-square, or refuse a fit the noise cannot explain.

    With pooled weights there is no independent noise to test against; a misfit
    then widens the covariance and shows in the value returned.
    """
    values, parameters = np.shape(optimum.jac)
    freedom = values - parameters
    statistic = 2.0 * float(optimum.cost)
    reduced = statistic / freedom
    limit = float(chi2.ppf(settings.misfit_quantile, freedom))
    if residuals.weights.freedom is None and not statistic <= limit:
        raise ContractError(
            f"the fit contradicts the declared noise: reduced chi-square "
            f"{reduced:.3g} at {freedom} degrees of freedom, at most "
            f"{limit / freedom:.3g} accepted; the plant cannot represent these "
            "shots or noise_sd is too small"
        )
    return reduced


def _design_points(plant: PredictionPlant, residuals: _Residuals) -> list[FloatArray]:
    """Return the scaled points of the design check, the centre first.

    A plant that declares ``max_design_simulations`` gets the leading points it
    can pay for.
    """
    n = len(residuals.names)
    points = [
        np.full(n, 0.5),
        *(np.array(corner) for corner in product(_DESIGN_FRACTIONS, repeat=n)),
    ]
    budget = checked_design_budget(plant)
    if budget is None:
        return points
    cost = (4 * n + 1) * residuals.simulations_per_point
    if budget < cost:
        raise ContractError(
            f"the design check needs at least {cost} simulations, the plant allows "
            f"{budget}"
        )
    return points[: budget // cost]


def _design_covariance(residuals: _Residuals, centre: FloatArray) -> FloatArray:
    """Return the scaled covariance that the design gives a subject at ``centre``."""
    columns = [
        (residuals.expected(centre + step) - residuals.expected(centre - step))
        / (2.0 * _DESIGN_STEP)
        for step in _DESIGN_STEP * np.eye(len(centre))
    ]
    jacobian = np.stack(columns, axis=1)
    if not np.all(np.isfinite(jacobian)):
        raise ContractError(
            "the design check has a non-finite Jacobian at "
            f"{residuals.describe(centre)}: "
            f"{residuals.refusal or 'the plant returned a non-finite value'}"
        )
    linearised = OptimizeResult()
    linearised.update(jac=jacobian, x=centre)
    return _covariance(_with_unit_residual_variance(linearised), residuals)


def _linearity_fault(
    residuals: _Residuals,
    centre: FloatArray,
    simulated: FloatArray,
    settings: CalibrationSettings,
) -> str | None:
    """Return why the chi-square is not quadratic around ``centre``, if so.

    Args:
        residuals: Residuals of the design.
        centre: Scaled parameters of the subject to check.
        simulated: Expected values of the shots of that subject.
        settings: Distance of the probes and accepted deviation.
    """
    covariance = _design_covariance(residuals, centre)
    distance = settings.linearity_probe_sds
    tolerance = settings.linearity_design_tolerance
    variances, axes = np.linalg.eigh(covariance)
    # Weakest direction first: it is the one that fails, and it ends the search.
    for variance, axis in zip(variances[::-1], axes.T[::-1], strict=True):
        step = distance * math.sqrt(max(float(variance), 0.0)) * axis
        for point in (centre - step, centre + step):
            probed = residuals.expected(point)
            if not np.all(np.isfinite(probed)):
                return (
                    f"the plant refuses a point {distance:g} standard deviations "
                    f"away ({residuals.refusal})"
                )
            ratio = float(np.sum((probed - simulated) ** 2)) / distance**2
            if not abs(ratio - 1.0) <= tolerance:
                return (
                    f"{distance:g} standard deviations away the chi-square rises "
                    f"{ratio:.3g} times as much as the linearisation says, "
                    f"accepted 1 +/- {tolerance:g}"
                )
    return None


def _check_design(
    residuals: _Residuals, points: Sequence[FloatArray], settings: CalibrationSettings
) -> None:
    """Refuse a design whose parameter errors would leave the linear range.

    A point the plant refuses to simulate is passed over: no subject is there.

    Raises:
        ContractError: If the design fails at any point, or the plant refuses all.
    """
    checked = 0
    for point in points:
        residuals.refusal = None
        simulated = residuals.expected(point)
        if residuals.refusal is not None:
            continue
        checked += 1
        fault = _linearity_fault(residuals, point, simulated, settings)
        if fault is not None:
            raise ContractError(
                f"the calibration design is too weak for a linearised covariance of "
                f"a subject with {residuals.describe(point)}: {fault}; add shots, or "
                "a second calibration condition that separates the parameters, or "
                "register narrower bounds"
            )
    if not checked:
        raise ContractError(
            f"the plant refuses every point of the design check: {residuals.refusal}"
        )


def _with_nuisance(
    plant: PredictionPlant, mean: FloatArray, covariance: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Insert the declared nuisance parameters, independent of the fitted ones."""
    nuisance = checked_nuisance_parameters(plant)
    names = plant.subject_parameter_names
    fitted = np.array([name not in nuisance for name in names])
    full_mean = np.zeros(len(names))
    full_covariance = np.zeros((len(names), len(names)))
    full_mean[fitted] = mean
    full_covariance[np.ix_(fitted, fitted)] = covariance
    for name, (centre, spread) in nuisance.items():
        index = names.index(name)
        full_mean[index] = centre
        full_covariance[index, index] = spread**2
    return full_mean, full_covariance


def _calibration_digest(
    plant: PredictionPlant,
    ordered: Sequence[OutcomeMeasurement],
    conditions: Mapping[str, Mapping[str, float]],
    settings: CalibrationSettings,
    points: Sequence[FloatArray],
) -> str:
    """Return the identity of everything that can change the estimate."""
    nuisance = checked_nuisance_parameters(plant)
    return record_digest(
        {
            "measurement_set": measurement_set_digest(ordered),
            "plant": plant_identity(plant),
            "nuisance_parameters": {k: list(pair) for k, pair in nuisance.items()},
            "conditions": {
                # Normalised, so that 1 and 1.0 are one condition.
                key: dict(require_finite_mapping(conditions[key], f"condition {key!r}"))
                for key in sorted({m.condition_id for m in ordered})
            },
            "settings": settings.to_document(),
            "design_points": [point.tolist() for point in points],
        }
    )


def calibrate_subject(
    plant: PredictionPlant,
    measurements: Sequence[OutcomeMeasurement],
    conditions: Mapping[str, Mapping[str, float]],
    settings: CalibrationSettings,
) -> ParameterEstimate:
    """Fit one subject's parameters to calibration measurements.

    Nuisance parameters of the plant are never fitted. They are held at their
    declared mean during the fit and returned with their declared variance and
    no covariance with the fitted parameters.

    With ``n`` fitted parameters the design check simulates ``2 ** n + 1`` points
    of the bounds, each at a cost of ``4 n + 1`` parameter points, once per
    calibration condition and before the fit. For three parameters that is up to
    117 simulations per condition, about 18 minutes for a plant that needs 9 s
    each; a design that fails ends at its first failing point. A plant bounds the
    cost with ``max_design_simulations``, see :class:`PredictionPlant`.

    Args:
        plant: Plant to calibrate.
        measurements: Calibration-role records of one subject.
        conditions: Condition parameters by condition id. Entries that no
            measurement uses are ignored.
        settings: Start point, bounds and weights.

    Returns:
        Estimate whose digest identifies the measurement set, the plant with its
        configuration, the parameters of the conditions used and the settings.
        ``n_calibration_units`` counts distinct shots, not values.

    Raises:
        SplitLeakError: If any record is held out.
        ContractError: If the records do not suit the plant, or the fit fails,
            ends on a bound, leaves a parameter unidentified, contradicts the
            declared noise, or if the design is too weak for a linearised
            covariance.
    """
    _check_measurements(plant, measurements, conditions)
    nuisance = checked_nuisance_parameters(plant)
    fitted = set(plant.subject_parameter_names) - set(nuisance)
    if set(settings.initial_guess) != fitted:
        raise ContractError(
            f"initial_guess must name exactly {sorted(fitted)}; nuisance parameters "
            f"are held, not fitted: {sorted(nuisance)}"
        )
    # Sorted, so that the estimate does not depend on the order of the records.
    ordered = sorted(
        measurements, key=lambda m: (m.dataset_id, m.measurement_id, m.quantity)
    )
    residuals = _Residuals(plant, ordered, conditions, settings)
    points = _design_points(plant, residuals)
    digest = _calibration_digest(plant, ordered, conditions, settings, points)
    _check_design(residuals, points, settings)
    optimum = _solve(residuals, settings)
    scaled = _covariance(optimum, residuals)
    reduced = _reduced_chi_square(optimum, residuals, settings)
    mean, covariance = _with_nuisance(
        plant,
        residuals.parameters(optimum.x),
        scaled * np.outer(residuals.span, residuals.span),
    )
    return ParameterEstimate(
        names=plant.subject_parameter_names,
        mean=tuple(mean.tolist()),
        covariance=tuple(tuple(row) for row in covariance.tolist()),
        source=LEAST_SQUARES_FIT,
        calibration_digest=digest,
        n_calibration_units=len({(m.dataset_id, m.measurement_id) for m in ordered}),
        scale_degrees_of_freedom=residuals.weights.freedom,
        reduced_chi_square=reduced,
        plant_identity=plant_identity(plant),
    )
