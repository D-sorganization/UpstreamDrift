"""Prediction plant protocol and the uncertain subject parameters it consumes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Protocol, Self, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.receipt import (
    StageProvenance,
    require_fit_quality,
)
from src.shared.python.prediction_validation.vocabulary import (
    LEAST_SQUARES_FIT,
    ContractRecord,
    record_digest,
    require_count,
    require_finite,
    require_parameter_source,
    require_sha256,
    require_text_tuple,
)

__all__ = [
    "ParameterEstimate",
    "PredictionPlant",
    "checked_design_budget",
    "checked_nuisance_parameters",
    "plant_identity",
]

#: Allowed asymmetry and negative eigenvalue, relative to unit correlation.
_CORRELATION_TOLERANCE: Final = 1e-9
#: Estimate fields that documents written before they existed do not carry.
_OPTIONAL_FIELDS: Final = (
    "scale_degrees_of_freedom",
    "reduced_chi_square",
    "plant_identity",
)


@runtime_checkable
class PredictionPlant(Protocol):
    """Deterministic map from subject and condition parameters to outcomes.

    Attributes:
        plant_id: Stable identifier.
        plant_version: Version of the implementation.
        subject_parameter_names: Uncertain parameters, fitted or declared prior.
        condition_parameter_names: Parameters an intervention sets.
        outcome_quantities: Predicted outcomes, a subset of the scored quantities.
        required_prerequisites: Audit finding ids on this plant's path.
        nuisance_parameters: ``(mean, standard deviation)`` of each subject
            parameter that is a numerical allowance of the plant instead of a
            property of the subject; empty for most plants. No data can inform
            one, so a calibration holds it and a prediction refuses an estimate
            that narrows it.

    A slow plant may also set ``max_design_simulations``, the simulations that the
    design check of a calibration may spend; without it, or with ``None``, there is
    no limit. The check then covers fewer points of the bounds, starting from the
    centre, so its verdict says less about subjects far from there.
    """

    plant_id: str
    plant_version: str
    subject_parameter_names: tuple[str, ...]
    condition_parameter_names: tuple[str, ...]
    outcome_quantities: tuple[str, ...]
    required_prerequisites: tuple[str, ...]
    nuisance_parameters: Mapping[str, tuple[float, float]]

    def simulate(
        self, subject: Mapping[str, float], condition: Mapping[str, float]
    ) -> Mapping[str, float]:
        """Return every outcome quantity in SI units."""

    def stage_provenance(self) -> tuple[StageProvenance, ...]:
        """Return the provenance of each stage of the outcome chain.

        Two plants that can give different outcomes must differ here, in their
        id or in their version; :func:`plant_identity` relies on it.
        """


def plant_identity(plant: PredictionPlant) -> str:
    """Return the digest that identifies a plant with its configuration.

    The id and version alone do not: the same chain runs with many clubs, heads
    and grip tracks. Those are in the stage provenance.
    """
    return record_digest(
        {
            "plant_id": plant.plant_id,
            "plant_version": plant.plant_version,
            "stages": [stage.to_dict() for stage in plant.stage_provenance()],
        }
    )


def checked_nuisance_parameters(
    plant: PredictionPlant,
) -> Mapping[str, tuple[float, float]]:
    """Return the plant's validated ``{name: (mean, standard deviation)}``.

    Raises:
        ContractError: If a name is not a subject parameter, a value is not
            finite or a standard deviation is not positive.
    """
    declared = plant.nuisance_parameters
    if not isinstance(declared, Mapping):
        raise ContractError(f"nuisance_parameters must be a mapping, got {declared!r}")
    unknown = sorted(set(declared) - set(plant.subject_parameter_names))
    if unknown:
        raise ContractError(f"nuisance_parameters are no subject parameters: {unknown}")
    checked: dict[str, tuple[float, float]] = {}
    for name in sorted(declared):
        label = f"nuisance_parameters[{name!r}]"
        mean, spread = _finite_vector(declared[name], label, 2)
        if spread <= 0.0:
            raise ContractError(f"{label} needs a positive standard deviation")
        checked[name] = (mean, spread)
    return MappingProxyType(checked)


def checked_design_budget(plant: PredictionPlant) -> int | None:
    """Return the plant's validated ``max_design_simulations``, ``None`` for no limit.

    Raises:
        ContractError: If it is not a positive integer.
    """
    budget = getattr(plant, "max_design_simulations", None)
    if budget is None:
        return None
    return require_count(budget, "max_design_simulations", 1)


@dataclass(frozen=True)
class ParameterEstimate(ContractRecord):
    """Estimate of the subject parameters with its uncertainty.

    The law is normal. When ``scale_degrees_of_freedom`` is set, the scale of the
    covariance was itself estimated from the residuals, and the law is the
    multivariate Student t with ``covariance`` as its scale matrix.

    Attributes:
        names: Unique parameter names.
        mean: Estimate in the order of ``names``.
        covariance: Row-major covariance; singular matrices are allowed.
        source: ``least_squares_fit`` or ``declared_prior``.
        calibration_digest: Measurement set behind a fit; ``None`` for a prior.
        n_calibration_units: Units behind a fit; zero for a prior.
        scale_degrees_of_freedom: Degrees of freedom of an estimated noise scale;
            ``None`` when the noise was declared, and for a prior.
        reduced_chi_square: Weighted residual sum of squares of the fit over its
            degrees of freedom, near one for a fit that agrees with its noise;
            ``None`` when not recorded, and for a prior.
        plant_identity: :func:`plant_identity` of the plant that was fitted;
            required for a fit, ``None`` for a prior.

    Raises:
        ContractError: If shapes disagree, the covariance is not symmetric
            positive semi-definite, or the source and the calibration fields
            disagree.
    """

    names: tuple[str, ...]
    mean: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]
    source: str
    calibration_digest: str | None
    n_calibration_units: int
    scale_degrees_of_freedom: int | None = None
    reduced_chi_square: float | None = None
    plant_identity: str | None = None

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> Self:
        """Build the estimate; the fields added later may be absent.

        Raises:
            ContractError: As for the base record. A fit without its
                ``plant_identity`` is refused, because nothing says which plant
                its parameters belong to.
        """
        if isinstance(document, Mapping):
            document = {**dict.fromkeys(_OPTIONAL_FIELDS), **document}
        return super().from_dict(document)

    def __post_init__(self) -> None:
        """Validate and freeze the fields."""
        names = require_text_tuple(self.names, "names")
        if not names or len(set(names)) != len(names):
            raise ContractError(f"names must be unique and non-empty, got {names}")
        mean = _finite_vector(self.mean, "mean", len(names))
        if not isinstance(self.covariance, list | tuple | np.ndarray) or len(
            self.covariance
        ) != len(names):
            raise ContractError(f"covariance must have {len(names)} rows")
        rows = tuple(
            _finite_vector(row, f"covariance[{i}]", len(names))
            for i, row in enumerate(self.covariance)
        )
        _correlation_root(np.array(rows))
        self._normalise(names=names, mean=mean, covariance=rows)
        self._check_source()

    def _check_source(self) -> None:
        require_parameter_source(self.source, "source")
        if self.source == LEAST_SQUARES_FIT:
            require_sha256(self.calibration_digest, "calibration_digest")
            require_sha256(self.plant_identity, "plant_identity")
            units = require_count(self.n_calibration_units, "n_calibration_units", 1)
            reduced, freedom = require_fit_quality(
                self.reduced_chi_square, self.scale_degrees_of_freedom
            )
            self._normalise(
                reduced_chi_square=reduced, scale_degrees_of_freedom=freedom
            )
        else:
            units = require_count(self.n_calibration_units, "n_calibration_units", 0)
            if self.calibration_digest is not None or units:
                raise ContractError("a declared_prior has no calibration set")
            present = [n for n in _OPTIONAL_FIELDS if getattr(self, n) is not None]
            if present:
                raise ContractError(f"a declared_prior has no {present}")
        self._normalise(n_calibration_units=units)

    def mean_mapping(self) -> dict[str, float]:
        """Return the mean as ``{name: value}``, ready for ``simulate``."""
        return dict(zip(self.names, self.mean, strict=True))

    def sample(self, rng: np.random.Generator, n: int) -> NDArray[np.float64]:
        """Draw ``n`` parameter vectors in the order of ``names``.

        The number of variates consumed depends only on ``n``, the number of
        parameters and whether the scale was estimated. A parameter with zero
        variance equals its mean exactly. With an estimated scale, one common
        factor per draw makes the vector a multivariate Student t. That factor
        also widens a parameter that was held during the fit, which errs on the
        safe side.

        Args:
            rng: Seeded generator; the only source of randomness.
            n: Number of draws, at least one.

        Returns:
            Array of shape ``(n, len(names))``.
        """
        if not isinstance(rng, np.random.Generator):
            raise ContractError("rng must be a numpy Generator")
        count = require_count(n, "n", 1)
        scale, root = _correlation_root(np.array(self.covariance))
        normal = rng.standard_normal((count, len(self.names)))
        deviation = (normal @ root) * scale
        if self.scale_degrees_of_freedom is not None:
            deviation *= _student_factor(rng, count, self.scale_degrees_of_freedom)
        return np.array(self.mean) + deviation


def _student_factor(
    rng: np.random.Generator, n: int, freedom: int
) -> NDArray[np.float64]:
    """Return the column that turns ``n`` normal vectors into Student t vectors.

    The chi-square variates come from inverting one uniform each. The generator's
    own sampler rejects, so it would consume a varying number of variates.
    """
    # Imported on use: importing this package must not load SciPy.
    from scipy.special import chdtri

    chi_square = chdtri(freedom, rng.random((n, 1)))
    return np.sqrt(freedom / chi_square)


def _finite_vector(value: object, name: str, length: int) -> tuple[float, ...]:
    if not isinstance(value, list | tuple | np.ndarray) or len(value) != length:
        raise ContractError(f"{name} must have {length} entries, got {value!r}")
    return tuple(require_finite(item, f"{name}[{i}]") for i, item in enumerate(value))


def _correlation_root(
    covariance: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return standard deviations and the symmetric root of the correlation.

    Working on the correlation keeps the tolerance meaningful when parameters
    have very different units. An eigen-decomposition, unlike Cholesky, accepts
    singular matrices, and the symmetric root does not depend on the arbitrary
    sign of the eigenvectors.
    """
    variance = np.diag(covariance)
    if np.any(variance < 0.0):
        raise ContractError("covariance has a negative variance")
    scale = np.sqrt(variance)
    if np.any(covariance[scale == 0.0]) or np.any(covariance[:, scale == 0.0]):
        raise ContractError("covariance couples a parameter that has no variance")
    divisor = np.where(scale == 0.0, 1.0, scale)
    correlation = covariance / divisor[:, None] / divisor[None, :]
    if np.any(np.abs(correlation - correlation.T) > _CORRELATION_TOLERANCE):
        raise ContractError("covariance is not symmetric")
    values, vectors = np.linalg.eigh(correlation)
    if values.min() < -_CORRELATION_TOLERANCE * len(values):
        raise ContractError("covariance is not positive semi-definite")
    root = (vectors * np.sqrt(np.clip(values, 0.0, None))) @ vectors.T
    return scale, root
