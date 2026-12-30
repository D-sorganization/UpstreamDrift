"""Parameter estimate validation and sampling (epic #17175)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest
from scipy.stats import f as f_law
from scipy.stats import t as student_t

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.plant import (
    ParameterEstimate,
    PredictionPlant,
    checked_nuisance_parameters,
    plant_identity,
)
from src.shared.python.prediction_validation.receipt import StageProvenance

pytestmark = pytest.mark.unit

MEAN = (0.1, 1.0e6)
IDENTITY = "cd" * 32
PRIOR: dict[str, Any] = {
    "source": "declared_prior",
    "calibration_digest": None,
    "n_calibration_units": 0,
    "plant_identity": None,
}


class LinearPlant:
    """Smallest complete plant."""

    plant_id = "p"
    plant_version = "1"
    subject_parameter_names = ("a",)
    condition_parameter_names = ("b",)
    outcome_quantities = ("club_speed",)
    required_prerequisites = ()
    nuisance_parameters: Mapping[str, tuple[float, float]] = {}
    stage_digest = "ab" * 32

    def simulate(
        self, subject: Mapping[str, float], condition: Mapping[str, float]
    ) -> Mapping[str, float]:
        """Return the product of the two parameters."""
        return {"club_speed": subject["a"] * condition["b"]}

    def stage_provenance(self) -> tuple[StageProvenance, ...]:
        """Return one stage with the configured digest."""
        return (StageProvenance("map", "linear", "1", self.stage_digest, "test"),)


def estimate(**changes: Any) -> ParameterEstimate:
    """Return a two-parameter fit with very different units."""
    fields: dict[str, Any] = {
        "names": ("length_m", "stiffness"),
        "mean": MEAN,
        "covariance": ((1.0e-6, 0.5), (0.5, 1.0e6)),
        "source": "least_squares_fit",
        "calibration_digest": "ef" * 32,
        "n_calibration_units": 6,
        "plant_identity": IDENTITY,
    }
    return ParameterEstimate(**(fields | changes))


def test_round_trip_from_arrays() -> None:
    record = estimate(
        mean=np.array(MEAN), covariance=np.array([[1.0e-6, 0.5], [0.5, 1.0e6]])
    )
    assert record == estimate()
    document = json.loads(json.dumps(record.to_dict()))
    assert ParameterEstimate.from_dict(document) == record
    assert record.mean_mapping() == {"length_m": 0.1, "stiffness": 1.0e6}


def test_sampling_is_deterministic_for_a_seed() -> None:
    first = estimate().sample(np.random.default_rng(3), 5)
    second = estimate().sample(np.random.default_rng(3), 5)
    assert first.shape == (5, 2)
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, estimate().sample(np.random.default_rng(4), 5))


def test_zero_covariance_returns_the_mean_exactly() -> None:
    fixed = estimate(covariance=((0.0, 0.0), (0.0, 0.0)))
    np.testing.assert_array_equal(
        fixed.sample(np.random.default_rng(0), 4), np.tile(MEAN, (4, 1))
    )


def test_singular_covariance_keeps_the_exact_dependence() -> None:
    # Correlation one: both standardised deviations must be the same number.
    singular = estimate(covariance=((1.0e-6, 1.0), (1.0, 1.0e6)))
    draws = singular.sample(np.random.default_rng(1), 200)
    standard = (draws - np.array(MEAN)) / np.array([1.0e-3, 1.0e3])
    np.testing.assert_allclose(standard[:, 0], standard[:, 1], atol=1e-7)
    assert standard[:, 0].std() > 0.5


def test_sample_moments_match_the_estimate() -> None:
    # With n = 40000 the standard error of each standardised mean is 0.005 and of
    # each correlation-scale covariance entry at most sqrt(2/n) = 0.0071. The band
    # of 0.05 is at least seven standard errors, so a correct sampler fails with
    # probability below 1e-10; the seed also makes the result fixed.
    draws = estimate().sample(np.random.default_rng(2), 40_000)
    standard = (draws - np.array(MEAN)) / np.array([1.0e-3, 1.0e3])
    np.testing.assert_allclose(standard.mean(axis=0), 0.0, atol=0.05)
    np.testing.assert_allclose(np.cov(standard.T), [[1.0, 0.5], [0.5, 1.0]], atol=0.05)


@pytest.mark.parametrize(
    "changes",
    [
        {"names": ("a", "a")},
        {"names": (), "mean": (), "covariance": ()},
        {"mean": (0.1,)},
        {"mean": (0.1, math.nan)},
        {"covariance": ((1.0, 0.0),)},
        {"covariance": ((1.0,), (0.0, 1.0))},
        {"covariance": ((1.0, 0.1), (0.2, 1.0))},
        {"covariance": ((1.0, 2.0), (2.0, 1.0))},
        {"covariance": ((-1.0e-9, 0.0), (0.0, 1.0e6))},
        {"covariance": ((0.0, 0.1), (0.1, 1.0))},
        {"covariance": ((math.inf, 0.0), (0.0, 1.0))},
        {"covariance": None},
        {"source": "guess"},
        {"source": ["guess"]},
        {"calibration_digest": None},
        {"n_calibration_units": 0},
        {"source": "declared_prior"},
        {"source": "declared_prior", "calibration_digest": None},
        {"plant_identity": None},
        {"plant_identity": "CD" * 32},
        {**PRIOR, "plant_identity": IDENTITY},
        {**PRIOR, "scale_degrees_of_freedom": 30},
        {**PRIOR, "reduced_chi_square": 1.0},
        {"scale_degrees_of_freedom": 0},
        {"scale_degrees_of_freedom": 30.5},
        {"reduced_chi_square": -0.1},
        {"reduced_chi_square": math.inf},
    ],
)
def test_invalid_estimates_are_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ContractError):
        estimate(**changes)


def test_declared_prior_has_no_calibration_set() -> None:
    prior = estimate(**PRIOR)
    assert ParameterEstimate.from_dict(prior.to_dict()) == prior


@pytest.mark.parametrize("n", [0, -1, 1.5])
def test_sample_refuses_a_bad_count(n: Any) -> None:
    with pytest.raises(ContractError):
        estimate().sample(np.random.default_rng(0), n)


def test_sample_refuses_the_legacy_random_state() -> None:
    legacy: Any = np.random.RandomState(0)
    with pytest.raises(ContractError):
        estimate().sample(legacy, 2)


def test_fit_quality_round_trips_and_may_be_omitted() -> None:
    full = estimate(scale_degrees_of_freedom=30, reduced_chi_square=1.25)
    document = json.loads(json.dumps(full.to_dict()))
    assert document["scale_degrees_of_freedom"] == 30
    assert document["reduced_chi_square"] == 1.25
    assert ParameterEstimate.from_dict(document) == full

    old = estimate().to_dict()
    del old["scale_degrees_of_freedom"], old["reduced_chi_square"]
    assert ParameterEstimate.from_dict(old) == estimate()
    prior = estimate(**PRIOR).to_dict()
    for name in ("scale_degrees_of_freedom", "reduced_chi_square", "plant_identity"):
        del prior[name]
    assert ParameterEstimate.from_dict(prior) == estimate(**PRIOR)


def test_a_fit_document_without_its_plant_is_refused() -> None:
    document = estimate().to_dict()
    del document["plant_identity"]
    with pytest.raises(ContractError, match="plant_identity"):
        ParameterEstimate.from_dict(document)
    with pytest.raises(ContractError, match="unknown"):
        ParameterEstimate.from_dict({**estimate().to_dict(), "extra": 1})


def test_an_estimated_scale_is_sampled_from_the_student_t() -> None:
    freedom, count = 5, 40_000
    draws = estimate(scale_degrees_of_freedom=freedom).sample(
        np.random.default_rng(2), count
    )
    standard = (draws - np.array(MEAN)) / np.array([1.0e-3, 1.0e3])
    # Share of draws beyond the exact t quantile. It is Binomial(count, 0.05) with
    # a standard error of 0.0011, so 0.005 is 4.5 standard errors. A normal
    # sampler would put 0.010 there.
    beyond = np.mean(np.abs(standard) > student_t.ppf(0.975, freedom), axis=0)
    np.testing.assert_allclose(beyond, 0.05, atol=0.005)
    # One common scale per draw makes it the MULTIVARIATE t: the quadratic form
    # over the dimension follows F(2, freedom), not a product of two marginals.
    inverse = np.linalg.inv([[1.0, 0.5], [0.5, 1.0]])
    form = np.einsum("ni,ij,nj->n", standard, inverse, standard) / 2.0
    assert np.mean(form > f_law.ppf(0.95, 2, freedom)) == pytest.approx(0.05, abs=0.005)


def test_sampling_an_estimated_scale_is_deterministic_and_exact_at_zero() -> None:
    scaled = estimate(scale_degrees_of_freedom=30)
    first, second = (scaled.sample(np.random.default_rng(3), 5) for _ in range(2))
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, estimate().sample(np.random.default_rng(3), 5))
    fixed = estimate(covariance=((0.0, 0.0), (0.0, 0.0)), scale_degrees_of_freedom=30)
    np.testing.assert_array_equal(
        fixed.sample(np.random.default_rng(0), 4), np.tile(MEAN, (4, 1))
    )


def test_plant_protocol_is_structural() -> None:
    assert isinstance(LinearPlant(), PredictionPlant)
    assert not isinstance(object(), PredictionPlant)


def test_identity_covers_id_version_and_every_stage() -> None:
    class OtherId(LinearPlant):
        plant_id = "q"

    class OtherVersion(LinearPlant):
        plant_version = "2"

    class OtherInputs(LinearPlant):
        stage_digest = "ba" * 32

    plants = (LinearPlant(), OtherId(), OtherVersion(), OtherInputs())
    identities = [plant_identity(plant) for plant in plants]
    assert len(set(identities)) == len(plants)
    assert plant_identity(LinearPlant()) == identities[0]


@pytest.mark.parametrize(
    "nuisance",
    [
        {"unknown": (0.0, 1.0)},
        {"a": (0.0, 0.0)},
        {"a": (math.nan, 1.0)},
        {"a": (0.0, -1.0)},
        {"a": (0.0,)},
        {"a": 1.0},
        None,
    ],
)
def test_malformed_nuisance_declarations_are_refused(nuisance: Any) -> None:
    plant = LinearPlant()
    plant.nuisance_parameters = nuisance
    with pytest.raises(ContractError, match="nuisance"):
        checked_nuisance_parameters(plant)


def test_nuisance_declarations_are_normalised() -> None:
    plant = LinearPlant()
    assert dict(checked_nuisance_parameters(plant)) == {}
    plant.nuisance_parameters = {"a": (0, 2)}
    assert dict(checked_nuisance_parameters(plant)) == {"a": (0.0, 2.0)}
