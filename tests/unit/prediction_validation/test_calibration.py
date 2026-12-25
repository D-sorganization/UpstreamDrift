"""Calibration of a subject: recovery and every refusal (#17181)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.stats import binom, chi2

from src.shared.python.prediction_validation.calibration import (
    CalibrationSettings,
    _Residuals,
    _solve,
    calibrate_subject,
)
from src.shared.python.prediction_validation.errors import (
    ContractError,
    SplitLeakError,
)
from src.shared.python.prediction_validation.manufactured_plant import (
    REFERENCE_CONDITION,
    AdaptingGolferPlant,
    ManufacturedPlant,
)
from src.shared.python.prediction_validation.plant import plant_identity
from src.shared.python.prediction_validation.synthetic_study import (
    SyntheticStudy,
    SyntheticStudyDesign,
    generate_synthetic_study,
)

pytestmark = pytest.mark.unit

TRUTH = {
    "hand_speed_mps": 9.5,
    "release_gain": 4.3,
    "delivered_loft_offset_rad": 0.02,
}
NOISE = {
    "club_speed": 0.5,
    "ball_speed": 0.8,
    "launch_angle": 0.015,
    "back_spin": 15.0,
    "carry_distance": 5.0,
}
GUESS = {
    "hand_speed_mps": 8.0,
    "release_gain": 3.5,
    "delivered_loft_offset_rad": 0.0,
}
BOUNDS = {
    "hand_speed_mps": (6.0, 13.0),
    "release_gain": (2.5, 5.5),
    "delivered_loft_offset_rad": (-0.1, 0.12),
}
LONG = {**REFERENCE_CONDITION, "club_length_m": 1.2}
#: The fewest shots of the reference condition that the design check accepts.
SHOTS = 12


def study(noise_scale: float = 1.0, **changes: Any) -> SyntheticStudy:
    """Return a study whose noise is ``noise_scale`` times the usual."""
    fields: dict[str, Any] = {
        "subjects": {"s1": TRUTH},
        "calibration_conditions": {"base": REFERENCE_CONDITION},
        "baseline_condition_id": "base",
        "held_out_conditions": {"long": LONG},
        "calibration_shots": SHOTS,
        "held_out_shots": 3,
        "noise_sd": {name: sd * noise_scale for name, sd in NOISE.items()},
        "seed": 5,
    }
    return generate_synthetic_study(
        ManufacturedPlant(), SyntheticStudyDesign(**(fields | changes))
    )


def settings(**changes: Any) -> CalibrationSettings:
    """Return settings weighted with the true noise."""
    fields: dict[str, Any] = {
        "initial_guess": GUESS,
        "bounds": BOUNDS,
        "noise_sd": NOISE,
    }
    return CalibrationSettings(**(fields | changes))


#: Switches the design check off for tests of something else.
LOOSE = {"linearity_design_tolerance": 1e6}


class ConfoundedPlant(ManufacturedPlant):
    """Plant whose loft offset has no effect, so it cannot be identified."""

    plant_id = "confounded-test-plant"

    def simulate(
        self, subject: Mapping[str, float], condition: Mapping[str, float]
    ) -> Mapping[str, float]:
        """Ignore the loft offset."""
        return super().simulate(
            {**subject, "delivered_loft_offset_rad": 0.0}, condition
        )


class ProductPlant(ManufacturedPlant):
    """Plant that only sees the product of hand speed and release gain."""

    plant_id = "product-test-plant"

    def simulate(
        self, subject: Mapping[str, float], condition: Mapping[str, float]
    ) -> Mapping[str, float]:
        """Fold the two parameters into one."""
        product = subject["hand_speed_mps"] * subject["release_gain"]
        return super().simulate(
            {**subject, "hand_speed_mps": product / 4.0, "release_gain": 4.0},
            condition,
        )


class NonFinitePlant(ManufacturedPlant):
    """Plant that returns NaN."""

    def simulate(
        self, subject: Mapping[str, float], condition: Mapping[str, float]
    ) -> Mapping[str, float]:
        """Return a non-finite club speed."""
        return {**super().simulate(subject, condition), "club_speed": math.nan}


def test_noise_free_shots_return_the_true_parameters() -> None:
    data = study(noise_scale=0.0)
    estimate = calibrate_subject(
        ManufacturedPlant(), data.calibration, data.conditions, settings()
    )
    assert estimate.mean_mapping() == pytest.approx(TRUTH, rel=1e-7)
    assert estimate.source == "least_squares_fit"
    assert estimate.n_calibration_units == SHOTS


#: Two-sided 99.99 % normal range for the mean of the studies.
UNIT_SPREAD_SIGMAS = 3.9


@pytest.mark.parametrize(
    ("studies", "detected"),
    [
        pytest.param(100, 2.0, id="100_studies"),
        pytest.param(1000, 1.25, id="1000_studies", marks=pytest.mark.slow),
    ],
)
@pytest.mark.parametrize(
    ("noise_sd", "shots"), [(NOISE, SHOTS), (None, 31)], ids=["declared", "pooled"]
)
def test_standardised_errors_have_unit_spread(
    noise_sd: dict[str, float] | None, shots: int, studies: int, detected: float
) -> None:
    z = []
    for seed in range(studies):
        data = study(seed=seed, calibration_shots=shots, held_out_shots=2)
        estimate = calibrate_subject(
            ManufacturedPlant(),
            data.calibration,
            data.conditions,
            # Nothing is refused, so the studies are not a selected part.
            settings(noise_sd=noise_sd, misfit_quantile=1.0 - 1e-9, **LOOSE),
        )
        error = np.array(estimate.mean) - np.array([TRUTH[n] for n in estimate.names])
        z.append(error @ np.linalg.solve(np.array(estimate.covariance), error))
    # With a known scale z is chi-square with 3 degrees of freedom: mean 3,
    # variance 6. With a scale estimated from v degrees of freedom it is 3 times
    # F(3, v), whose mean 3 v / (v - 2) lies between 3 and 3.21 for v >= 30, and
    # whose variance is at most 8.2. The band is that range widened by 3.9
    # standard errors of the mean, and the last two lines show that a covariance
    # wrong by the factor ``detected`` leaves it: 1.25 with 1000 studies, 2 with 100.
    highest, variance = (3.0, 6.0) if noise_sd else (3.0 * 30.0 / 28.0, 8.2)
    margin = UNIT_SPREAD_SIGMAS * math.sqrt(variance / studies)
    low, high = 3.0 - margin, highest + margin
    mean = float(np.mean(z))
    assert low < mean < high
    assert mean / detected < low
    assert mean * detected > high


def first_shot(data: SyntheticStudy) -> tuple[Any, ...]:
    """Return the records of one shot per condition."""
    return tuple(m for m in data.calibration if m.measurement_id.endswith(":0"))


def test_declared_noise_fixes_the_covariance_whatever_the_residuals() -> None:
    # Equal design, truth and declared noise. The Jacobian moves a little with the
    # fitted mean, the residual variance by a factor of thousands.
    sds = []
    for seed in range(60):
        data = study(seed=seed)
        fitted = calibrate_subject(
            ManufacturedPlant(), first_shot(data), data.conditions, settings(**LOOSE)
        )
        sds.append(math.sqrt(fitted.covariance[0][0]))
        assert fitted.scale_degrees_of_freedom is None
        assert fitted.reduced_chi_square is not None
    assert max(sds) / min(sds) < 1.5


def test_the_declared_noise_sets_the_scale_of_the_covariance() -> None:
    exact = study(noise_scale=0.0)
    doubled = {name: 2.0 * sd for name, sd in NOISE.items()}
    one, two = (
        np.array(
            calibrate_subject(
                ManufacturedPlant(),
                exact.calibration,
                exact.conditions,
                settings(noise_sd=noise, **LOOSE),
            ).covariance
        )
        for noise in (NOISE, doubled)
    )
    assert np.all(np.diag(one) > 0.0)
    np.testing.assert_allclose(two, 4.0 * one, rtol=1e-5)


def adapting_study(sensitivity: float = 1.0) -> SyntheticStudy:
    """Return shots of a golfer who swings a longer club slower."""
    design = SyntheticStudyDesign(
        subjects={"s1": TRUTH},
        calibration_conditions={
            "base": REFERENCE_CONDITION,
            "longer": {**REFERENCE_CONDITION, "club_length_m": 1.3},
        },
        baseline_condition_id="base",
        held_out_conditions={"long": LONG},
        calibration_shots=8,
        held_out_shots=2,
        noise_sd=NOISE,
        seed=1,
    )
    truth = AdaptingGolferPlant(
        length_sensitivity=sensitivity, head_mass_sensitivity=0.0
    )
    return generate_synthetic_study(truth, design)


def test_a_fit_that_contradicts_the_declared_noise_is_refused() -> None:
    data = adapting_study()
    with pytest.raises(ContractError, match="reduced chi-square .* 77 degrees"):
        calibrate_subject(
            ManufacturedPlant(), data.calibration, data.conditions, settings()
        )
    # The same data fit the plant that made them.
    honest = calibrate_subject(
        AdaptingGolferPlant(length_sensitivity=1.0, head_mass_sensitivity=0.0),
        data.calibration,
        data.conditions,
        settings(),
    )
    assert honest.reduced_chi_square == pytest.approx(1.0, abs=0.6)


@pytest.mark.parametrize("studies", [150, pytest.param(500, marks=pytest.mark.slow)])
def test_correct_fits_are_refused_at_the_declared_rate(studies: int) -> None:
    # The refusals of a correct model are Binomial(studies, 0.1); the band is the
    # exact two-sided 99.9 % range.
    refused = 0
    for seed in range(studies):
        data = study(seed=seed, calibration_shots=2, held_out_shots=2)
        try:
            calibrate_subject(
                ManufacturedPlant(),
                data.calibration,
                data.conditions,
                settings(misfit_quantile=0.9, **LOOSE),
            )
        except ContractError as error:
            assert "contradicts the declared noise" in str(error)
            refused += 1
    low, high = binom.interval(0.999, studies, 0.1)
    assert low <= refused <= high


def test_pooled_weights_record_the_freedom_of_their_scale() -> None:
    data = study(calibration_shots=31)
    pooled = calibrate_subject(
        ManufacturedPlant(),
        data.calibration,
        data.conditions,
        settings(noise_sd=None),
    )
    # 31 shots of one condition leave 30 degrees of freedom per quantity.
    assert pooled.scale_degrees_of_freedom == 30
    assert pooled.reduced_chi_square == pytest.approx(1.0, abs=0.1)
    # A misfit is not testable against weights taken from the same shots; it
    # widens the covariance and shows in the recorded chi-square.
    assert type(pooled).from_dict(pooled.to_dict()) == pooled


def test_the_estimate_names_the_plant_that_was_fitted() -> None:
    data = adapting_study()
    plants = [
        AdaptingGolferPlant(length_sensitivity=k, head_mass_sensitivity=0.0)
        for k in (1.0, 1.01)
    ]
    fits = [
        calibrate_subject(plant, data.calibration, data.conditions, settings())
        for plant in plants
    ]
    assert [fit.plant_identity for fit in fits] == [plant_identity(p) for p in plants]
    assert fits[0].calibration_digest != fits[1].calibration_digest


def test_integer_and_float_conditions_have_one_digest() -> None:
    data = study()
    whole = {"base": {**REFERENCE_CONDITION, "shaft_stiffness_scale": 1}}
    first, second = (
        calibrate_subject(ManufacturedPlant(), data.calibration, conditions, settings())
        for conditions in (data.conditions, whole)
    )
    assert first == second


class NuisancePlant(ManufacturedPlant):
    """Plant whose loft offset is declared a numerical allowance."""

    nuisance_parameters: Mapping[str, tuple[float, float]] = {
        "delivered_loft_offset_rad": (0.02, 0.05)
    }


def without_loft(values: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``values`` for the fitted parameters of :class:`NuisancePlant`."""
    return {k: v for k, v in values.items() if k != "delivered_loft_offset_rad"}


def test_a_nuisance_parameter_is_held_and_keeps_its_declared_spread() -> None:
    data = study(calibration_shots=40)
    chosen = settings(initial_guess=without_loft(GUESS), bounds=without_loft(BOUNDS))
    fitted = calibrate_subject(
        NuisancePlant(), data.calibration, data.conditions, chosen
    )
    assert fitted.names == NuisancePlant.subject_parameter_names
    assert fitted.mean[2] == 0.02
    assert fitted.covariance[2] == (0.0, 0.0, 0.05**2)
    assert [row[2] for row in fitted.covariance[:2]] == [0.0, 0.0]
    # The other two are fitted: 40 shots give them far less than the prior guess.
    assert fitted.mean[:2] == pytest.approx((9.5, 4.3), rel=0.05)
    assert fitted.covariance[0][0] > 0.0


def test_a_nuisance_parameter_cannot_be_offered_to_the_fit() -> None:
    data = study()
    with pytest.raises(ContractError, match="nuisance"):
        calibrate_subject(
            NuisancePlant(), data.calibration, data.conditions, settings()
        )


def test_the_digest_covers_the_declared_allowance() -> None:
    class WiderPlant(NuisancePlant):
        nuisance_parameters = {"delivered_loft_offset_rad": (0.02, 0.06)}

    data = study()
    chosen = settings(initial_guess=without_loft(GUESS), bounds=without_loft(BOUNDS))
    digests = {
        calibrate_subject(
            plant, data.calibration, data.conditions, chosen
        ).calibration_digest
        for plant in (NuisancePlant(), WiderPlant())
    }
    assert len(digests) == 2


def test_a_trial_point_the_plant_refuses_does_not_end_the_fit() -> None:
    data = study()

    class NarrowPlant(ManufacturedPlant):
        refusals = 0

        def simulate(
            self, subject: Mapping[str, float], condition: Mapping[str, float]
        ) -> Mapping[str, float]:
            # A wall just beyond the optimum, which full steps overshoot.
            if subject["release_gain"] > 5.0:
                type(self).refusals += 1
                raise ContractError("release_gain beyond the test wall")
            return super().simulate(subject, condition)

    start = settings(
        initial_guess={**GUESS, "hand_speed_mps": 3.0},
        bounds={
            "hand_speed_mps": (2.0, 20.0),
            "release_gain": (0.5, 10.0),
            "delivered_loft_offset_rad": (-0.3, 0.3),
        },
        **LOOSE,
    )
    fitted = calibrate_subject(NarrowPlant(), data.calibration, data.conditions, start)
    free = calibrate_subject(
        ManufacturedPlant(), data.calibration, data.conditions, start
    )
    assert NarrowPlant.refusals > 0
    assert fitted.mean == pytest.approx(free.mean, rel=1e-6)


def test_a_start_the_plant_refuses_is_refused_with_its_reason() -> None:
    data = study()
    outside = settings(
        initial_guess={**GUESS, "delivered_loft_offset_rad": 2.0},
        bounds={**BOUNDS, "delivered_loft_offset_rad": (-0.3, 3.0)},
        **LOOSE,
    )
    with pytest.raises(ContractError, match="fit failed.*spin loft"):
        calibrate_subject(
            ManufacturedPlant(), data.calibration, data.conditions, outside
        )


def test_estimate_and_digest_ignore_record_order() -> None:
    data = study()
    plant = ManufacturedPlant()
    first = calibrate_subject(plant, data.calibration, data.conditions, settings())
    second = calibrate_subject(
        plant, data.calibration[::-1], data.conditions, settings()
    )
    assert first == second


def test_digest_identifies_the_plant_and_the_measurements() -> None:
    class NewVersion(ManufacturedPlant):
        plant_version = "2"

    data = study()
    runs = [
        (ManufacturedPlant(), data.calibration),
        (NewVersion(), data.calibration),
        (ManufacturedPlant(), study(seed=6).calibration),
    ]
    digests = {
        calibrate_subject(p, m, data.conditions, settings()).calibration_digest
        for p, m in runs
    }
    assert len(digests) == 3


def test_any_held_out_record_is_a_leak() -> None:
    data = study()
    mixed = (*data.calibration, data.held_out[0])
    # The leak is reported even though the call has other faults as well.
    foreign = replace(data.held_out[0], subject_id="s9", condition_id="nowhere")
    for records in (mixed, (*data.calibration, foreign), data.held_out):
        with pytest.raises(SplitLeakError):
            calibrate_subject(ManufacturedPlant(), records, data.conditions, settings())


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"subject_id": "s2"}, "mixes subjects"),
        ({"condition_id": "nowhere"}, "unknown conditions"),
        ({"quantity": "face_angle", "unit": "rad"}, "does not produce"),
    ],
)
def test_foreign_records_are_refused(change: dict[str, Any], message: str) -> None:
    data = study()
    records = (*data.calibration[1:], replace(data.calibration[0], **change))
    with pytest.raises(ContractError, match=message):
        calibrate_subject(ManufacturedPlant(), records, data.conditions, settings())


def test_empty_repeated_or_misdescribed_inputs_are_refused() -> None:
    data = study()
    plant = ManufacturedPlant()
    with pytest.raises(ContractError, match="at least one"):
        calibrate_subject(plant, (), data.conditions, settings())
    with pytest.raises(ContractError, match="twice"):
        calibrate_subject(
            plant,
            (*data.calibration, data.calibration[0]),
            data.conditions,
            settings(),
        )
    with pytest.raises(ContractError, match="must set exactly"):
        calibrate_subject(
            plant, data.calibration, {"base": {"club_length_m": 1.1}}, settings()
        )
    partial = settings(
        initial_guess={"release_gain": 4.0}, bounds={"release_gain": (1.0, 9.0)}
    )
    with pytest.raises(ContractError, match="initial_guess must name"):
        calibrate_subject(plant, data.calibration, data.conditions, partial)


@pytest.mark.parametrize("plant", [ConfoundedPlant(), ProductPlant()])
def test_unidentified_parameters_are_refused(plant: ManufacturedPlant) -> None:
    data = study()
    with pytest.raises(ContractError, match="rank_deficient"):
        calibrate_subject(plant, data.calibration, data.conditions, settings())


def test_fewer_values_than_parameters_are_refused() -> None:
    data = study()
    with pytest.raises(ContractError, match="cannot identify"):
        calibrate_subject(
            ManufacturedPlant(), data.calibration[:3], data.conditions, settings()
        )


def test_non_convergence_is_refused() -> None:
    data = study()
    with pytest.raises(ContractError, match="did not converge"):
        calibrate_subject(
            ManufacturedPlant(),
            data.calibration,
            data.conditions,
            settings(max_evaluations=1),
        )


def test_a_fit_that_ends_on_a_bound_is_refused() -> None:
    data = study()
    tight = settings(bounds={**BOUNDS, "hand_speed_mps": (6.0, 8.5)}, **LOOSE)
    with pytest.raises(ContractError, match="at a bound"):
        calibrate_subject(ManufacturedPlant(), data.calibration, data.conditions, tight)


def test_non_finite_simulation_is_refused() -> None:
    data = study()
    with pytest.raises(ContractError, match="returned a non-finite value"):
        calibrate_subject(
            NonFinitePlant(), data.calibration, data.conditions, settings()
        )


@pytest.mark.parametrize("shots", [2, 10, 30])
def test_too_few_shots_to_estimate_weights_are_refused(shots: int) -> None:
    data = study(calibration_shots=shots)
    with pytest.raises(ContractError, match="degrees of freedom"):
        calibrate_subject(
            ManufacturedPlant(),
            data.calibration,
            data.conditions,
            settings(noise_sd=None),
        )


def test_weights_must_be_available() -> None:
    plant = ManufacturedPlant()
    exact = study(noise_scale=0.0, calibration_shots=31)
    with pytest.raises(ContractError, match="supply noise_sd"):
        calibrate_subject(
            plant, exact.calibration, exact.conditions, settings(noise_sd=None)
        )
    with pytest.raises(ContractError, match="does not cover"):
        calibrate_subject(
            plant,
            exact.calibration,
            exact.conditions,
            settings(noise_sd={"club_speed": 0.5}),
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"bounds": {"release_gain": (0.0, 1.0)}},
        {"bounds": {**BOUNDS, "release_gain": (3.5, 5.5)}},
        {"bounds": {**BOUNDS, "release_gain": (2.5, math.inf)}},
        {"bounds": {**BOUNDS, "release_gain": (2.5,)}},
        {"initial_guess": {**GUESS, "release_gain": math.nan}},
        {"noise_sd": {"club_speed": 0.0}},
        {"max_evaluations": 0},
        {"misfit_quantile": 0.0},
        {"misfit_quantile": 1.0},
        {"misfit_quantile": math.nan},
        {"linearity_probe_sds": 0.0},
        {"linearity_design_tolerance": 0.0},
        {"linearity_design_tolerance": math.inf},
        {"linearity_design_tolerance": -0.1},
    ],
)
def test_malformed_settings_are_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ContractError):
        settings(**changes)


def test_digest_identifies_the_conditions_and_the_settings() -> None:
    data = study()

    def digest(conditions: Any = data.conditions, **changes: Any) -> str | None:
        return calibrate_subject(
            ManufacturedPlant(), data.calibration, conditions, settings(**changes)
        ).calibration_digest

    heavier = {**data.conditions, "base": {**REFERENCE_CONDITION, "head_mass_kg": 0.21}}
    digests = [
        digest(),
        digest(heavier),
        digest(noise_sd={**NOISE, "club_speed": 0.6}),
        digest(bounds={**BOUNDS, "release_gain": (2.6, 5.5)}),
        digest(initial_guess={**GUESS, "release_gain": 3.6}),
        digest(max_evaluations=150),
        digest(misfit_quantile=0.9999),
        digest(linearity_probe_sds=1.9),
        digest(linearity_design_tolerance=0.26),
    ]
    assert len(set(digests)) == len(digests)
    # A condition without calibration shots cannot affect the fit.
    assert digest({"base": REFERENCE_CONDITION}) == digests[0]
