"""Interval coverage on synthetic studies, with a negative control (#17181).

Each replication draws a new subject and a new study, calibrates on the
calibration shots only, predicts one held-out condition and asks whether the
interval holds the held-out result. Hits are independent across replications, so
their number is Binomial(studies, p). The accepted range is the exact two-sided
99.9 % range for p = 0.90. Each check of a correct implementation falls outside
with a probability of at most 0.1 %, and the seeds are fixed. Every regime runs
twice: with 100 studies by default (accepted 79 to 98 hits) and with 400 in the slow
lane (339 to 378 hits, or 84.8 % to 94.5 %), which sees a four times smaller
variance.

The regimes cover what is hard for an interval: the fewest shots a calibration
accepts here, few parameter draws, and weights estimated from the residuals. The
number of draws does not change the coverage, so most regimes use a moderate one.

With fewer shots the linearised covariance can be too narrow. Those designs are
refused, and the tests assert the refusal. Every band is centred on the stated
level. ``test_documented_calibration_evidence.py`` has the large simulations.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cache

import numpy as np
import pytest
from scipy.stats import binom

from src.shared.python.prediction_validation.calibration import (
    CalibrationSettings,
    calibrate_subject,
)
from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.manufactured_plant import (
    MANUFACTURED_OUTCOMES,
    REFERENCE_CONDITION,
    SUBJECT_PARAMETERS,
    AdaptingGolferPlant,
    ManufacturedPlant,
)
from src.shared.python.prediction_validation.measurement import OutcomeMeasurement
from src.shared.python.prediction_validation.prediction import (
    PredictionSettings,
    predict_intervention,
)
from src.shared.python.prediction_validation.receipt import NoiseModel
from src.shared.python.prediction_validation.synthetic_study import (
    SyntheticStudy,
    SyntheticStudyDesign,
    generate_synthetic_study,
)

pytestmark = pytest.mark.unit

FAST_STUDIES = 100
FULL_STUDIES = 400
LEVEL = 0.90
BAND_CONFIDENCE = 0.999
NOISE = {
    "club_speed": 0.5,
    "ball_speed": 0.8,
    "launch_angle": 0.015,
    "back_spin": 15.0,
    "carry_distance": 5.0,
}
# Few calibration and many held-out shots, so that parameter uncertainty is a
# visible part of the interval and an error in the covariance would show.
HELD_OUT_SHOTS = 25
TREATED = {
    "club_length_m": 1.22,
    "head_mass_kg": 0.23,
    "shaft_stiffness_scale": 0.7,
    "static_loft_rad": 0.23,
}
#: Second calibration condition that separates hand speed from release gain.
SEPARATING = {
    **REFERENCE_CONDITION,
    "head_mass_kg": 0.4,
    "shaft_stiffness_scale": 0.3,
}
Triple = tuple[float, float, float]
#: Range of the subjects: the middle half of :data:`BOUNDS`.
SUBJECT_LOW: Triple = (7.75, 3.25, -0.045)
SUBJECT_HIGH: Triple = (11.25, 4.75, 0.065)
BOUNDS = ((6.0, 13.0), (2.5, 5.5), (-0.1, 0.12))
#: Refuse no fit, so that every study counts and the hits stay binomial.
NO_MISFIT_TEST = 1.0 - 1e-12


@dataclass(frozen=True)
class Regime:
    """What varies between the coverage simulations.

    ``noise_factor`` multiplies the true noise and leaves the declared one.
    """

    studies: int = FULL_STUDIES
    first_seed: int = 0
    calibration_shots: int = 12
    two_conditions: bool = False
    n_samples: int = 200
    declared_noise: bool = True
    adapting: bool = False
    noise_factor: float = 1.0
    start: Triple = (9.0, 4.0, 0.0)
    bounds: tuple[tuple[float, float], ...] = BOUNDS
    subjects: tuple[Triple, Triple] = (SUBJECT_LOW, SUBJECT_HIGH)
    misfit_quantile: float = NO_MISFIT_TEST
    design_tolerance: float = 0.25

    def fit(self) -> CalibrationSettings:
        """Return the settings of every calibration."""
        return CalibrationSettings(
            initial_guess=dict(zip(SUBJECT_PARAMETERS, self.start, strict=True)),
            bounds=dict(zip(SUBJECT_PARAMETERS, self.bounds, strict=True)),
            noise_sd=NOISE if self.declared_noise else None,
            misfit_quantile=self.misfit_quantile,
            linearity_design_tolerance=self.design_tolerance,
        )

    def study(self, index: int, truth: ManufacturedPlant) -> SyntheticStudy:
        """Return the study with this index, on its own subject and noise."""
        seed = self.first_seed + index
        subject = np.random.default_rng([17181, seed]).uniform(*self.subjects)
        conditions = {"base": REFERENCE_CONDITION}
        if self.two_conditions:
            conditions["separating"] = SEPARATING
        design = SyntheticStudyDesign(
            subjects={
                "s": dict(zip(SUBJECT_PARAMETERS, subject.tolist(), strict=True))
            },
            calibration_conditions=conditions,
            baseline_condition_id="base",
            held_out_conditions={"treated": TREATED},
            calibration_shots=max(2, self.calibration_shots),
            held_out_shots=HELD_OUT_SHOTS,
            noise_sd={name: self.noise_factor * sd for name, sd in NOISE.items()},
            seed=seed,
        )
        return generate_synthetic_study(truth, design)


REGIMES = {
    # The fewest shots of the reference condition that the design check accepts.
    "twelve_shots": Regime(),
    "three_plus_three_shots": Regime(calibration_shots=3, two_conditions=True),
    "20_draws": Regime(n_samples=20),
    "40_draws": Regime(n_samples=40),
    # 31 shots leave 30 degrees of freedom, the fewest that are accepted.
    "pooled_weights": Regime(calibration_shots=31, declared_noise=False),
}


def calibration_records(
    study: SyntheticStudy, shots: int
) -> tuple[OutcomeMeasurement, ...]:
    """Return the records of the first ``shots`` calibration shots.

    A design needs two shots per condition, so one shot is a part of two.
    """
    kept = {f"{shot}" for shot in range(shots)}
    return tuple(
        m for m in study.calibration if m.measurement_id.rpartition(":")[2] in kept
    )


@dataclass(frozen=True)
class Outcome:
    """Counts of one regime; coverage is over the accepted studies.

    ``hits`` is by ``(interval, quantity)``. ``predictive`` counts held-out
    measured differences of means inside the predictive interval; ``expected``
    counts true changes inside the expected interval.
    """

    accepted: int
    refusals: Mapping[str, int]
    hits: Mapping[tuple[str, str], int]


@cache
def simulate(regime: Regime) -> Outcome:
    """Calibrate and predict every study of a regime."""
    model = ManufacturedPlant()
    truth = (
        AdaptingGolferPlant(length_sensitivity=1.5, head_mass_sensitivity=0.5)
        if regime.adapting
        else model
    )
    fit = regime.fit()
    refusals: Counter[str] = Counter()
    count: Counter[tuple[str, str]] = Counter()
    for index in range(regime.studies):
        study = regime.study(index, truth)
        records = calibration_records(study, regime.calibration_shots)
        try:
            estimate = calibrate_subject(model, records, study.conditions, fit)
        except ContractError as refusal:
            refusals[refusal_reason(refusal)] += 1
            continue
        receipt = predict_intervention(
            model,
            estimate,
            study.intervention("treated"),
            PredictionSettings(
                n_samples=regime.n_samples,
                # Not the study's seed: the prediction must not reuse the
                # generator stream that made the noise it is tested on.
                seed=10_000_000 + regime.first_seed + index,
                interval_level=LEVEL,
                population="synthetic subjects",
                noise_model=NoiseModel(
                    HELD_OUT_SHOTS, HELD_OUT_SHOTS, study.design.noise_sd
                ),
                prerequisites=(),
            ),
        )
        for change in receipt.changes:
            name = change.quantity
            assert change.predictive_interval is not None
            low, high = change.predictive_interval
            measured = study.held_out_change("s", "treated", name).change
            count["predictive", name] += low <= measured <= high
            low, high = change.expected_interval
            true = study.true_changes["s", "treated", name]
            count["expected", name] += low <= true <= high
    return Outcome(regime.studies - refusals.total(), refusals, count)


def refusal_reason(refusal: ContractError) -> str:
    """Return ``design``, ``misfit`` or the message of any other refusal."""
    message = str(refusal)
    if "too weak for a linearised covariance" in message:
        return "design"
    return "misfit" if "contradicts the declared noise" in message else message


def acceptance_band(studies: int) -> tuple[int, int]:
    """Return the exact two-sided range of accepted hit counts."""
    low, high = binom.interval(BAND_CONFIDENCE, studies, LEVEL)
    return int(low), int(high)


def test_the_stated_bands_are_the_exact_binomial_bands() -> None:
    assert acceptance_band(FAST_STUDIES) == (79, 98)
    assert acceptance_band(FULL_STUDIES) == (339, 378)


STUDY_COUNTS = [FAST_STUDIES, pytest.param(FULL_STUDIES, marks=pytest.mark.slow)]


@pytest.mark.parametrize("quantity", MANUFACTURED_OUTCOMES)
@pytest.mark.parametrize("interval", ["predictive", "expected"])
@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.parametrize("studies", STUDY_COUNTS)
def test_intervals_have_their_stated_coverage(
    studies: int, regime: str, interval: str, quantity: str
) -> None:
    outcome = simulate(replace(REGIMES[regime], studies=studies))
    assert outcome.accepted == studies
    low, high = acceptance_band(studies)
    assert low <= outcome.hits[interval, quantity] <= high


@pytest.mark.parametrize("studies", STUDY_COUNTS)
def test_coverage_collapses_when_the_golfer_adapts(studies: int) -> None:
    # Negative control: the fixed-hand model cannot represent this truth.
    adapted = simulate(Regime(studies=studies, adapting=True))
    assert adapted.hits["predictive", "club_speed"] / studies < 0.6


@pytest.mark.parametrize("shots", [1, 2, 3, 5, 6, 8, 11])
def test_designs_whose_intervals_could_be_too_narrow_are_all_refused(
    shots: int,
) -> None:
    # The design check sees neither the measured values nor the start point, so
    # the share is exactly one, not a rate with a band.
    for start in ((9.0, 4.0, 0.0), (6.5, 5.2, -0.08), (12.5, 2.7, 0.1)):
        regime = Regime(studies=15, calibration_shots=shots, start=start)
        assert simulate(regime).refusals == {"design": regime.studies}
