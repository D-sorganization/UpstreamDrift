"""Interval coverage on synthetic studies, with a negative control (#17181).

Each replication draws a new subject and a new study, calibrates on the
calibration shots only, predicts one held-out condition and asks whether the
interval holds the held-out result. Hits are independent across replications, so
their number is Binomial(REPLICATIONS, p). The accepted range is the exact
two-sided 99.9 % range for p = 0.90. For 400 replications that is 339 to 378
hits, or 84.8 % to 94.5 %. Each check of a correct implementation falls outside
with a probability of at most 0.1 %, and the seeds are fixed.

The regimes cover what is hard for an interval: the fewest shots a calibration
accepts here, few parameter draws, and weights estimated from the residuals. The
number of draws does not change the coverage, so most regimes use a moderate one.

With fewer shots the linearised covariance is too narrow: without the linearity
checks, one shot covers 85 % instead of 90 % for club speed. Those designs are
refused, and the tests assert the refusal. Every band is centred on the stated
level.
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

REPLICATIONS = 400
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
FIT = CalibrationSettings(
    initial_guess=dict(zip(SUBJECT_PARAMETERS, (9.0, 4.0, 0.0), strict=True)),
    bounds=dict(
        zip(
            SUBJECT_PARAMETERS,
            ((2.0, 20.0), (0.5, 10.0), (-0.4, 0.4)),
            strict=True,
        )
    ),
    noise_sd=NOISE,
    # Refuse nothing, so that every replication counts and the hits stay binomial.
    misfit_quantile=1.0 - 1e-12,
)


@dataclass(frozen=True)
class Regime:
    """What varies between the coverage simulations."""

    calibration_shots: int = 8
    n_samples: int = 200
    declared_noise: bool = True
    adapting: bool = False


REGIMES = {
    "eight_shots": Regime(),
    # The fewest shots of the reference condition that pass the design check.
    "six_shots": Regime(calibration_shots=6),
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


@cache
def hits(regime: Regime) -> Mapping[tuple[str, str], int]:
    """Count hits by ``(interval, quantity)`` over all replications.

    ``predictive`` counts held-out measured differences of means inside the
    predictive interval; ``expected`` counts true changes inside the expected
    interval.
    """
    model = ManufacturedPlant()
    truth = (
        AdaptingGolferPlant(length_sensitivity=1.5, head_mass_sensitivity=0.5)
        if regime.adapting
        else model
    )
    subjects = np.random.default_rng(17181).uniform(
        (8.0, 3.5, -0.03), (11.0, 4.5, 0.05), (REPLICATIONS, 3)
    )
    fit = FIT if regime.declared_noise else replace(FIT, noise_sd=None)
    count: Counter[tuple[str, str]] = Counter()
    for seed, parameters in enumerate(subjects.tolist()):
        study = generate_synthetic_study(
            truth,
            SyntheticStudyDesign(
                subjects={"s": dict(zip(SUBJECT_PARAMETERS, parameters, strict=True))},
                calibration_conditions={"base": REFERENCE_CONDITION},
                baseline_condition_id="base",
                held_out_conditions={"treated": TREATED},
                calibration_shots=max(2, regime.calibration_shots),
                held_out_shots=HELD_OUT_SHOTS,
                noise_sd=NOISE,
                seed=seed,
            ),
        )
        receipt = predict_intervention(
            model,
            calibrate_subject(
                model,
                calibration_records(study, regime.calibration_shots),
                study.conditions,
                fit,
            ),
            study.intervention("treated"),
            PredictionSettings(
                n_samples=regime.n_samples,
                # Not the study's seed: the prediction must not reuse the
                # generator stream that made the noise it is tested on.
                seed=10_000 + seed,
                interval_level=LEVEL,
                population="synthetic subjects",
                noise_model=NoiseModel(HELD_OUT_SHOTS, HELD_OUT_SHOTS, NOISE),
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
    return count


#: 20 draws are the harder sibling of 40, and six shots of eight.
SLOW_REGIMES = frozenset({"40_draws", "eight_shots"})
REFUSED_STUDIES = 50


def acceptance_band() -> tuple[int, int]:
    """Return the exact two-sided range of accepted hit counts."""
    low, high = binom.interval(BAND_CONFIDENCE, REPLICATIONS, LEVEL)
    return int(low), int(high)


def test_the_stated_band_is_the_exact_binomial_band() -> None:
    assert acceptance_band() == (339, 378)


@pytest.mark.parametrize("quantity", MANUFACTURED_OUTCOMES)
@pytest.mark.parametrize("interval", ["predictive", "expected"])
@pytest.mark.parametrize(
    "regime",
    [
        pytest.param(name, marks=[pytest.mark.slow] if name in SLOW_REGIMES else [])
        for name in REGIMES
    ],
)
def test_intervals_have_their_stated_coverage(
    regime: str, interval: str, quantity: str
) -> None:
    low, high = acceptance_band()
    assert low <= hits(REGIMES[regime])[interval, quantity] <= high


def test_coverage_collapses_when_the_golfer_adapts() -> None:
    # Negative control: the fixed-hand model cannot represent this truth.
    adapted = hits(Regime(adapting=True))
    assert adapted["predictive", "club_speed"] / REPLICATIONS < 0.6


@pytest.mark.parametrize("shots", [1, 2, 3, 4, 5])
def test_designs_whose_intervals_would_be_too_narrow_are_all_refused(
    shots: int,
) -> None:
    # The design check does not see the measured values, so the share is exactly
    # one, not a rate with a band.
    refused = 0
    for seed in range(REFUSED_STUDIES):
        study = generate_synthetic_study(
            ManufacturedPlant(),
            SyntheticStudyDesign(
                subjects={
                    "s": dict(zip(SUBJECT_PARAMETERS, (9.5, 4.0, 0.01), strict=True))
                },
                calibration_conditions={"base": REFERENCE_CONDITION},
                baseline_condition_id="base",
                held_out_conditions={"treated": TREATED},
                calibration_shots=max(2, shots),
                held_out_shots=2,
                noise_sd=NOISE,
                seed=seed,
            ),
        )
        with pytest.raises(ContractError, match="too weak for a linearised covariance"):
            calibrate_subject(
                ManufacturedPlant(),
                calibration_records(study, shots),
                study.conditions,
                FIT,
            )
        refused += 1
    assert refused == REFUSED_STUDIES
