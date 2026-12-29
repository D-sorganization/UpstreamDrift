"""Recompute the calibration numbers that manual chapter 71 states (#17181).

The table ``tbl-prediction-calibration-coverage`` and the sentences on the misfit
test quote the constants below. Each regime has a fixed number of studies and
fixed seeds, so a rerun of unchanged code gives the same counts. A later change may
move a rate by its Monte-Carlo error: half the width of the exact 99.9 % binomial
range at the documented rate. Coverage that the chapter calls nominal must also lie
in the exact 99.9 % range centred on 90 %. No measurement is involved; these are
simulated studies of the manufactured test plant.

Reproduce with::

    python3 -m pytest -m slow -n 4 --no-cov \\
        tests/unit/prediction_validation/test_documented_calibration_evidence.py
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import pytest
from scipy.stats import binom

from tests.unit.prediction_validation.test_prediction_coverage import (
    Outcome,
    Regime,
    Triple,
    acceptance_band,
    simulate,
)

#: Minutes per regime; the lane's default limit is meant for unit tests.
pytestmark = [pytest.mark.unit, pytest.mark.slow, pytest.mark.timeout(1800)]

DESIGN_STUDIES = 4000
MISFIT_STUDIES = 2000
REFUSED_STUDIES = 200
CONFIDENCE = 0.999
MISFIT_QUANTILE = 0.999
#: Weakest point of the design check with the default bounds of the regimes.
WEAKEST: tuple[Triple, Triple] = ((11.25, 3.25, 0.065), (11.25, 3.25, 0.065))
WIDE = ((2.0, 20.0), (0.5, 10.0), (-0.4, 0.4))
#: Weakest point of the middle half of ``WIDE`` that the plant can simulate.
WIDE_WEAKEST: tuple[Triple, Triple] = ((15.5, 2.875, 0.2), (15.5, 2.875, 0.2))
#: Accepts every design, to show what the design check prevents.
UNCHECKED = 1e6


@dataclass(frozen=True)
class Documented:
    """Rates in percent; ranges are over the five quantities."""

    refused: float
    expected: tuple[float, float]
    predictive: tuple[float, float]


def numbered(number: int, regime: Regime) -> Regime:
    """Return the regime with seeds that start at ``number`` times 100 000."""
    return replace(regime, first_seed=100_000 * number, misfit_quantile=MISFIT_QUANTILE)


def unchecked(number: int, shots: int) -> Regime:
    """Return a refused design with the design check switched off."""
    return numbered(
        number,
        Regime(
            studies=DESIGN_STUDIES,
            calibration_shots=shots,
            subjects=WEAKEST,
            design_tolerance=UNCHECKED,
        ),
    )


BASE = Regime(studies=DESIGN_STUDIES)
#: Accepted designs.
ACCEPTED = {
    "12_shots_start_a": numbered(1, BASE),
    "12_shots_start_b": numbered(2, replace(BASE, start=(6.5, 5.2, -0.08))),
    "12_shots_start_c": numbered(3, replace(BASE, start=(12.5, 2.7, 0.1))),
    "12_shots_weakest_subject": numbered(4, replace(BASE, subjects=WEAKEST)),
    "3_plus_3_shots": numbered(
        5, replace(BASE, calibration_shots=3, two_conditions=True)
    ),
    "28_shots_wide_bounds_weakest_subject": numbered(
        6, replace(BASE, calibration_shots=28, bounds=WIDE, subjects=WIDE_WEAKEST)
    ),
    "31_shots_pooled": numbered(
        7, replace(BASE, calibration_shots=31, declared_noise=False)
    ),
}
#: Refused designs with the check switched off, for the weakest subject.
UNCHECKED_DESIGNS = {
    "2_shots": unchecked(8, 2),
    "6_shots": unchecked(9, 6),
    "8_shots": unchecked(10, 8),
}
#: A tenth of the width from the low bounds of ``WIDE``, where nothing is checked.
OUTSIDE: tuple[Triple, Triple] = ((3.8, 1.45, 0.1), (3.8, 1.45, 0.1))
#: Accepted designs outside the conditions that the check assumes.
LIMITS = {
    "28_shots_wide_bounds_subject_outside": numbered(
        11, replace(BASE, calibration_shots=28, bounds=WIDE, subjects=OUTSIDE)
    ),
    "31_shots_pooled_wide_bounds": numbered(
        12, replace(BASE, calibration_shots=31, declared_noise=False, bounds=WIDE)
    ),
}
#: Twelve shots whose true noise is this many times the declared one.
MISFIT = {
    factor: numbered(20 + index, Regime(studies=MISFIT_STUDIES, noise_factor=factor))
    for index, factor in enumerate((1.0, 1.15, 1.25, 1.35, 2.0))
}


DOCUMENTED = {
    "12_shots_start_a": Documented(0.05, (89.8, 91.1), (89.5, 90.6)),
    "12_shots_start_b": Documented(0.03, (89.9, 90.9), (89.5, 90.7)),
    "12_shots_start_c": Documented(0.2, (88.9, 90.3), (89.2, 90.6)),
    "12_shots_weakest_subject": Documented(0.05, (89.6, 90.4), (89.4, 90.8)),
    "3_plus_3_shots": Documented(0.1, (89.3, 90.3), (89.1, 90.6)),
    "28_shots_wide_bounds_weakest_subject": Documented(
        0.03, (89.5, 90.0), (89.0, 91.0)
    ),
    "31_shots_pooled": Documented(0.12, (89.8, 90.5), (89.5, 90.3)),
}
DOCUMENTED_UNCHECKED = {
    "2_shots": Documented(0.33, (86.5, 89.9), (89.4, 90.5)),
    "6_shots": Documented(0.07, (89.4, 90.4), (88.7, 90.3)),
    "8_shots": Documented(0.07, (87.9, 89.2), (89.1, 90.1)),
}
DOCUMENTED_LIMITS = {
    "28_shots_wide_bounds_subject_outside": Documented(0.1, (83.4, 90.4), (89.2, 90.1)),
    "31_shots_pooled_wide_bounds": Documented(40.2, (87.1, 89.8), (88.7, 90.4)),
}
#: The shortfall of six shots is not resolved from noise with 4000 studies.
RESOLVED_SHORTFALLS = ("2_shots", "8_shots")
DOCUMENTED_MISFIT = {
    1.0: Documented(0.05, (89.0, 91.1), (89.7, 91.4)),
    1.15: Documented(7.85, (84.5, 85.5), (88.8, 91.2)),
    1.25: Documented(32.8, (80.6, 82.4), (86.6, 90.0)),
    1.35: Documented(63.85, (75.9, 81.5), (86.3, 92.8)),
    2.0: Documented(100.0, (0.0, 0.0), (0.0, 0.0)),
}


def summary(outcome: Outcome, studies: int) -> Documented:
    """Return the rates of an outcome in percent."""

    def coverage(interval: str) -> tuple[float, float]:
        if not outcome.accepted:
            return (0.0, 0.0)
        rates = [
            100.0 * count / outcome.accepted
            for (kind, _), count in outcome.hits.items()
            if kind == interval
        ]
        return min(rates), max(rates)

    return Documented(
        100.0 * (studies - outcome.accepted) / studies,
        coverage("expected"),
        coverage("predictive"),
    )


def assert_documented(measured: float, documented: float, studies: int) -> None:
    """Compare rates in percent within the Monte-Carlo error of the documented one."""
    low, high = binom.interval(CONFIDENCE, studies, documented / 100.0)
    # Never tighter than one study, and the constants are rounded to 0.1.
    allowance = max(50.0 * (high - low), 100.0) / studies + 0.05
    assert measured == pytest.approx(documented, abs=allowance)


def assert_summary(outcome: Outcome, studies: int, documented: Documented) -> None:
    """Compare every rate of a regime with its documented value."""
    found = summary(outcome, studies)
    assert_documented(found.refused, documented.refused, studies)
    pairs = zip(
        (*found.expected, *found.predictive),
        (*documented.expected, *documented.predictive),
        strict=True,
    )
    for measured, stated in pairs:
        assert_documented(measured, stated, outcome.accepted)


@pytest.mark.parametrize("name", ACCEPTED)
def test_accepted_designs_cover_at_the_stated_level(name: str) -> None:
    chosen = ACCEPTED[name]
    outcome = simulate(chosen)
    # With pooled weights the noise is estimated, so the verdict can vary.
    assert not chosen.declared_noise or "design" not in outcome.refusals
    assert_summary(outcome, chosen.studies, DOCUMENTED[name])
    low, high = acceptance_band(outcome.accepted)
    for hits in outcome.hits.values():
        assert low <= hits <= high


@pytest.mark.parametrize("name", UNCHECKED_DESIGNS)
def test_what_the_design_check_prevents(name: str) -> None:
    chosen = UNCHECKED_DESIGNS[name]
    outcome = simulate(chosen)
    assert_summary(outcome, chosen.studies, DOCUMENTED_UNCHECKED[name])
    low, _ = acceptance_band(outcome.accepted)
    assert (min(outcome.hits.values()) < low) is (name in RESOLVED_SHORTFALLS)
    checked = replace(chosen, design_tolerance=0.25, studies=REFUSED_STUDIES)
    assert simulate(checked).refusals == {"design": REFUSED_STUDIES}


@pytest.mark.parametrize("name", LIMITS)
def test_the_limits_of_the_design_check(name: str) -> None:
    chosen = LIMITS[name]
    outcome = simulate(chosen)
    assert_summary(outcome, chosen.studies, DOCUMENTED_LIMITS[name])
    # Both limits are real: some interval covers less than its stated level.
    low, _ = acceptance_band(outcome.accepted)
    assert min(outcome.hits.values()) < low


@pytest.mark.parametrize("factor", MISFIT)
def test_the_effect_of_noise_declared_too_small(factor: float) -> None:
    chosen = MISFIT[factor]
    outcome = simulate(chosen)
    assert set(outcome.refusals) <= {"misfit"}
    documented = DOCUMENTED_MISFIT[factor]
    if outcome.accepted:
        assert_summary(outcome, chosen.studies, documented)
    else:
        assert documented == Documented(100.0, (0.0, 0.0), (0.0, 0.0))
