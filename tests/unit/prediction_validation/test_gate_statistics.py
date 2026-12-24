"""Error rates of the scorecard gate statistics, proved by simulation (#17175).

A simulated rate is never compared with a hand-tuned tolerance. If the true rate
is at most ``nominal``, the count of events in ``n`` seeded studies exceeds
``binom.ppf(1 - TEST_TAIL, n, nominal)`` with probability at most ``TEST_TAIL``;
that quantile is the acceptance limit everywhere below.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.stats import binom

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.gate_statistics import (
    EXACT_BINOMIAL,
    MINIMUM_TAIL_DRAWS,
    SIMULATED_CLUSTER_NULL,
    CoverageBand,
    cluster_mean_interval,
    coverage_band,
    family_wise_confidence,
    interval_sharpness,
    minimum_draws,
    shared_baseline_correlation,
)

pytestmark = pytest.mark.unit

Array = NDArray[np.float64]
Scenario = Callable[[np.random.Generator, int, int], Array]

TEST_TAIL = 1e-4
CONFIDENCE = 0.95
#: ``low > 0`` is one side of the two-sided interval.
FALSE_PASS = 0.025
LEVEL = 0.9
#: Two-sided 90 percent quantile of the standard normal, from published tables.
Z90 = 1.6448536269514722
STUDIES = 4_000
UNITS_PER_CLUSTER = 2
DRAWS = 100_000
BAND_STUDIES = 100_000
#: Twelve participants with 200 held-out swings, shaped like the open-data rung.
OPEN_DATA_SIZES = (5, 8, 10, 12, 14, 16, 17, 18, 20, 22, 26, 32)
#: Calibration swings behind each participant's reference mean.
OPEN_DATA_BASELINE = 40


def at_most(events: int, studies: int, nominal: float) -> bool:
    """Return whether the count is consistent with a rate of at most ``nominal``."""
    return events <= binom.ppf(1.0 - TEST_TAIL, studies, nominal)


def at_least(events: int, studies: int, nominal: float) -> bool:
    """Return whether the count is consistent with a rate of at least ``nominal``."""
    return events >= binom.ppf(TEST_TAIL, studies, nominal)


def paired_null(rng: np.random.Generator, studies: int, clusters: int) -> Array:
    """Finding 7: true change 1, model predicts 2, no_change predicts 0.

    The shafts of a block share its baseline shots; every shaft mean has unit
    noise. Both predictions miss by 1, so their expected squared errors agree.
    """
    size = (studies, clusters, UNITS_PER_CLUSTER)
    measured = 1.0 + rng.normal(size=size) - rng.normal(size=(*size[:2], 1))
    return measured**2 - (2.0 - measured) ** 2


def gaussian_null(rng: np.random.Generator, studies: int, clusters: int) -> Array:
    """Finding 7, second script: Gaussian differences with a cluster effect."""
    size = (studies, clusters, UNITS_PER_CLUSTER)
    return 0.7 * rng.normal(size=(*size[:2], 1)) + 0.7 * rng.normal(size=size)


def heavy_tailed_null(rng: np.random.Generator, studies: int, clusters: int) -> Array:
    """Model and baseline miss each cluster by independent Student t(3) errors."""
    noise = rng.normal(size=(studies, clusters, UNITS_PER_CLUSTER))
    model, baseline = rng.standard_t(3, size=(2, studies, clusters, 1))
    return (baseline + noise) ** 2 - (model + noise) ** 2


def skewed_null(rng: np.random.Generator, studies: int, clusters: int) -> Array:
    """The true change is 1 everywhere; the model misses by N(0, 1) per cluster.

    Expected squared errors agree, but the differences have a long tail towards
    clusters that the model gets badly wrong.
    """
    size = (studies, clusters, UNITS_PER_CLUSTER)
    noise = 0.35 * (rng.normal(size=size) - rng.normal(size=(*size[:2], 1)))
    return (1.0 + noise) ** 2 - (rng.normal(size=(*size[:2], 1)) + noise) ** 2


def better_model(rng: np.random.Generator, studies: int, clusters: int) -> Array:
    """A perfect model; true changes vary between clusters by twice the noise."""
    size = (studies, clusters, UNITS_PER_CLUSTER)
    noise = rng.normal(size=size) - rng.normal(size=(*size[:2], 1))
    true = 2.0 * math.sqrt(2.0) * rng.normal(size=(*size[:2], 1))
    return (true + noise) ** 2 - noise**2


def passes(scenario: Scenario, clusters: int, studies: int = STUDIES) -> int:
    """Count the studies in which the model is declared better."""
    rng = np.random.default_rng([17175, clusters])
    names = [f"b{i}" for i in range(clusters) for _ in range(UNITS_PER_CLUSTER)]
    return sum(
        cluster_mean_interval(study.ravel(), names, confidence=CONFIDENCE).low > 0.0
        for study in scenario(rng, studies, clusters)
    )


@pytest.mark.parametrize("clusters", [6, 12, 30])
@pytest.mark.parametrize("scenario", [paired_null, gaussian_null])
def test_a_model_no_better_than_the_baseline_passes_at_the_nominal_rate(
    scenario: Scenario, clusters: int
) -> None:
    count = passes(scenario, clusters)
    assert at_most(count, STUDIES, FALSE_PASS)
    # Cluster means are normal here, so the interval is exact, not just safe.
    assert at_least(count, STUDIES, FALSE_PASS)


def test_the_percentile_bootstrap_fails_the_same_check() -> None:
    """The simulation can tell a wrong method from a right one."""
    rng = np.random.default_rng(1)
    means = paired_null(rng, STUDIES, 6).mean(axis=2)
    picks = rng.integers(0, 6, size=(1_000, 6))
    low = np.quantile(means[:, picks].mean(axis=2), FALSE_PASS, axis=1)
    assert not at_most(int((low > 0.0).sum()), STUDIES, FALSE_PASS)


@pytest.mark.parametrize("clusters", [6, 12, 30])
def test_symmetric_heavy_tails_stay_below_the_nominal_rate(clusters: int) -> None:
    assert at_most(passes(heavy_tailed_null, clusters), STUDIES, FALSE_PASS)


@pytest.mark.parametrize("clusters", [6, 30])
def test_known_limit_skewed_losses_exceed_the_nominal_rate(clusters: int) -> None:
    """Records a weakness that the docstring states; it is not a wanted result."""
    assert not at_most(passes(skewed_null, clusters), STUDIES, FALSE_PASS)


@pytest.mark.parametrize(("clusters", "power"), [(6, 0.05), (12, 0.5), (30, 0.9)])
def test_a_better_model_passes_more_often_with_more_clusters(
    clusters: int, power: float
) -> None:
    """Power floors of 1/20, 1/2 and 9/10; all exceed the 2.5 percent of the null."""
    assert at_least(passes(better_model, clusters), STUDIES, power)


def test_cluster_interval_matches_a_hand_computation() -> None:
    # Cluster means 1, 2 and 6: mean 3, variance 7; t(0.975, 2) = 4.30265273.
    result = cluster_mean_interval(
        [0.0, 2.0, 2.0, 5.0, 6.0, 7.0], list("aabccc"), confidence=0.95
    )
    half = 4.302652729911275 * math.sqrt(7.0 / 3.0)
    assert result.estimate == 3.0
    assert (result.low, result.high) == pytest.approx((3.0 - half, 3.0 + half))
    assert (result.n_clusters, result.degrees_of_freedom) == (3, 2)


def test_cluster_interval_weighs_clusters_equally_in_any_unit_order() -> None:
    values, names = [0.1, 0.2, 0.3, 0.7], ["a", "a", "a", "b"]
    result = cluster_mean_interval(values, names, confidence=0.9)
    assert result.estimate == pytest.approx((0.2 + 0.7) / 2)
    assert result == cluster_mean_interval(values[::-1], names[::-1], confidence=0.9)


def test_equal_clusters_give_a_zero_width_interval() -> None:
    result = cluster_mean_interval([0.1] * 5, list("aabbb"), confidence=0.95)
    assert result.low == result.estimate == result.high == 0.1


@pytest.mark.parametrize(
    ("values", "names", "confidence"),
    [
        ([], [], 0.95),
        ([1.0, 2.0], ["a", "a"], 0.95),
        ([1.0, 2.0], ["a"], 0.95),
        ([1.0], ["a", "b"], 0.95),
        ([1.0, math.nan], ["a", "b"], 0.95),
        ([1.0, math.inf], ["a", "b"], 0.95),
        ([1.0, 2.0], ["a", ""], 0.95),
        ([1.0, 2.0], ["a", "b"], 0.0),
        ([1.0, 2.0], ["a", "b"], 1.0),
        ([1.0, 2.0], ["a", "b"], math.nan),
        ([-1.7e308, 1.7e308], ["a", "b"], 0.95),
        ([-1e308, 1e308], ["a", "b"], 0.95),
    ],
)
def test_cluster_interval_refusals(
    values: list[float], names: list[str], confidence: float
) -> None:
    with pytest.raises(ContractError):
        cluster_mean_interval(values, names, confidence=confidence)


def band(sizes: Any, **changes: Any) -> CoverageBand:
    """Return a coverage band at the usual settings with ``changes`` applied."""
    settings: dict[str, Any] = {
        "level": LEVEL,
        "confidence": CONFIDENCE,
        "within_cluster_correlation": 0.5,
        "draws": DRAWS,
        "seed": 7,
        **changes,
    }
    return coverage_band(sizes, **settings)


def exact_binomial_band(n: int, level: Fraction, tail: Fraction) -> tuple[int, int]:
    """Return the equal-tailed band from the definition, in exact arithmetic."""
    # Integer numerators over a common denominator keep 300 units fast.
    hit, miss = level.numerator, level.denominator - level.numerator
    cumulative, total = 0, level.denominator**n
    bounds: list[int] = []
    for k in range(n + 1):
        cumulative += math.comb(n, k) * hit**k * miss ** (n - k)
        targets = (tail, 1 - tail)
        while len(bounds) < 2 and cumulative >= targets[len(bounds)] * total:
            bounds.append(k)
    return bounds[0], bounds[1]


@pytest.mark.parametrize("level", [0.8, 0.9, 0.95])
def test_independent_units_get_the_exact_binomial_band(level: float) -> None:
    for n in range(1, 301):
        expected = exact_binomial_band(n, Fraction(str(level)), Fraction("0.025"))
        for sizes, rho in (((n,), 0.0), ((1,) * n, 0.5)):
            result = band(sizes, level=level, within_cluster_correlation=rho)
            assert result == CoverageBand(*expected, n, EXACT_BINOMIAL)


def test_full_correlation_covers_whole_clusters() -> None:
    """At rho = 1 the count is the cluster size times a binomial count."""
    low, high = exact_binomial_band(60, Fraction("0.9"), Fraction("0.025"))
    result = band((4,) * 60, within_cluster_correlation=1.0)
    assert (result.low, result.high) == (4 * low, 4 * high)


def shared_baseline_counts(
    rng: np.random.Generator, sizes: tuple[int, ...], n_baseline: float
) -> NDArray[np.int64]:
    """Return covered counts of a calibrated model, as in finding 7's script.

    Every unit is an intervention mean with unit noise minus the mean of a
    baseline with ``n_baseline`` times as many shots, shared by its cluster.
    """
    noise_sd = math.sqrt(1.0 + 1.0 / n_baseline)
    counts = np.zeros(BAND_STUDIES, dtype=np.int64)
    for size in sizes:
        baseline = rng.normal(size=(BAND_STUDIES, 1)) / math.sqrt(n_baseline)
        changes = rng.normal(size=(BAND_STUDIES, size)) - baseline
        counts += (np.abs(changes) < Z90 * noise_sd).sum(axis=1)
    return counts


def outside(counts: NDArray[np.int64], accepted: CoverageBand) -> int:
    """Count the studies that fall outside a band."""
    return int(((counts < accepted.low) | (counts > accepted.high)).sum())


@pytest.mark.parametrize(
    ("blocks", "shafts", "independent_band_is_wrong"),
    [(6, 2, False), (12, 3, True), (20, 4, True)],
)
def test_a_calibrated_model_fails_the_cluster_band_at_most_nominally(
    blocks: int, shafts: int, independent_band_is_wrong: bool
) -> None:
    sizes = (shafts,) * blocks
    counts = shared_baseline_counts(np.random.default_rng(blocks), sizes, 1.0)
    clustered = band(
        sizes, within_cluster_correlation=shared_baseline_correlation(5, 5)
    )
    independent = band(sizes, within_cluster_correlation=0.0)
    assert clustered.method == SIMULATED_CLUSTER_NULL
    assert at_most(outside(counts, clustered), BAND_STUDIES, 1.0 - CONFIDENCE)
    if independent_band_is_wrong:
        assert not at_most(outside(counts, independent), BAND_STUDIES, 1.0 - CONFIDENCE)
    else:
        # Twelve units are too few for the correlation to move a whole count.
        assert (clustered.low, clustered.high) == (independent.low, independent.high)


def test_unequal_clusters_shaped_like_the_open_data_rung() -> None:
    assert sum(OPEN_DATA_SIZES) == 200
    rho = shared_baseline_correlation(OPEN_DATA_BASELINE, 1)
    assert rho == pytest.approx(1 / 41)
    counts = shared_baseline_counts(
        np.random.default_rng(12), OPEN_DATA_SIZES, OPEN_DATA_BASELINE
    )
    accepted = band(OPEN_DATA_SIZES, within_cluster_correlation=rho)
    assert at_most(outside(counts, accepted), BAND_STUDIES, 1.0 - CONFIDENCE)


def test_simulated_band_is_reproducible_and_ignores_cluster_order() -> None:
    first = band(OPEN_DATA_SIZES, draws=20_000)
    assert first == band(OPEN_DATA_SIZES[::-1], draws=20_000)
    assert first == band(np.array(OPEN_DATA_SIZES), draws=20_000)


def test_a_stricter_confidence_never_narrows_the_band() -> None:
    bands = [band((4,) * 20, confidence=c) for c in (0.8, 0.95, 0.99)]
    assert bands[0].low > bands[1].low > bands[2].low
    assert bands[0].high <= bands[1].high <= bands[2].high


@pytest.mark.parametrize(
    "changes",
    [
        {"cluster_sizes": ()},
        {"cluster_sizes": (2, 0)},
        {"cluster_sizes": (2, -1)},
        {"cluster_sizes": (2, 1.5)},
        {"within_cluster_correlation": -0.01},
        {"within_cluster_correlation": 1.01},
        {"within_cluster_correlation": math.nan},
        {"level": 0.0},
        {"level": 1.0},
        {"confidence": 0.0},
        {"confidence": 1.0},
        {"draws": 0},
        {"draws": minimum_draws(CONFIDENCE) - 1},
        {"seed": -1},
    ],
)
def test_coverage_band_refusals(changes: dict[str, Any]) -> None:
    arguments = {"cluster_sizes": (2, 2), **changes}
    with pytest.raises(ContractError):
        band(arguments.pop("cluster_sizes"), **arguments)


def test_minimum_draws_put_enough_studies_in_each_tail() -> None:
    assert MINIMUM_TAIL_DRAWS == 100
    assert minimum_draws(0.95) == 4_000
    assert minimum_draws(family_wise_confidence(0.95, 5)) == 20_000
    assert band((2, 2), draws=4_000).method == SIMULATED_CLUSTER_NULL
    with pytest.raises(ContractError):
        minimum_draws(1.0)


def test_family_wise_confidence_by_hand() -> None:
    assert family_wise_confidence(0.95, 1) == pytest.approx(0.95)
    assert family_wise_confidence(0.95, 5) == pytest.approx(0.99)
    assert family_wise_confidence(0.95, 8) == pytest.approx(0.99375)


@pytest.mark.parametrize(
    ("confidence", "n_tests"), [(0.0, 5), (1.0, 5), (math.nan, 5), (0.95, 0)]
)
def test_family_wise_confidence_refusals(confidence: float, n_tests: int) -> None:
    with pytest.raises(ContractError):
        family_wise_confidence(confidence, n_tests)


@pytest.mark.parametrize("quantities", [5, 8])
def test_a_correct_model_rarely_fails_any_of_several_bands(quantities: int) -> None:
    sizes = (4,) * 20
    rng = np.random.default_rng(quantities)
    counts = [shared_baseline_counts(rng, sizes, 1.0) for _ in range(quantities)]

    def studies_with_a_failure(confidence: float) -> int:
        accepted = band(sizes, confidence=confidence)
        failed = [(c < accepted.low) | (c > accepted.high) for c in counts]
        return int(np.any(failed, axis=0).sum())

    corrected = studies_with_a_failure(family_wise_confidence(CONFIDENCE, quantities))
    assert at_most(corrected, BAND_STUDIES, 1.0 - CONFIDENCE)
    uncorrected = studies_with_a_failure(CONFIDENCE)
    assert not at_most(uncorrected, BAND_STUDIES, 1.0 - CONFIDENCE)


def test_shared_baseline_correlation_by_hand_and_by_simulation() -> None:
    assert shared_baseline_correlation(10, 10) == 0.5
    assert shared_baseline_correlation(40, 10) == pytest.approx(0.2)
    studies = 200_000
    rng = np.random.default_rng(5)
    baseline = rng.normal(size=studies) / math.sqrt(40)
    changes = rng.normal(size=(2, studies)) / math.sqrt(10) - baseline
    # Fisher's z has standard error 1 / sqrt(n - 3); four of them miss a right
    # value with probability 6e-5.
    found = math.atanh(np.corrcoef(changes)[0, 1])
    assert abs(found - math.atanh(0.2)) < 4.0 / math.sqrt(studies - 3)


@pytest.mark.parametrize("counts", [(0, 5), (5, 0), (1.5, 5)])
def test_shared_baseline_correlation_refusals(counts: tuple[Any, Any]) -> None:
    with pytest.raises(ContractError):
        shared_baseline_correlation(*counts)


def test_sharpness_by_hand() -> None:
    noise = [0.5, 1.0, 2.0]
    exact = [2.0 * Z90 * sd for sd in noise]
    assert interval_sharpness(exact, noise, level=LEVEL) == pytest.approx(1.0)
    # Ratios 1, 2 and 10 have the median 2.
    widths = [exact[0], 2.0 * exact[1], 10.0 * exact[2]]
    assert interval_sharpness(widths, noise, level=LEVEL) == pytest.approx(2.0)
    assert interval_sharpness([0.0], [1.0], level=LEVEL) == 0.0


def test_sharpness_exposes_intervals_that_no_coverage_band_rejects() -> None:
    units = 24
    accepted = band((2,) * 12)
    assert accepted.high == units  # Every unit covered is accepted.
    ratio = interval_sharpness([2e9] * units, [1.0] * units, level=LEVEL)
    assert ratio == pytest.approx(1e9 / Z90)


@pytest.mark.parametrize(
    ("widths", "noise", "level"),
    [
        ([], [], 0.9),
        ([1.0], [1.0, 1.0], 0.9),
        ([-1.0], [1.0], 0.9),
        ([math.inf], [1.0], 0.9),
        ([math.nan], [1.0], 0.9),
        ([1.0], [0.0], 0.9),
        ([1.0], [-1.0], 0.9),
        ([1.0], [math.nan], 0.9),
        ([1.0], [1.0], 0.0),
        ([1.0], [1.0], 1.0),
        ([1e308], [1e-308], 0.9),
    ],
)
def test_sharpness_refusals(
    widths: list[float], noise: list[float], level: float
) -> None:
    with pytest.raises(ContractError):
        interval_sharpness(widths, noise, level=level)
