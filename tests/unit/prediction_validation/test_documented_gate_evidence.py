"""The gate statistics that manual chapter 71 quotes, recomputed (#17175).

Every number of the chapter's "Error rates of the gates" passage is written here
once and recomputed from fixed seeds. A simulated rate has to lie within its
Monte-Carlo error of the printed value, allowing also for the rounding of the
print. Run with::

    python3 -m pytest tests/unit/prediction_validation/test_documented_gate_evidence.py \
        -m slow
"""

from __future__ import annotations

import logging
import math
from functools import cache

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.stats import binom, norm, t

from src.shared.python.prediction_validation.gate_statistics import (
    coverage_band,
    family_wise_confidence,
)
from tests.unit.prediction_validation import test_gate_statistics as gates

pytestmark = [pytest.mark.unit, pytest.mark.slow]

logger = logging.getLogger(__name__)

#: Simulated studies behind every simulated rate in the chapter.
STUDIES = 1_000_000
_CHUNK = 100_000
_SEED = (17175, 71)
#: Two-sided tail of the Monte-Carlo tolerance: a right value fails this rarely.
_TEST_TAIL = 1e-4

#: Exact for normal cluster means, so it has no rounding.
NEAR_NORMAL_RATE = 0.025
#: Chapter table, row of unequal misses, by number of clusters.
UNEQUAL_MISS_RATES = {6: 0.074, 12: 0.073, 30: 0.059}
UNEQUAL_MISS_ROUNDING = 0.0005
#: Chapter text: studies passed by the gross-miss model, by number of clusters.
GROSS_MISS_RATES = {6: 0.335, 30: 0.093}
GROSS_MISS_ROUNDING = 0.0005
#: Share of clusters that the model misses grossly, and by how much: its
#: expected squared error then equals that of predicting no change.
GROSS_MISS_SHARE = 0.1
GROSS_MISS_SIZE = math.sqrt(10.0)
#: Fewest independent units at which a coverage band rejects "all covered", by
#: number of scored quantities that share the 95 percent.
REJECTING_UNITS = {1: 36, 5: 51, 8: 55}


def gross_miss_null(
    rng: np.random.Generator, studies: int, clusters: int
) -> NDArray[np.float64]:
    """True change 1; the model is exact, or grossly wrong for a whole cluster.

    The differences have expectation ``1 - GROSS_MISS_SHARE * 10 = 0``: on
    average the model is no better than predicting no change.
    """
    size = (studies, clusters, gates.UNITS_PER_CLUSTER)
    noise = 0.35 * (rng.normal(size=size) - rng.normal(size=(*size[:2], 1)))
    missed = rng.random((*size[:2], 1)) < GROSS_MISS_SHARE
    error = np.where(missed, GROSS_MISS_SIZE, 0.0)
    return (1.0 + noise) ** 2 - (error + noise) ** 2


def _passing(values: NDArray[np.float64]) -> int:
    """Count studies whose lower t limit on the cluster means is above zero."""
    means = values.mean(axis=2)
    clusters = means.shape[1]
    quantile = t.isf((1.0 - gates.CONFIDENCE) / 2.0, clusters - 1)
    half = quantile * means.std(axis=1, ddof=1) / math.sqrt(clusters)
    return int((means.mean(axis=1) - half > 0.0).sum())


@cache
def simulated_rate(scenario: gates.Scenario, clusters: int) -> float:
    """Return the share of ``STUDIES`` studies that pass the baseline test."""
    rng = np.random.default_rng([*_SEED, clusters])
    count = sum(
        _passing(scenario(rng, _CHUNK, clusters)) for _ in range(STUDIES // _CHUNK)
    )
    logger.info("%s, %d clusters: %.4f", scenario.__name__, clusters, count / STUDIES)
    return count / STUDIES


def _tolerance(rate: float) -> float:
    return float(norm.isf(_TEST_TAIL / 2.0)) * math.sqrt(rate * (1 - rate) / STUDIES)


@pytest.mark.parametrize("clusters", [6, 12, 30])
@pytest.mark.parametrize(
    "scenario", [gates.paired_null, gates.gaussian_null, gates.skewed_null]
)
def test_the_fast_rule_is_the_gate_rule(
    scenario: gates.Scenario, clusters: int
) -> None:
    """On the same draws it counts what ``cluster_mean_interval`` counts."""
    rng = np.random.default_rng([17175, clusters])
    fast = _passing(scenario(rng, gates.STUDIES, clusters))
    assert fast == gates.passes(scenario, clusters)


@pytest.mark.parametrize("clusters", [6, 12, 30])
@pytest.mark.parametrize("scenario", [gates.paired_null, gates.gaussian_null])
def test_near_normal_cluster_means_pass_at_the_exact_rate(
    scenario: gates.Scenario, clusters: int
) -> None:
    rate = simulated_rate(scenario, clusters)
    assert abs(rate - NEAR_NORMAL_RATE) <= _tolerance(NEAR_NORMAL_RATE)


@pytest.mark.parametrize("clusters", sorted(UNEQUAL_MISS_RATES))
def test_unequal_misses_pass_at_the_documented_rate(clusters: int) -> None:
    documented = UNEQUAL_MISS_RATES[clusters]
    allowed = _tolerance(documented) + UNEQUAL_MISS_ROUNDING
    assert abs(simulated_rate(gates.skewed_null, clusters) - documented) <= allowed


@pytest.mark.parametrize("clusters", sorted(GROSS_MISS_RATES))
def test_gross_misses_pass_at_the_documented_rate(clusters: int) -> None:
    documented = GROSS_MISS_RATES[clusters]
    allowed = _tolerance(documented) + GROSS_MISS_ROUNDING
    assert abs(simulated_rate(gross_miss_null, clusters) - documented) <= allowed


@pytest.mark.parametrize("quantities", sorted(REJECTING_UNITS))
def test_coverage_band_cannot_reject_wide_intervals_below_these_counts(
    quantities: int,
) -> None:
    """Exact, not simulated: the upper limit of a binomial band is the count."""
    confidence = family_wise_confidence(gates.CONFIDENCE, quantities)
    first = REJECTING_UNITS[quantities]
    for units in range(1, 121):
        band = coverage_band(
            (1,) * units,
            level=gates.LEVEL,
            confidence=confidence,
            within_cluster_correlation=0.0,
            draws=1,
            seed=0,
        )
        assert (band.high == units) is (units < first), units
        assert band.high == binom.ppf((1 + confidence) / 2, units, gates.LEVEL)
