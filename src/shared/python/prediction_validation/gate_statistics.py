"""Statistics behind the scorecard gates (epic #17175, MPL-10).

The gates judge few clusters whose units share errors, so each method here is
chosen for its error rate at that size, and the tests prove those rates by
simulation:

- the gate against a baseline needs an interval that is honest with few
  clusters (:func:`cluster_mean_interval`);
- the coverage gate needs an acceptance band that knows units of one cluster
  err together (:func:`coverage_band`, :func:`shared_baseline_correlation`);
- several quantities judged at once need a stricter level each
  (:func:`family_wise_confidence`);
- a coverage band cannot reject intervals that are far too wide while the
  number of units is small, so their width is measured directly
  (:func:`interval_sharpness`);
- an interval built from an estimated noise needs a Student t quantile
  (:func:`student_t_width_factor`, :func:`student_t_variates`).

Nothing here chooses a threshold; every level is an argument.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Final

import numpy as np
from numpy.typing import NDArray

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.vocabulary import (
    require_count,
    require_finite,
    require_text,
)

__all__ = [
    "EXACT_BINOMIAL",
    "MINIMUM_TAIL_DRAWS",
    "SIMULATED_CLUSTER_NULL",
    "ClusterMeanInterval",
    "CoverageBand",
    "cluster_mean_interval",
    "coverage_band",
    "family_wise_confidence",
    "interval_sharpness",
    "minimum_draws",
    "shared_baseline_correlation",
    "student_t_variates",
    "student_t_width_factor",
]

#: ``CoverageBand.method`` for independent units.
EXACT_BINOMIAL: Final = "exact_binomial"
#: ``CoverageBand.method`` for units that share an error within a cluster.
SIMULATED_CLUSTER_NULL: Final = "simulated_cluster_null"
#: Simulated studies expected in each tail outside a band. One hundred bound the
#: relative standard error of the simulated tail probability by 10 percent.
MINIMUM_TAIL_DRAWS: Final = 100


@dataclass(frozen=True)
class ClusterMeanInterval:
    """Mean of cluster means with its two-sided Student t interval.

    Attributes:
        estimate: Mean of the per-cluster means; clusters weigh equally.
        low: Lower bound.
        high: Upper bound.
        n_clusters: Number of clusters.
        degrees_of_freedom: ``n_clusters - 1``.
    """

    estimate: float
    low: float
    high: float
    n_clusters: int
    degrees_of_freedom: int


@dataclass(frozen=True)
class CoverageBand:
    """Inclusive acceptance band for the number of covered units.

    Attributes:
        low: Smallest accepted count.
        high: Largest accepted count.
        n_units: Number of units.
        method: :data:`EXACT_BINOMIAL` or :data:`SIMULATED_CLUSTER_NULL`.
    """

    low: int
    high: int
    n_units: int
    method: str


def _open_unit(value: object, name: str) -> float:
    number = require_finite(value, name)
    if not 0.0 < number < 1.0:
        raise ContractError(f"{name} must lie in (0, 1), got {number}")
    return number


def _tail(confidence: float) -> float:
    """Return the probability allowed on each side of an equal-tailed interval."""
    return (1.0 - confidence) / 2.0


def _normal_quantile(level: float) -> float:
    """Return ``z`` such that a standard normal lies in ``(-z, z)`` at ``level``."""
    return -statistics.NormalDist().inv_cdf(_tail(level))


def student_t_width_factor(level: float, degrees_of_freedom: int) -> float:
    """Return the factor that widens a normal interval for an estimated noise.

    ``z * sd`` covers a normal error at ``level`` only if ``sd`` is known. With an
    independent estimate of ``sd`` on ``degrees_of_freedom``, the half width
    ``factor * z * sd`` does so exactly; the factor is the Student t quantile over
    the normal one.

    It applies to an interval that is measurement noise alone. Where parameter
    uncertainty adds to the noise, use :func:`student_t_variates` for the noise
    draws instead.

    Raises:
        ContractError: On a level outside ``(0, 1)`` or fewer than one degree of
            freedom.
    """
    quantile = _normal_quantile(_open_unit(level, "level"))
    return float(student_t_variates(np.array([quantile]), degrees_of_freedom)[0]) / (
        quantile
    )


def student_t_variates(
    normal_variates: NDArray[np.float64], degrees_of_freedom: int
) -> NDArray[np.float64]:
    """Return Student t variates at the same quantiles as standard normal ones.

    Multiplied by a noise estimated on ``degrees_of_freedom``, they describe the
    error of a new measured change. The map is monotone and needs no further
    random numbers, so the normal draws and their seed can stay as they are.

    Args:
        normal_variates: Standard normal draws of any shape; not changed.
        degrees_of_freedom: Degrees of freedom behind the noise estimate.

    Raises:
        ContractError: On a non-finite draw, a draw too far out to have a finite
            counterpart, or fewer than one degree of freedom.
    """
    freedom = require_count(degrees_of_freedom, "degrees_of_freedom", 1)
    # Imported on use: importing this package must not load SciPy.
    from scipy.stats import norm, t

    draws = np.asarray(normal_variates, dtype=np.float64)
    # The upper tail on both sides: a lower one close to 1 would lose digits.
    variates = np.copysign(t.isf(norm.sf(np.abs(draws)), freedom), draws)
    if not np.isfinite(variates).all():
        raise ContractError("normal variates and their Student t must be finite")
    return np.asarray(variates, dtype=np.float64)


def cluster_mean_interval(
    values: Sequence[float] | NDArray[np.float64],
    cluster_ids: Sequence[str],
    *,
    confidence: float,
) -> ClusterMeanInterval:
    """Return the equal-weighted mean of cluster means with a t interval.

    The estimand is the mean over clusters of each cluster's own mean. It weighs
    clusters equally, not units: a subject with 30 units counts as much as one
    with 3, so the estimate differs from the plain mean of ``values`` whenever
    cluster sizes differ. Units of a cluster may depend on each other in any
    way; only the clusters must be independent.

    The interval is ``mean +/- t * s / sqrt(k)`` with the standard deviation
    ``s`` of the ``k`` cluster means and the Student t quantile for ``k - 1``
    degrees of freedom. It is exact when the cluster means are independent draws
    from one normal distribution. That holds for squared-error differences
    ``y**2 - (p - y)**2 = p * (2 * y - p)`` when the prediction ``p`` is the same
    in every cluster and the measured change ``y`` is normal, as for one golfer
    scored over blocks. Symmetric heavy tails make the interval conservative.

    Known limit: when ``p`` misses by a different amount in every cluster, the
    differences are skewed towards large losses, and ``low > 0`` occurs more
    often than nominal under the null. The tests record about 7 percent instead
    of 2.5 at 6 clusters for one such case; more clusters cure it only slowly.

    Args:
        values: One finite value per unit.
        cluster_ids: Cluster of each unit; at least two distinct clusters.
        confidence: Two-sided confidence level in ``(0, 1)``.

    Returns:
        The interval; it has zero width when all cluster means are equal.

    Raises:
        ContractError: On fewer than two clusters, unequal lengths, a non-finite
            value, or a confidence outside ``(0, 1)``.
    """
    level = _open_unit(confidence, "confidence")
    if len(values) != len(cluster_ids):
        raise ContractError(
            f"{len(values)} values do not match {len(cluster_ids)} cluster ids"
        )
    clusters: dict[str, list[float]] = {}
    for value, name in zip(values, cluster_ids, strict=True):
        members = clusters.setdefault(require_text(name, "cluster_id"), [])
        members.append(require_finite(value, "value"))
    count = len(clusters)
    if count < 2:
        raise ContractError(f"a cluster interval needs two clusters, got {count}")
    # Imported on use: importing this package must not load SciPy.
    from scipy.stats import t

    # Exact rational arithmetic: equal clusters give a spread of exactly zero,
    # and the order of the units cannot change the result.
    means = [statistics.mean(members) for members in clusters.values()]
    estimate = statistics.mean(means)
    try:
        standard_error = statistics.stdev(means) / math.sqrt(count)
    except OverflowError as exc:
        raise ContractError("the spread of the cluster means overflows") from exc
    half_width = float(t.isf(_tail(level), count - 1)) * standard_error
    return ClusterMeanInterval(
        estimate=estimate,
        low=require_finite(estimate - half_width, "low"),
        high=require_finite(estimate + half_width, "high"),
        n_clusters=count,
        degrees_of_freedom=count - 1,
    )


def family_wise_confidence(confidence: float, n_tests: int) -> float:
    """Return the Bonferroni confidence of each of ``n_tests`` tests.

    With ``1 - (1 - confidence) / n_tests`` per test, all tests together reject a
    correct model with probability at most ``1 - confidence``, however the tests
    depend on each other.

    Raises:
        ContractError: On a confidence outside ``(0, 1)`` or ``n_tests`` below 1.
    """
    level = _open_unit(confidence, "confidence")
    return 1.0 - (1.0 - level) / require_count(n_tests, "n_tests", 1)


def shared_baseline_correlation(n_baseline: int, n_intervention: int) -> float:
    """Return the error correlation of two changes measured from one baseline.

    Let ``A`` be the mean of ``n_baseline`` baseline shots and ``B1`` and ``B2``
    the means of ``n_intervention`` shots under two interventions, all shots
    independent with variance ``s**2``. The measured changes are ``B1 - A`` and
    ``B2 - A``. Only ``A`` occurs in both, so::

        cov(B1 - A, B2 - A) = var(A)         = s**2 / n_baseline
        var(B1 - A) = var(B2 - A)            = s**2 (1/n_baseline + 1/n_intervention)
        correlation = (1/n_baseline) / (1/n_baseline + 1/n_intervention)
                    = n_intervention / (n_baseline + n_intervention)

    ``n_baseline`` counts the shots whose mean is subtracted in the measured
    change, not the shots a model was calibrated on when those differ. A model
    error that units of a cluster share comes on top of this correlation.

    Raises:
        ContractError: If a count is below 1.
    """
    baseline = require_count(n_baseline, "n_baseline", 1)
    intervention = require_count(n_intervention, "n_intervention", 1)
    return intervention / (baseline + intervention)


def minimum_draws(confidence: float) -> int:
    """Return the fewest draws that resolve the tails of a simulated band.

    Each tail holds ``(1 - confidence) / 2`` of the simulated studies, and
    :data:`MINIMUM_TAIL_DRAWS` of them must be expected there.
    """
    tail = _tail(_open_unit(confidence, "confidence"))
    # Rounding first stops 100 / 0.025 from becoming 4001 through float error.
    return math.ceil(round(MINIMUM_TAIL_DRAWS / tail, 6))


def coverage_band(
    cluster_sizes: Sequence[int],
    *,
    level: float,
    confidence: float,
    within_cluster_correlation: float,
    draws: int,
    seed: int,
) -> CoverageBand:
    """Return the central acceptance band for the number of covered units.

    A unit is covered when its predictive interval contains the measured value.
    The band describes a perfectly calibrated model: each tail outside it has
    probability at most ``(1 - confidence) / 2``.

    With correlation 0, or one unit per cluster, the count is binomial and the
    band is exact. Otherwise the count is simulated ``draws`` times from an
    assumed model of the standardised errors::

        error = sqrt(rho) * u_cluster + sqrt(1 - rho) * e_unit

    with independent standard normal ``u_cluster`` and ``e_unit``, and a unit is
    covered when ``abs(error)`` is below the two-sided normal quantile for
    ``level``. ``u_cluster`` represents what all units of a cluster share, such
    as the mean of the baseline shots each change is measured from; ``rho`` is
    then :func:`shared_baseline_correlation`. That the shared part is Gaussian,
    equally strong for every pair of units, and absent between clusters is an
    assumption, not something this function can check. The simulated share of
    studies inside the band is at least ``confidence``.

    Args:
        cluster_sizes: Units per cluster, in any order.
        level: Nominal coverage of each predictive interval.
        confidence: Probability of the band under a calibrated model.
        within_cluster_correlation: ``rho``, in ``[0, 1]``.
        draws: Simulated studies, at least :func:`minimum_draws`. Unused by the
            exact band.
        seed: Seed of the simulation. Unused by the exact band.

    Raises:
        ContractError: On empty or non-positive sizes, a level or confidence
            outside ``(0, 1)``, a correlation outside ``[0, 1]``, or too few
            draws for a band that must be simulated.
    """
    # Sorted, so that the same design in another order uses the same draws.
    sizes = sorted(require_count(size, "cluster size", 1) for size in cluster_sizes)
    if not sizes:
        raise ContractError("a coverage band needs at least one cluster")
    nominal = _open_unit(level, "level")
    tail = _tail(_open_unit(confidence, "confidence"))
    rho = require_finite(within_cluster_correlation, "within_cluster_correlation")
    if not 0.0 <= rho <= 1.0:
        raise ContractError(f"within_cluster_correlation must lie in [0, 1]: {rho}")
    n_draws = require_count(draws, "draws", 1)
    entropy = require_count(seed, "seed", 0)
    n_units = sum(sizes)
    if rho == 0.0 or sizes[-1] == 1:
        # Imported on use: importing this package must not load SciPy.
        from scipy.stats import binom

        low, high = (int(binom.ppf(q, n_units, nominal)) for q in (tail, 1.0 - tail))
        return CoverageBand(low, high, n_units, EXACT_BINOMIAL)
    if n_draws < minimum_draws(confidence):
        raise ContractError(
            f"{n_draws} draws cannot resolve a tail of {tail:g}; at least "
            f"{minimum_draws(confidence)} are needed"
        )
    cumulative = _simulated_distribution(
        tuple(sizes), _normal_quantile(nominal), rho, n_draws, entropy
    )
    low, high = (int(np.searchsorted(cumulative, q)) for q in (tail, 1.0 - tail))
    return CoverageBand(low, high, n_units, SIMULATED_CLUSTER_NULL)


# Every scored quantity of a study usually has the same design and settings.
@lru_cache(maxsize=32)
def _simulated_distribution(
    sizes: tuple[int, ...], quantile: float, rho: float, draws: int, seed: int
) -> NDArray[np.float64]:
    """Return the cumulative distribution of the covered count, from 0 units up.

    It is simulated from ``draws`` studies with a perfectly calibrated model.
    """
    rng = np.random.default_rng(seed)
    counts = np.zeros(draws, dtype=np.int64)
    # One cluster at a time keeps memory at the largest cluster, not the study.
    for size in sizes:
        shared = math.sqrt(rho) * rng.standard_normal((draws, 1))
        errors = shared + math.sqrt(1.0 - rho) * rng.standard_normal((draws, size))
        counts += np.count_nonzero(np.abs(errors) < quantile, axis=1)
    cumulative = np.cumsum(np.bincount(counts, minlength=sum(sizes) + 1)) / draws
    cumulative.setflags(write=False)
    return cumulative


def interval_sharpness(
    widths: Sequence[float] | NDArray[np.float64],
    noise_sds: Sequence[float] | NDArray[np.float64],
    *,
    level: float,
) -> float:
    """Return how wide the intervals are compared with measurement noise alone.

    The result is the median over units of ``width / (2 * z * noise_sd)`` with
    the two-sided normal quantile ``z`` for ``level``. One means exactly as wide
    as the noise of the measured change requires; two means twice as wide. As a
    median it ignores up to half of the units, so it describes the typical
    interval and does not bound the widest.

    Args:
        widths: Width ``high - low`` of each predictive interval.
        noise_sds: Standard deviation of each measured change.
        level: Nominal level of the predictive intervals.

    Raises:
        ContractError: On empty input, unequal lengths, a negative or non-finite
            width, a noise that is not positive, or a level outside ``(0, 1)``.
    """
    quantile = _normal_quantile(_open_unit(level, "level"))
    if len(widths) != len(noise_sds):
        raise ContractError(
            f"{len(widths)} widths do not match {len(noise_sds)} noise values"
        )
    if len(widths) == 0:
        raise ContractError("interval sharpness needs at least one unit")
    ratios = []
    for width, noise_sd in zip(widths, noise_sds, strict=True):
        wide = require_finite(width, "width")
        noise = require_finite(noise_sd, "noise_sd")
        if wide < 0.0 or noise <= 0.0:
            raise ContractError(
                f"width must not be negative and noise_sd must be positive, got "
                f"{wide} and {noise}"
            )
        ratios.append(wide / (2.0 * quantile * noise))
    return require_finite(statistics.median(ratios), "interval sharpness")
