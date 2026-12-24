"""Vectorised simulation of the paired-study gates, for the evidence tests.

Design: 12 blocks with two held-out shafts, ten shots per visit, seven scored
quantities. Changes are in units of the true standard deviation of a measured
change, so ``d`` is a true change in noise SDs. All numbers are generated.

``test_documented_magnitude_and_noise_evidence.py`` checks that :func:`judge`
decides every gate as the scoring functions do.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from functools import cache
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from scipy import integrate
from scipy.stats import chi2, norm, t

from src.shared.python.prediction_validation.baselines import (
    DOUBLED_PREDICTION,
    NO_CHANGE,
)
from src.shared.python.prediction_validation.gate_statistics import (
    coverage_band,
    family_wise_confidence,
    student_t_width_factor,
)

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
Gates = dict[str, BoolArray]

#: Studies per recomputed rate, and behind every documented number.
STUDIES: Final = 200_000
REFERENCE_STUDIES: Final = 1_000_000
_CHUNK: Final = 50_000
SEED: Final = 17175

# The proposed registration.
QUANTITIES: Final = (
    "club_speed",
    "ball_speed",
    "launch_angle",
    "back_spin",
    "carry_distance",
    "face_angle",
    "launch_direction",
)
BLOCKS: Final = 12
SHAFTS: Final = 2
SHOTS: Final = 10
REPEAT_BLOCKS: Final = 12
#: Shots per block behind the older between-block estimate.
REPEAT_SHOTS: Final = 12
LEVEL: Final = 0.9
CONFIDENCE: Final = 0.95
MULTIPLIER: Final = 2.0
MAX_WIDTH_RATIO: Final = 3.0
CORRELATION: Final = 0.5
BAND_DRAWS: Final = 200_000
BAND_SEED: Final = 20261223

BONFERRONI: Final = family_wise_confidence(CONFIDENCE, len(QUANTITIES))
Z: Final = float(norm.isf((1.0 - LEVEL) / 2.0))
#: Standard deviation of a block's mean change and of the study's mean change.
_BLOCK_SD: Final = math.sqrt((1.0 + CORRELATION) / 2.0)
_MEAN_SD: Final = _BLOCK_SD / math.sqrt(BLOCKS)

#: Two-sided tail of the Monte-Carlo tolerance.
_TEST_TAIL: Final = 1e-4
#: Rates are printed in tenths of a percent.
ROUNDING: Final = 0.0005


@dataclass(frozen=True)
class Noise:
    """How a study knows the noise of a measured change (true value one).

    Attributes:
        null_changes: Null changes behind the estimate; 0 selects the older rule
            on block means.
        student: Whether intervals use the Student t factor.
        drift: Standard deviation of an offset common to a block, in shot SDs.
    """

    null_changes: int = REPEAT_BLOCKS
    student: bool = True
    drift: float = 0.0

    def estimates(self, rng: np.random.Generator, studies: int) -> FloatArray:
        """Return the estimated over the true noise of each study."""
        if self.null_changes:
            # An offset common to a block is not in its null change.
            changes = rng.normal(size=(studies, self.null_changes))
            return np.asarray(np.sqrt((changes**2).mean(axis=1)))
        between_df, within_df = REPEAT_BLOCKS - 1, REPEAT_BLOCKS * (REPEAT_SHOTS - 1)
        inflation = 1.0 + REPEAT_SHOTS * self.drift**2
        between = inflation * rng.chisquare(between_df, studies)
        return older_rule(between, rng.chisquare(within_df, studies))

    @property
    def width_factor(self) -> float:
        """Half width of a pure-noise interval over the estimated noise."""
        factor = student_t_width_factor(LEVEL, self.null_changes) if self.student else 1
        return Z * factor


#: The unsigned draft today, and the proposal.
TODAY: Final = Noise(null_changes=0, student=False)
PROPOSED: Final = Noise()


def older_rule(between: FloatArray, within: FloatArray) -> FloatArray:
    """Return ``repeat_block_repeatability`` from its two sums of squares."""
    between_df, within_df = REPEAT_BLOCKS - 1, REPEAT_BLOCKS * (REPEAT_SHOTS - 1)
    pooled = (between + within) / (between_df + within_df)
    alone = between / between_df
    return np.asarray(np.sqrt(np.where(alone < within / within_df, pooled, alone)))


@cache
def band(quantities: int = len(QUANTITIES)) -> tuple[int, int]:
    """Return the coverage band of one of ``quantities`` registered quantities."""
    found = coverage_band(
        (SHAFTS,) * BLOCKS,
        level=LEVEL,
        confidence=family_wise_confidence(CONFIDENCE, quantities),
        within_cluster_correlation=CORRELATION,
        draws=BAND_DRAWS,
        seed=BAND_SEED,
    )
    return found.low, found.high


def measure(rng: np.random.Generator, studies: int, truth: Any) -> FloatArray:
    """Return measured changes; units of a block share its reference shots."""
    size = (studies, BLOCKS, SHAFTS)
    own, shared = rng.normal(size=size), rng.normal(size=(*size[:2], 1))
    return np.asarray(truth + (own - shared) / math.sqrt(2.0))


def lower_limits(reduction: FloatArray, confidence: float) -> FloatArray:
    """Return the lower limit of the t interval over blocks, one per study."""
    means = reduction.mean(axis=2)
    quantile = t.isf((1.0 - confidence) / 2.0, BLOCKS - 1)
    half = quantile * means.std(axis=1, ddof=1) / math.sqrt(BLOCKS)
    return np.asarray(means.mean(axis=1) - half)


def judge(
    measured: FloatArray,
    predicted: Any,
    noise_sd: FloatArray,
    half_width: FloatArray,
    confidence: float,
) -> Gates:
    """Apply every gate to each study, in units of the true noise."""
    predicted = np.broadcast_to(predicted, measured.shape)
    error = predicted - measured
    covered = (np.abs(error) <= half_width[:, None, None]).sum(axis=(1, 2))
    low, high = band()
    gates = {
        "accuracy": np.sqrt((error**2).mean(axis=(1, 2))) <= MULTIPLIER * noise_sd,
        "coverage": (covered >= low) & (covered <= high),
        "sharpness": half_width / (Z * noise_sd) <= MAX_WIDTH_RATIO,
        NO_CHANGE: lower_limits(measured**2 - error**2, confidence) > 0.0,
        DOUBLED_PREDICTION: lower_limits(
            (2.0 * predicted - measured) ** 2 - error**2, confidence
        )
        > 0.0,
    }
    older = [value for name, value in gates.items() if name != DOUBLED_PREDICTION]
    gates["without_doubled"] = np.logical_and.reduce(older)
    gates["all"] = gates["without_doubled"] & gates[DOUBLED_PREDICTION]
    return gates


@dataclass(frozen=True)
class Model:
    """Truth and prediction of one scenario, in noise SDs.

    Attributes:
        truth: True change on both shafts, or one value per shaft.
        fraction: Predicted share of the true change.
        spread: Standard deviation that a prediction varies by between blocks.
        unit_spread: The same between units.
        shift: Added to every prediction.
        width: Interval width over the right one.
    """

    truth: float | tuple[float, float]
    fraction: float = 1.0
    spread: float = 0.0
    unit_spread: float = 0.0
    shift: float | tuple[float, float] = 0.0
    width: float = 1.0

    def predict(self, rng: np.random.Generator, studies: int) -> FloatArray:
        """Return the predicted changes."""
        predicted = np.asarray(self.truth) * self.fraction + np.asarray(self.shift)
        if self.spread:
            predicted = predicted + self.spread * rng.normal(size=(studies, BLOCKS, 1))
        if self.unit_spread:
            predicted = predicted + self.unit_spread * rng.normal(
                size=(studies, BLOCKS, SHAFTS)
            )
        return np.asarray(predicted)


def rates(
    model: Model,
    noise: Noise = PROPOSED,
    confidence: float = BONFERRONI,
    *,
    studies: int = STUDIES,
    seed: int = SEED,
) -> dict[str, float]:
    """Return the share of simulated studies that pass each gate."""
    rng = np.random.default_rng([seed, 71])
    counts: dict[str, int] = {}
    for _ in range(studies // _CHUNK):
        measured = measure(rng, _CHUNK, np.asarray(model.truth))
        predicted = model.predict(rng, _CHUNK)
        sd = noise.estimates(rng, _CHUNK)
        half = model.width * noise.width_factor * sd
        for name, passed in judge(measured, predicted, sd, half, confidence).items():
            counts[name] = counts.get(name, 0) + int(passed.sum())
    return {name: count / studies for name, count in counts.items()}


def exact_magnitude_power(d: float, fraction: float, confidence: float) -> float:
    """Return the exact chance that both magnitude comparisons pass.

    For a constant prediction ``p`` they pass exactly when the ``t`` interval of
    the mean measured change lies inside ``(0.5 p, 1.5 p)``. The mean is normal
    and its estimated error independent of it.
    """
    freedom = BLOCKS - 1
    quantile = t.isf((1.0 - confidence) / 2.0, freedom)
    prediction = fraction * d

    def given(variance: float) -> float:
        half = quantile * _MEAN_SD * math.sqrt(variance / freedom)
        low = norm.cdf((0.5 * prediction + half - d) / _MEAN_SD)
        high = norm.cdf((1.5 * prediction - half - d) / _MEAN_SD)
        return float(max(high - low, 0.0) * chi2.pdf(variance, freedom))

    limit = freedom * (0.5 * prediction / (quantile * _MEAN_SD)) ** 2
    end = min(limit, float(chi2.isf(1e-12, freedom)))
    return float(integrate.quad(given, 0.0, end, limit=200)[0])


def rate_tolerance(rate: float, *, documented: bool = True) -> float:
    """Return the allowed distance of a recomputed from a documented rate.

    With ``documented`` false the rate is a theoretical one without own error.
    """
    # One study at least, so that a documented 0 does not demand exactly 0.
    spread = max(rate * (1.0 - rate), 1.0 / STUDIES)
    runs = 1.0 / STUDIES + (1.0 / REFERENCE_STUDIES if documented else 0.0)
    error = float(norm.isf(_TEST_TAIL / 2.0)) * math.sqrt(spread * runs)
    return error + (ROUNDING if documented else 0.0)


def check_rate(found: float, percent: float, what: object) -> None:
    logger.info("%s: %.2f %% (documented %.1f %%)", what, 100 * found, percent)
    assert abs(found - percent / 100) <= rate_tolerance(percent / 100), what


def gates_on_noise(
    rng: np.random.Generator,
    sd: FloatArray,
    degrees: int,
    offset: float,
    quantities: int = len(QUANTITIES),
) -> BoolArray:
    """Return which studies pass the two gates that depend on the noise estimate.

    Args:
        rng: Source of the measured changes.
        sd: Estimated over true noise of each study.
        degrees: Degrees of freedom of the estimate.
        offset: Error of the model on both shafts, in noise SDs.
        quantities: Registered quantities, which share the error of the coverage gate.
    """
    half = Z * student_t_width_factor(LEVEL, degrees) * sd
    error = np.abs(measure(rng, len(sd), offset))
    covered = (error <= half[:, None, None]).sum(axis=(1, 2))
    low, high = band(quantities)
    accurate = np.sqrt((error**2).mean(axis=(1, 2))) <= MULTIPLIER * sd
    return np.asarray(accurate & (covered >= low) & (covered <= high))


def accuracy_and_coverage(
    rng: np.random.Generator, squares: FloatArray, offset: float, quantities: int
) -> float:
    """Return the pass rate of these two gates.

    ``squares`` are the squared null changes behind each study's estimate.
    """
    sd = np.sqrt(squares.mean(axis=1))
    degrees = squares.shape[1]
    return float(gates_on_noise(rng, sd, degrees, offset, quantities).mean())
