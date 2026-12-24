"""Error rates and power of the magnitude and noise gates, recomputed (#17175).

The study protocol and manual chapter 71 quote these numbers; each is written
here once. They come from :data:`REFERENCE_STUDIES` simulated studies per entry.
The tests recompute them from other seeds with :data:`STUDIES` studies and allow
the Monte-Carlo error of both runs plus the rounding of the print. Where theory
gives a rate exactly, the simulation is compared with the theory instead.

The simulation in ``gate_simulation_fixtures.py`` is vectorised. On the same
generated studies it makes the same decision as ``compute_metrics`` and ``compare_with_baseline``, gate by gate, which
:func:`test_the_fast_rules_are_the_scoring_rules` checks.

A true change ``d`` is in standard deviations of a measured change (noise SDs).
Both shafts have the same true change unless stated. The kinematic regression is given no information, so it
equals ``no_change`` and does not lower any rate; a real one can. Run with::

    python3 -m pytest \
        tests/unit/prediction_validation/test_documented_magnitude_and_noise_evidence.py \
        -m slow
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import replace
from functools import cache
from typing import Any, Final

import numpy as np
import pytest
from scipy.stats import chi2, norm, t

from src.shared.python.prediction_validation.baselines import (
    DOUBLED_PREDICTION,
    NO_CHANGE,
)
from src.shared.python.prediction_validation.gate_statistics import (
    student_t_width_factor,
)
from src.shared.python.prediction_validation.protocol import ScoringProtocol
from src.shared.python.prediction_validation.repeat_blocks import (
    NullChange,
    null_change_repeatability,
    repeat_block_repeatability,
)
from src.shared.python.prediction_validation.scoring import (
    ScoredUnit,
    compare_with_baseline,
    compute_metrics,
)
from tests.unit.prediction_validation import scoring_fixtures as fixtures
from tests.unit.prediction_validation import test_repeat_blocks as repeat_tests
from tests.unit.prediction_validation.gate_simulation_fixtures import (
    BAND_DRAWS,
    BAND_SEED,
    BLOCKS,
    BONFERRONI,
    CONFIDENCE,
    CORRELATION,
    LEVEL,
    MAX_WIDTH_RATIO,
    MULTIPLIER,
    PROPOSED,
    QUANTITIES,
    REFERENCE_STUDIES,
    REPEAT_BLOCKS,
    REPEAT_SHOTS,
    SEED,
    SHAFTS,
    SHOTS,
    STUDIES,
    TODAY,
    FloatArray,
    Model,
    Noise,
    Z,
    band,
    exact_magnitude_power,
    judge,
    lower_limits,
    measure,
    older_rule,
    rates,
)

pytestmark = [pytest.mark.unit, pytest.mark.slow]

logger = logging.getLogger(__name__)

#: Two-sided tail of the Monte-Carlo tolerance.
_TEST_TAIL: Final = 1e-4
#: Rates are printed in tenths of a percent.
_ROUNDING: Final = 0.0005

# --- Documented numbers, in percent unless stated ---------------------------

#: True changes (columns) and predicted fractions (rows) of the pass-rate tables.
CHANGES: Final = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
FRACTIONS: Final = (0.01, 0.1, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
Row = tuple[float, ...]
#: Noise as the draft has it today: ``(before, after)`` adding the comparison with
#: the doubled prediction. By confidence of one test, then predicted fraction.
DRAFT_NOISE_GRID: Final[Mapping[float, Mapping[float, tuple[Row, Row]]]] = {
    BONFERRONI: {
        0.01: (
            (15.3, 60.9, 36.9, 6.1, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ),
        0.1: (
            (13.7, 60.5, 50.7, 13.1, 0.1, 0.0, 0.0),
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ),
        0.5: (
            (7.7, 42.6, 81.5, 84.2, 36.4, 5.5, 0.0),
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ),
        0.75: (
            (5.2, 27.8, 66.8, 91.9, 95.9, 85.3, 36.4),
            (0.0, 0.0, 0.5, 2.4, 7.7, 15.7, 26.0),
        ),
        1.0: (
            (3.3, 15.8, 43.1, 74.1, 98.7, 99.9, 99.9),
            (0.0, 0.5, 12.8, 51.7, 97.5, 99.9, 99.9),
        ),
        1.25: (
            (2.0, 7.8, 21.3, 43.1, 84.5, 85.1, 36.5),
            (0.0, 2.3, 19.2, 43.0, 84.5, 85.1, 36.5),
        ),
        1.5: (
            (1.2, 3.3, 7.8, 15.8, 26.1, 5.4, 0.0),
            (0.0, 2.5, 7.8, 15.8, 26.1, 5.4, 0.0),
        ),
        2.0: (
            (0.4, 0.4, 0.4, 0.2, 0.0, 0.0, 0.0),
            (0.1, 0.4, 0.4, 0.2, 0.0, 0.0, 0.0),
        ),
    },
    CONFIDENCE: {
        0.01: (
            (43.7, 81.2, 37.9, 6.1, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ),
        0.1: (
            (40.7, 84.2, 52.5, 13.1, 0.1, 0.0, 0.0),
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ),
        0.5: (
            (27.7, 77.2, 94.2, 85.3, 36.4, 5.5, 0.0),
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ),
        0.75: (
            (20.7, 62.4, 92.2, 98.6, 95.9, 85.3, 36.4),
            (0.0, 0.6, 6.6, 14.3, 27.7, 44.2, 34.7),
        ),
        1.0: (
            (14.8, 44.7, 78.0, 95.2, 99.9, 99.9, 99.9),
            (0.0, 8.9, 56.5, 90.5, 99.8, 99.9, 99.9),
        ),
        1.25: (
            (10.2, 27.8, 53.7, 77.9, 95.2, 85.4, 36.5),
            (0.2, 19.8, 53.5, 77.9, 95.2, 85.4, 36.5),
        ),
        1.5: (
            (6.6, 14.8, 27.8, 44.4, 34.8, 5.6, 0.0),
            (0.6, 14.4, 27.8, 44.4, 34.8, 5.6, 0.0),
        ),
        2.0: (
            (2.5, 2.5, 2.5, 1.0, 0.0, 0.0, 0.0),
            (1.5, 2.5, 2.5, 1.0, 0.0, 0.0, 0.0),
        ),
    },
}
#: The same with every proposal in place: null changes, Student t, doubled.
PROPOSED_GRID: Final[Mapping[float, Mapping[float, Row]]] = {
    BONFERRONI: {
        0.01: (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        0.1: (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        0.5: (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        0.75: (0.0, 0.0, 0.5, 2.4, 7.7, 15.2, 24.7),
        1.0: (0.0, 0.5, 12.9, 51.4, 95.6, 97.8, 97.8),
        1.25: (0.0, 2.3, 19.1, 42.4, 78.8, 76.7, 38.7),
        1.5: (0.0, 2.5, 7.7, 15.2, 24.7, 8.8, 0.0),
        2.0: (0.1, 0.3, 0.3, 0.2, 0.0, 0.0, 0.0),
    },
    CONFIDENCE: {
        0.01: (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        0.1: (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        0.5: (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        0.75: (0.0, 0.6, 6.6, 14.3, 27.2, 40.8, 35.7),
        1.0: (0.0, 8.9, 56.1, 89.0, 97.7, 97.8, 97.8),
        1.25: (0.2, 19.7, 52.7, 75.8, 88.1, 77.1, 38.7),
        1.5: (0.6, 14.3, 27.2, 40.7, 35.7, 9.3, 0.0),
        2.0: (1.4, 2.5, 2.2, 1.1, 0.0, 0.0, 0.0),
    },
}

#: Older estimate, model with half the effect, by drift between blocks in shot
#: SDs: median estimate over truth; pass rates at 2, 4 and 6 noise SDs without
#: and with the doubled comparison.
DRIFT: Final[Mapping[float, tuple[float, Row, Row]]] = {
    0.0: (1.037, (84.2, 5.5, 0.0), (0.0, 0.0, 0.0)),
    0.25: (1.283, (93.8, 32.5, 1.4), (0.0, 0.0, 0.0)),
    0.5: (1.94, (98.5, 87.0, 40.9), (0.0, 0.0, 0.0)),
    1.0: (3.497, (98.8, 99.9, 97.7), (0.0, 0.0, 0.0)),
}
#: The same for null changes, at any drift: median ratio and pass rates without
#: the doubled comparison. With it the rate is zero.
NULL_CHANGE_RATIO: Final = 0.972
NULL_CHANGE_HALF_EFFECT: Final[Row] = (76.0, 9.3, 0.0)
#: Coverage of ``z * sd`` stated as 90 percent, by degrees of freedom of ``sd``.
COVERAGE: Final[Mapping[int, float]] = {6: 84.9, 8: 86.1, 11: 87.2, 12: 87.4, 24: 88.7}
#: ``(order effect in shot SDs, golfers, mean known to be zero)``: median estimate
#: over the root-mean-square error of a counterbalanced scored change, and
#: coverage of the Student t interval stated as 90 percent.
ORDER_EFFECT: Final[Mapping[tuple[float, int, bool], tuple[float, float]]] = {
    (0.0, 1, True): (0.972, 90.0),
    (0.0, 1, False): (0.969, 90.0),
    (0.0, 6, False): (0.944, 90.0),
    (0.5, 1, True): (0.983, 91.6),
    (0.5, 1, False): (0.646, 71.9),
    (0.5, 6, False): (0.629, 73.8),
}

#: Power of a perfect model on one quantity, by confidence and repeat blocks: the
#: same change on both shafts, and changes of equal size and opposite sign.
POWER_CHANGES: Final = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
POWER: Final[Mapping[tuple[float, int], tuple[Row, Row]]] = {
    (BONFERRONI, 12): (
        (0.0, 0.0, 0.5, 12.9, 51.4, 84.4, 95.6, 97.8),
        (0.0, 0.1, 28.3, 87.5, 97.5, 97.8, 97.8, 97.8),
    ),
    (BONFERRONI, 24): (
        (0.0, 0.0, 0.5, 12.9, 51.7, 85.2, 96.9, 99.1),
        (0.0, 0.1, 28.6, 88.7, 98.9, 99.1, 99.1, 99.1),
    ),
    (CONFIDENCE, 12): (
        (0.0, 0.0, 8.9, 56.1, 89.0, 96.9, 97.7, 97.8),
        (0.0, 3.2, 75.1, 97.2, 97.8, 97.8, 97.8, 97.8),
    ),
    (CONFIDENCE, 24): (
        (0.0, 0.0, 8.9, 56.5, 90.0, 98.2, 99.1, 99.1),
        (0.0, 3.2, 76.0, 98.5, 99.1, 99.1, 99.1, 99.1),
    ),
}
#: Smallest true change in noise SDs, rounded up to 0.05, at which a perfect model
#: reaches a target: ``(confidence, repeat blocks, quantities that must all pass,
#: target)``. ``None``: no change is large enough.
SMALLEST_CHANGE: Final[Mapping[tuple[float, int, int, float], float | None]] = {
    (BONFERRONI, 12, 1, 0.8): 2.45,
    (BONFERRONI, 12, 1, 0.95): 2.95,
    (BONFERRONI, 24, 1, 0.8): 2.45,
    (BONFERRONI, 24, 1, 0.95): 2.9,
    (CONFIDENCE, 12, 1, 0.8): 1.85,
    (CONFIDENCE, 12, 1, 0.95): 2.3,
    (CONFIDENCE, 24, 1, 0.8): 1.8,
    (CONFIDENCE, 24, 1, 0.95): 2.2,
    (BONFERRONI, 12, 7, 0.8): 3.2,
    (BONFERRONI, 12, 7, 0.95): None,
    (BONFERRONI, 24, 7, 0.8): 3.05,
    (BONFERRONI, 24, 7, 0.95): None,
    (CONFIDENCE, 12, 7, 0.8): 2.55,
    (CONFIDENCE, 12, 7, 0.95): None,
    (CONFIDENCE, 24, 7, 0.8): 2.35,
    (CONFIDENCE, 24, 7, 0.95): None,
    (CONFIDENCE, 30, 7, 0.95): 2.9,
    (BONFERRONI, 30, 7, 0.95): 3.65,
}
#: Highest pass rate of a perfect model on one quantity, at a change of eight noise
#: SDs, by repeat blocks. The noise estimate, not the change, limits it.
CEILING: Final[Mapping[int, float]] = {12: 97.8, 24: 99.1, 30: 99.4, 36: 99.5}
#: The same with the coverage band of another number of registered quantities, at 12
#: repeat blocks. Fewer quantities share the error, so each band is narrower.
CEILING_BY_QUANTITIES: Final[Mapping[int, float]] = {1: 93.8, 4: 96.3, 7: 97.8}
#: Chance that all seven quantities pass, if they are independent, by confidence of one
#: test at 12 repeat blocks: at true changes of ``ALL_SEVEN_CHANGES``.
ALL_SEVEN_CHANGES: Final = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
ALL_SEVEN: Final[Mapping[float, Row]] = {
    BONFERRONI: (0.0, 0.0, 0.9, 30.4, 73.2, 85.3),
    CONFIDENCE: (0.0, 1.7, 44.2, 80.1, 85.1, 85.4),
}
#: The same at a change of eight noise SDs, by repeat blocks.
ALL_SEVEN_CEILING: Final[Mapping[int, float]] = {12: 85.4, 24: 94.1}
#: What leaving out the calmest repeat blocks can still do inside the registered yield
#: of 0.8, by ``(planned, kept)`` repeat blocks: root-mean-square noise estimate over
#: truth, then passes of the accuracy and coverage gates by a model that is off by 1.5
#: noise SDs on both shafts, with all planned blocks and with the noisiest ones only.
SELECTION: Final[Mapping[tuple[int, int], tuple[float, float, float]]] = {
    (15, 12): (1.113, 36.3, 56.3),
    (24, 20): (1.093, 32.1, 49.3),
    (36, 29): (1.111, 29.5, 50.5),
}
SELECTION_YIELD: Final = 0.8
SELECTION_OFFSET: Final = 1.5
#: Models that must not pass. A model with twice the true change is exactly as
#: good as no change, one with two thirds exactly as good as its own double. The
#: skewed null misses every block by another amount and equals no change on average.
FALSE_PASS_MODELS: Final[Mapping[str, Model]] = {
    "no better than no change, d=1": Model(1.0, 2.0),
    "no better than no change, d=2": Model(2.0, 2.0),
    "no better than doubled, d=2": Model(2.0, 2.0 / 3.0),
    "no better than doubled, d=3": Model(3.0, 2.0 / 3.0),
    "noise per block, d=0": Model(0.0, 0.0, spread=1.0),
    "noise per block, d=1": Model(1.0, 0.0, spread=1.0),
    "noise per unit, d=1": Model(1.0, 0.0, unit_spread=1.0),
    "skewed null, d=0.5": Model(0.5, spread=0.5),
    "skewed null, d=1": Model(1.0, spread=1.0),
    "skewed null, d=2": Model(2.0, spread=2.0),
}
#: Their pass rate of all gates on one quantity, by confidence of one test.
FALSE_PASS: Final[Mapping[float, Mapping[str, float]]] = {
    BONFERRONI: {
        "no better than no change, d=1": 0.3,
        "no better than no change, d=2": 0.2,
        "no better than doubled, d=2": 0.3,
        "no better than doubled, d=3": 0.4,
        "noise per block, d=0": 0.0,
        "noise per block, d=1": 0.0,
        "noise per unit, d=1": 0.0,
        "skewed null, d=0.5": 0.0,
        "skewed null, d=1": 0.0,
        "skewed null, d=2": 0.1,
    },
    CONFIDENCE: {
        "no better than no change, d=1": 2.5,
        "no better than no change, d=2": 1.1,
        "no better than doubled, d=2": 2.4,
        "no better than doubled, d=3": 2.5,
        "noise per block, d=0": 0.0,
        "noise per block, d=1": 0.0,
        "noise per unit, d=1": 0.0,
        "skewed null, d=0.5": 0.1,
        "skewed null, d=1": 1.4,
        "skewed null, d=2": 3.2,
    },
}
#: Chance that at least one of seven quantities passes when the model is no better
#: than no change on any of them (d=1).
ANY_OF_SEVEN_NULLS: Final[Mapping[float, float]] = {BONFERRONI: 2.4, CONFIDENCE: 16.1}
#: Interval width over the right one: coverage gate pass rate, sharpness passes.
WIDTHS: Final[Mapping[float, tuple[float, float]]] = {
    0.4: (16.9, 1.0),
    0.5: (41.5, 1.0),
    0.6: (65.3, 1.0),
    0.7: (81.6, 1.0),
    0.8: (90.9, 1.0),
    0.9: (95.6, 1.0),
    1.0: (97.9, 1.0),
    1.5: (99.9, 1.0),
    2.0: (100.0, 1.0),
    2.5: (100.0, 1.0),
    2.7: (100.0, 1.0),
    2.8: (100.0, 0.0),
    2.9: (100.0, 0.0),
}
#: ``(true changes, predicted changes)`` of the two shafts: pass rate of all gates.
TWO_SHAFTS: Final[Mapping[tuple[tuple[float, float], tuple[float, float]], float]] = {
    ((3.0, 1.0), (2.0, 2.0)): 43.1,
    ((4.0, 2.0), (3.0, 3.0)): 77.2,
    ((4.0, 0.0), (4.0, 4.0)): 0.0,
    ((4.0, 1.0), (4.0, 0.0)): 91.3,
    ((4.0, 1.0), (4.0, 2.0)): 88.0,
    ((4.0, 1.0), (4.0, -1.0)): 50.9,
}


def _tolerance(rate: float, *, documented: bool = True) -> float:
    """Return the allowed distance of a recomputed from a documented rate.

    With ``documented`` false the rate is a theoretical one without own error.
    """
    # One study at least, so that a documented 0 does not demand exactly 0.
    spread = max(rate * (1.0 - rate), 1.0 / STUDIES)
    runs = 1.0 / STUDIES + (1.0 / REFERENCE_STUDIES if documented else 0.0)
    error = float(norm.isf(_TEST_TAIL / 2.0)) * math.sqrt(spread * runs)
    return error + (_ROUNDING if documented else 0.0)


def _check(found: float, percent: float, what: object) -> None:
    logger.info("%s: %.2f %% (documented %.1f %%)", what, 100 * found, percent)
    assert abs(found - percent / 100) <= _tolerance(percent / 100), what


# --- The simulation is the scoring code -------------------------------------


@cache
def _registered() -> ScoringProtocol:
    edits: dict[str, Any] = {
        "gates__coverage_band_draws": BAND_DRAWS,
        "gates__coverage_band_seed": BAND_SEED,
        "gates__max_interval_width_ratio": MAX_WIDTH_RATIO,
        "gates__baseline_test_family": "bonferroni_across_quantities",
        "rungs__paired_study__within_cluster_correlation": CORRELATION,
        "rungs__paired_study__min_units": BLOCKS * SHAFTS,
        "rungs__paired_study__min_clusters": BLOCKS,
    }
    return fixtures.protocol(quantities=QUANTITIES, **edits)


def _real_gates(
    measured: FloatArray, predicted: FloatArray, nulls: FloatArray
) -> dict[str, bool]:
    """Judge one study with the functions the scorecard uses."""
    quantity = QUANTITIES[0]
    noise = null_change_repeatability(
        (
            NullChange(quantity, f"r{i}", float(value) * fixtures.NOISE, SHOTS, SHOTS)
            for i, value in enumerate(nulls)
        ),
        REPEAT_BLOCKS,
    )[quantity]
    registered = _registered()
    protocol = replace(
        registered,
        thresholds=tuple(
            replace(
                rule,
                repeatability_sd=noise.repeatability_sd,
                accuracy_multiplier=MULTIPLIER,
            )
            for rule in registered.thresholds
        ),
    )
    noise_sd = protocol.threshold_for(quantity).change_noise_sd(SHOTS, SHOTS)
    half = Z * student_t_width_factor(LEVEL, noise.degrees_of_freedom) * noise_sd
    units: list[ScoredUnit] = [
        fixtures.scored(
            f"{block}-{shaft}",
            float(measured[block, shaft]) * fixtures.NOISE,
            float(predicted[block, shaft]) * fixtures.NOISE,
            cluster=f"block-{block}",
            half_width=half,
        )
        for block in range(BLOCKS)
        for shaft in range(SHAFTS)
    ]
    metrics = compute_metrics(units, protocol)
    assert protocol.quantity_baseline_confidence == BONFERRONI
    doubled = compare_with_baseline(units, DOUBLED_PREDICTION, BONFERRONI)
    lows = {c.baseline: c.mse_reduction.low for c in (*metrics.comparisons, doubled)}
    band_low, band_high = metrics.coverage.band_low, metrics.coverage.band_high
    return {
        "accuracy": metrics.rmse <= metrics.accuracy_multiplier * metrics.noise_floor,
        "coverage": band_low <= metrics.coverage.n_covered <= band_high,
        "sharpness": metrics.interval_sharpness <= MAX_WIDTH_RATIO,
        NO_CHANGE: lows[NO_CHANGE] > 0.0,
        DOUBLED_PREDICTION: lows[DOUBLED_PREDICTION] > 0.0,
    }


@pytest.mark.parametrize("fraction", [0.01, 0.5, 0.75, 1.0, 1.5, 2.0])
def test_the_fast_rules_are_the_scoring_rules(fraction: float) -> None:
    """Every gate of every study is decided as the scoring functions decide it."""
    studies = 12
    rng = np.random.default_rng([SEED, round(100 * fraction)])
    for d in (1.0, 2.0, 3.0, 4.0):
        measured = measure(rng, studies, d)
        predicted = np.broadcast_to(np.array(fraction * d), measured.shape)
        nulls = rng.normal(size=(studies, REPEAT_BLOCKS))
        sd = np.sqrt((nulls**2).mean(axis=1))
        fast = judge(measured, predicted, sd, PROPOSED.width_factor * sd, BONFERRONI)
        for i in range(studies):
            for name, passed in _real_gates(
                measured[i], predicted[i], nulls[i]
            ).items():
                assert passed is bool(fast[name][i]), (d, i, name)


def test_the_older_rule_is_the_one_in_the_package() -> None:
    rng = np.random.default_rng(SEED)
    for drift in (0.0, 0.0, 0.0, 0.5):
        shots = drift * rng.normal(size=(REPEAT_BLOCKS, 1)) + rng.normal(
            size=(REPEAT_BLOCKS, REPEAT_SHOTS)
        )
        means = shots.mean(axis=1, keepdims=True)
        between = REPEAT_SHOTS * ((means - shots.mean()) ** 2).sum()
        within = ((shots - means) ** 2).sum()
        records = repeat_tests.blocks(shots.tolist())
        package = repeat_block_repeatability(records, "stock", REPEAT_BLOCKS)
        fast = float(older_rule(np.array([between]), np.array([within]))[0])
        assert package["club_speed"] == pytest.approx(fast)


# --- Job 1: size of the prediction ------------------------------------------


@pytest.mark.parametrize("confidence", [BONFERRONI, CONFIDENCE])
@pytest.mark.parametrize("fraction", FRACTIONS)
def test_pass_rates_before_and_after_the_doubled_comparison(
    fraction: float, confidence: float
) -> None:
    before, after = DRAFT_NOISE_GRID[confidence][fraction]
    proposed = PROPOSED_GRID[confidence][fraction]
    for column, d in enumerate(CHANGES):
        found = rates(Model(d, fraction), TODAY, confidence)
        _check(found["without_doubled"], before[column], ("before", fraction, d))
        _check(found["all"], after[column], ("after", fraction, d))
        found = rates(Model(d, fraction), PROPOSED, confidence)
        _check(found["all"], proposed[column], ("proposed", fraction, d))


@pytest.mark.parametrize("confidence", [BONFERRONI, CONFIDENCE])
@pytest.mark.parametrize("fraction", [0.5, 0.75, 1.0, 1.5, 2.0])
def test_both_comparisons_pass_at_the_exact_rate(
    fraction: float, confidence: float
) -> None:
    """Theory, not a second simulation: the t interval inside (p / 2, 3 p / 2)."""
    rng = np.random.default_rng([SEED, 2])
    for d in CHANGES:
        measured = measure(rng, STUDIES, d)
        error = fraction * d - measured
        passed = lower_limits(measured**2 - error**2, confidence) > 0.0
        doubled = (2.0 * fraction * d - measured) ** 2 - error**2
        passed &= lower_limits(doubled, confidence) > 0.0
        exact = exact_magnitude_power(d, fraction, confidence)
        allowed = _tolerance(exact, documented=False)
        assert abs(float(passed.mean()) - exact) <= allowed, d


# --- Job 2: noise from null changes -----------------------------------------


@pytest.mark.parametrize("drift", sorted(DRIFT))
def test_an_offset_between_blocks_inflates_only_the_older_estimate(
    drift: float,
) -> None:
    older_ratio, older_rates, with_doubled = DRIFT[drift]
    older = replace(TODAY, drift=drift)
    rng = np.random.default_rng([SEED, 3])
    ratio = float(np.median(older.estimates(rng, STUDIES)))
    assert ratio == pytest.approx(older_ratio, abs=0.01)
    for d, percent, both in zip(
        (2.0, 4.0, 6.0), older_rates, with_doubled, strict=True
    ):
        found = rates(Model(d, 0.5), older)
        _check(found["without_doubled"], percent, ("older", drift, d))
        _check(found["all"], both, ("older and doubled", drift, d))


def test_half_the_effect_with_null_change_noise() -> None:
    rng = np.random.default_rng([SEED, 4])
    ratio = float(np.median(PROPOSED.estimates(rng, STUDIES)))
    exact = math.sqrt(chi2.ppf(0.5, REPEAT_BLOCKS) / REPEAT_BLOCKS)
    assert ratio == pytest.approx(exact, abs=0.003)
    assert exact == pytest.approx(NULL_CHANGE_RATIO, abs=0.0005)
    for d, percent in zip((2.0, 4.0, 6.0), NULL_CHANGE_HALF_EFFECT, strict=True):
        found = rates(Model(d, 0.5))
        _check(found["without_doubled"], percent, d)
        assert found["all"] == 0.0


def test_a_null_change_estimate_does_not_see_the_offset() -> None:
    """Through the package function, with offsets of five shot SDs."""
    rng = np.random.default_rng([SEED, 5])
    visits = rng.normal(size=(REPEAT_BLOCKS, 2)) / math.sqrt(SHOTS)
    found = []
    for size in (0.0, 5.0):
        means = visits + size * np.arange(REPEAT_BLOCKS)[:, None]
        changes = [
            NullChange("club_speed", f"r{i}", float(b - a), SHOTS, SHOTS)
            for i, (a, b) in enumerate(means)
        ]
        noise = null_change_repeatability(changes, REPEAT_BLOCKS)["club_speed"]
        found.append(noise.repeatability_sd)
    assert found[0] == pytest.approx(found[1])


@pytest.mark.parametrize("degrees", sorted(COVERAGE))
def test_coverage_of_a_stated_ninety_percent_interval(degrees: int) -> None:
    """The normal quantile falls short by the exact amount; Student t does not."""
    without = 1.0 - 2.0 * float(t.sf(Z, degrees))
    assert 100 * without == pytest.approx(COVERAGE[degrees], abs=0.05)
    rng = np.random.default_rng([SEED, 6, degrees])
    sd = np.sqrt((rng.normal(size=(STUDIES, degrees)) ** 2).mean(axis=1))
    error = np.abs(rng.normal(size=STUDIES))
    for factor, exact in (
        (1.0, without),
        (student_t_width_factor(LEVEL, degrees), LEVEL),
    ):
        covered = float((error <= Z * factor * sd).mean())
        assert abs(covered - exact) <= _tolerance(exact, documented=False)


def order_effect(
    effect: float, golfers: int, *, known_zero: bool
) -> tuple[float, float]:
    """Return estimate over truth and coverage under a visit-order effect.

    ``effect`` is the systematic difference between the second and first visit in
    shot SDs. Scored blocks are counterbalanced, so it enters their changes with
    either sign; the truth is the root-mean-square error of such a change.
    """
    rng = np.random.default_rng([SEED, 7, golfers])
    shift = effect / math.sqrt(2.0 / SHOTS)
    share = REPEAT_BLOCKS // golfers
    nulls = shift + rng.normal(size=(STUDIES, golfers, share))
    degrees = REPEAT_BLOCKS
    if not known_zero:
        nulls = nulls - nulls.mean(axis=2, keepdims=True)
        degrees -= golfers
    sd = np.sqrt((nulls**2).sum(axis=(1, 2)) / degrees)
    error = shift * rng.choice((-1.0, 1.0), STUDIES) + rng.normal(size=STUDIES)
    half = Z * student_t_width_factor(LEVEL, degrees) * sd
    truth = math.sqrt(1.0 + shift**2)
    return float(np.median(sd)) / truth, float((np.abs(error) <= half).mean())


@pytest.mark.parametrize("case", sorted(ORDER_EFFECT))
def test_a_known_zero_mean_keeps_an_order_effect_in_the_noise(
    case: tuple[float, int, bool],
) -> None:
    effect, golfers, known_zero = case
    ratio, coverage = order_effect(effect, golfers, known_zero=known_zero)
    documented_ratio, percent = ORDER_EFFECT[case]
    assert ratio == pytest.approx(documented_ratio, abs=0.01)
    _check(coverage, percent, case)


# --- Job 3: before signing --------------------------------------------------


@pytest.mark.parametrize("repeat_blocks", [12, 24])
@pytest.mark.parametrize("confidence", [BONFERRONI, CONFIDENCE])
def test_power_of_a_perfect_model(confidence: float, repeat_blocks: int) -> None:
    noise = Noise(repeat_blocks)
    same, opposite = POWER[confidence, repeat_blocks]
    for d, percent, other in zip(POWER_CHANGES, same, opposite, strict=True):
        _check(rates(Model(d), noise, confidence)["all"], percent, d)
        _check(rates(Model((d, -d)), noise, confidence)["all"], other, (d, -d))


@pytest.mark.parametrize("repeat_blocks", sorted(CEILING))
def test_the_noise_estimate_limits_the_pass_rate(repeat_blocks: int) -> None:
    found = rates(Model(8.0), Noise(repeat_blocks))["all"]
    _check(found, CEILING[repeat_blocks], repeat_blocks)


def _accuracy_and_coverage(
    rng: np.random.Generator, squares: FloatArray, offset: float, quantities: int
) -> float:
    """Return the pass rate of the two gates that depend on the noise estimate.

    ``squares`` are the squared null changes behind each study's estimate.
    """
    sd = np.sqrt(squares.mean(axis=1))
    half = Z * student_t_width_factor(LEVEL, squares.shape[1]) * sd
    error = np.abs(measure(rng, len(sd), offset))
    covered = (error <= half[:, None, None]).sum(axis=(1, 2))
    low, high = band(quantities)
    accurate = np.sqrt((error**2).mean(axis=(1, 2))) <= MULTIPLIER * sd
    return float((accurate & (covered >= low) & (covered <= high)).mean())


@pytest.mark.parametrize("quantities", sorted(CEILING_BY_QUANTITIES))
def test_fewer_registered_quantities_lower_the_ceiling_of_each(quantities: int) -> None:
    rng = np.random.default_rng([SEED, 9])
    squares = rng.normal(size=(STUDIES, REPEAT_BLOCKS)) ** 2
    found = _accuracy_and_coverage(rng, squares, 0.0, quantities)
    _check(found, CEILING_BY_QUANTITIES[quantities], quantities)


@pytest.mark.parametrize(
    ("change", "confidence", "repeat_blocks", "documented"),
    [
        *(
            (change, confidence, REPEAT_BLOCKS, percent)
            for confidence, row in ALL_SEVEN.items()
            for change, percent in zip(ALL_SEVEN_CHANGES, row, strict=True)
        ),
        *((8.0, BONFERRONI, n, percent) for n, percent in ALL_SEVEN_CEILING.items()),
    ],
)
def test_the_chance_that_all_seven_quantities_pass(
    change: float, confidence: float, repeat_blocks: int, documented: float
) -> None:
    one = rates(Model(change), Noise(repeat_blocks), confidence)["all"]
    n = len(QUANTITIES)
    # The tolerance of one rate, carried through the power.
    allowed = n * one ** (n - 1) * _tolerance(one) + _ROUNDING
    assert abs(one**n - documented / 100) <= allowed, (change, confidence)


@pytest.mark.parametrize("key", sorted(SELECTION))
def test_what_leaving_out_calm_repeat_blocks_can_do(key: tuple[int, int]) -> None:
    planned, kept = key
    assert kept == math.ceil(SELECTION_YIELD * planned)
    ratio, honest, selected = SELECTION[key]
    rng = np.random.default_rng([SEED, 10])
    squares = np.sort(rng.normal(size=(STUDIES, planned)) ** 2, axis=1)
    noisiest = squares[:, planned - kept :]
    found = math.sqrt(float(noisiest.mean()))
    logger.info("%s: noise ratio %.4f (documented %.3f)", key, found, ratio)
    assert found == pytest.approx(ratio, abs=0.004)
    for given, percent in ((squares, honest), (noisiest, selected)):
        rate = _accuracy_and_coverage(rng, given, SELECTION_OFFSET, len(QUANTITIES))
        _check(rate, percent, (key, given.shape[1]))


@pytest.mark.parametrize("key", sorted(SMALLEST_CHANGE))
def test_the_planning_rule(key: tuple[float, int, int, float]) -> None:
    """The documented change reaches the target; 0.1 noise SDs less does not."""
    confidence, repeat_blocks, together, target = key
    noise, documented = Noise(repeat_blocks), SMALLEST_CHANGE[key]
    needed = target ** (1.0 / together)
    allowed = _tolerance(needed, documented=False)
    if documented is None:
        ceiling = rates(Model(8.0), noise, confidence)["all"]
        assert ceiling < needed - allowed
        return
    enough = rates(Model(documented), noise, confidence)["all"]
    less = rates(Model(documented - 0.1), noise, confidence)["all"]
    assert enough >= needed - allowed
    assert less < needed


@pytest.mark.parametrize("confidence", [BONFERRONI, CONFIDENCE])
@pytest.mark.parametrize("name", sorted(FALSE_PASS_MODELS))
def test_false_pass_rates(name: str, confidence: float) -> None:
    found = rates(FALSE_PASS_MODELS[name], PROPOSED, confidence)
    _check(found["all"], FALSE_PASS[confidence][name], name)


@pytest.mark.parametrize("confidence", [BONFERRONI, CONFIDENCE])
@pytest.mark.parametrize(
    ("fraction", "comparison"), [(2.0, NO_CHANGE), (2.0 / 3.0, DOUBLED_PREDICTION)]
)
def test_a_model_no_better_than_a_reference_passes_at_the_test_level(
    fraction: float, comparison: str, confidence: float
) -> None:
    level = (1.0 - confidence) / 2.0
    found = rates(Model(1.0, fraction), PROPOSED, confidence)[comparison]
    assert abs(found - level) <= _tolerance(level, documented=False)


def seven_quantities(null: Model, confidence: float) -> dict[str, float]:
    """Return how often seven quantities pass when one or all are ``null``.

    The other quantities are predicted perfectly at four noise SDs. Quantities
    are independent.
    """
    single = rates(null, PROPOSED, confidence)["all"]
    perfect = rates(Model(4.0), PROPOSED, confidence)["all"]
    return {
        "all_pass_one_null": single * perfect ** (len(QUANTITIES) - 1),
        "all_pass_one_null_at_most": single,
        "any_pass_all_null": 1.0 - (1.0 - single) ** len(QUANTITIES),
    }


def test_all_must_pass_needs_no_division_but_single_promotion_does() -> None:
    """An intersection-union test holds its level; promotion one by one does not."""
    null = Model(1.0, 2.0)
    level = (1.0 - CONFIDENCE) / 2.0
    undivided = seven_quantities(null, CONFIDENCE)
    allowed = _tolerance(level, documented=False)
    assert undivided["all_pass_one_null_at_most"] <= level + allowed
    assert undivided["all_pass_one_null"] <= undivided["all_pass_one_null_at_most"]
    assert undivided["any_pass_all_null"] > 5 * level
    assert 100 * undivided["any_pass_all_null"] == pytest.approx(
        ANY_OF_SEVEN_NULLS[CONFIDENCE], abs=1.0
    )
    divided = seven_quantities(null, BONFERRONI)
    assert divided["any_pass_all_null"] <= level + 7 * allowed
    assert 100 * divided["any_pass_all_null"] == pytest.approx(
        ANY_OF_SEVEN_NULLS[BONFERRONI], abs=0.5
    )


@pytest.mark.parametrize("width", sorted(WIDTHS))
def test_coverage_and_sharpness_by_interval_width(width: float) -> None:
    coverage, sharpness = WIDTHS[width]
    found = rates(Model(4.0, width=width))
    _check(found["coverage"], coverage, width)
    assert found["sharpness"] == sharpness


@pytest.mark.parametrize("case", sorted(TWO_SHAFTS))
def test_the_gates_judge_the_common_size_not_each_shaft(
    case: tuple[tuple[float, float], tuple[float, float]],
) -> None:
    truth, predicted = case
    found = rates(Model(truth, 0.0, shift=predicted))
    _check(found["all"], TWO_SHAFTS[case], case)
