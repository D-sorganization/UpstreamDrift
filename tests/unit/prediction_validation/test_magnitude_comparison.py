"""Comparison with the model's own doubled prediction (epic #17175).

All data is generated.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.prediction_validation.baselines import (
    DERIVED_BASELINES,
    DOUBLED_PREDICTION,
    NO_CHANGE,
    REQUIRED_BASELINES,
    doubled_prediction_change,
)
from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.scoring import (
    BaselineComparison,
    ScoredUnit,
    compare_with_baseline,
    compute_metrics,
    skill_score,
)
from tests.unit.prediction_validation.scoring_fixtures import (
    protocol,
    scored,
    units,
)

pytestmark = pytest.mark.unit

CONFIDENCE = 0.95


def test_the_name_is_derived_and_not_one_a_caller_supplies() -> None:
    assert DOUBLED_PREDICTION in DERIVED_BASELINES
    assert not set(DERIVED_BASELINES) & set(REQUIRED_BASELINES)
    assert doubled_prediction_change(-1.5) == -3.0
    for value in (math.nan, math.inf, "1", None):
        with pytest.raises(ContractError):
            doubled_prediction_change(value)


def test_a_value_supplied_under_the_derived_name_is_refused() -> None:
    honest = units()
    # Even the right value: the name must never be a caller's statement.
    supplied = honest[0].baseline_changes | {
        DOUBLED_PREDICTION: 2.0 * honest[0].model_change
    }
    forged = (replace(honest[0], baseline_changes=supplied), *honest[1:])
    with pytest.raises(ScoringRefusedError, match="must not be supplied"):
        compare_with_baseline(forged, DOUBLED_PREDICTION, CONFIDENCE)
    with pytest.raises(ScoringRefusedError, match="must not be supplied"):
        skill_score(forged, DOUBLED_PREDICTION)


def test_by_hand() -> None:
    # Errors of the doubled prediction 2 - 1.2 = 0.8 and 4 - 1.5 = 2.5; of the
    # model -0.2 and 0.5. The reductions p (3 p - 2 y) are 0.6 and 6.0.
    pair = (
        scored("a", 1.2, 1.0, cluster="c1"),
        scored("b", 1.5, 2.0, cluster="c2"),
    )
    result = compare_with_baseline(pair, DOUBLED_PREDICTION, CONFIDENCE)
    assert result.baseline == DOUBLED_PREDICTION
    assert result.mse_baseline == pytest.approx((0.64 + 6.25) / 2)
    assert result.mse_model == pytest.approx((0.04 + 0.25) / 2)
    assert result.mse_reduction.estimate == pytest.approx(3.3)
    assert result.skill == pytest.approx(1.0 - 0.29 / 6.89)
    assert BaselineComparison.from_dict(result.to_dict()) == result


def test_both_comparisons_together_bound_the_slope_through_the_origin() -> None:
    """The estimates are positive exactly for a slope between 0.5 and 1.5."""
    rng = np.random.default_rng(17175)
    seen = set()
    for _ in range(40):
        predicted = rng.normal(size=6)
        measured = rng.uniform(-0.5, 2.5) * predicted + 0.2 * rng.normal(size=6)
        sample = tuple(
            scored(f"u{i}", float(y), float(p), cluster=f"c{i}")
            for i, (y, p) in enumerate(zip(measured, predicted, strict=True))
        )
        slope = float(predicted @ measured / (predicted @ predicted))
        gains = {
            name: compare_with_baseline(sample, name, CONFIDENCE).mse_reduction
            for name in (NO_CHANGE, DOUBLED_PREDICTION)
        }
        assert (gains[NO_CHANGE].estimate > 0.0) is (slope > 0.5)
        assert (gains[DOUBLED_PREDICTION].estimate > 0.0) is (slope < 1.5)
        seen.add((slope > 0.5, slope < 1.5))
    assert len(seen) == 3


def _passes(sample: tuple[ScoredUnit, ...]) -> tuple[bool, bool]:
    first, second = (
        compare_with_baseline(sample, name, CONFIDENCE).mse_reduction.low > 0.0
        for name in (NO_CHANGE, DOUBLED_PREDICTION)
    )
    return first, second


def test_shrinking_a_prediction_no_longer_helps() -> None:
    assert _passes(units()) == (True, True)
    for scale in (0.01, 0.1, 0.5):
        assert _passes(units(model_scale=scale)) == (True, False)
    # Too large by more than a factor of two fails the older comparison.
    assert _passes(units(model_scale=2.5)) == (False, True)


def test_a_prediction_of_exactly_nothing_passes_neither() -> None:
    assert _passes(units(model_scale=0.0)) == (False, False)


def test_the_sign_convention_does_not_matter() -> None:
    sample = units(n_units=16, n_clusters=4)
    mirrored = tuple(
        scored(u.unit_id, -u.measured.change, -u.model_change, cluster=u.cluster_id)
        for u in sample
    )
    kept, flipped = (
        compare_with_baseline(item, DOUBLED_PREDICTION, CONFIDENCE).mse_reduction
        for item in (sample, mirrored)
    )
    assert flipped.estimate == pytest.approx(kept.estimate)
    assert flipped.low == pytest.approx(kept.low)


def test_the_metrics_contain_it_beside_the_required_baselines() -> None:
    names = [c.baseline for c in compute_metrics(units(), protocol()).comparisons]
    assert sorted(names) == sorted((*REQUIRED_BASELINES, DOUBLED_PREDICTION))
