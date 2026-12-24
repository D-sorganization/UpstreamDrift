"""Metrics over held-out units, with hand-computed values (epic #17175)."""

from __future__ import annotations

import json
import math
import operator
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
    SplitLeakError,
)
from src.shared.python.prediction_validation.gate_statistics import (
    cluster_mean_interval,
    coverage_band,
)
from src.shared.python.prediction_validation.protocol import ResolvedThreshold
from src.shared.python.prediction_validation.scoring import (
    BaselineBenchmark,
    BaselineUnit,
    ScoredUnit,
    benchmark_baselines,
    bias,
    compare_with_baseline,
    interval_coverage,
    mae,
    noise_floor,
    rmse,
    sharpness,
    sign_agreement,
    skill_score,
)
from tests.unit.prediction_validation.scoring_fixtures import (
    measured,
    protocol,
    receipt,
    scored,
)
from tests.unit.prediction_validation.test_intervention import spec
from tests.unit.prediction_validation.test_receipt import blocked_receipt

pytestmark = pytest.mark.unit

GATES = replace(protocol().gates, min_units=2, min_clusters=2)


def pairs(*values: tuple[float, float]) -> list[ScoredUnit]:
    """Return units from ``(measured, model)`` pairs, one cluster each."""
    return [scored(f"u{i}", m, p, cluster=f"c{i}") for i, (m, p) in enumerate(values)]


def test_error_metrics_by_hand() -> None:
    units = pairs((1.0, 4.0), (1.0, -3.0))  # errors 3 and -4
    assert rmse(units) == pytest.approx(math.sqrt(12.5))
    assert mae(units) == pytest.approx(3.5)
    assert bias(units) == pytest.approx(-0.5)


def test_skill_by_hand() -> None:
    units = pairs((2.0, 1.0), (4.0, 3.0))  # mse 1 against (4 + 16) / 2 = 10
    assert skill_score(units, "no_change") == pytest.approx(0.9)


def test_skill_is_undefined_for_a_perfect_baseline() -> None:
    units = pairs((0.0, 1.0), (0.0, 1.0))
    comparison = compare_with_baseline(units, "no_change", 0.95)
    assert skill_score(units, "no_change") is None
    assert comparison.skill is None
    assert comparison.mse_reduction.high == pytest.approx(-1.0)


def test_sign_agreement_counts_only_clear_changes() -> None:
    # The standard error is 0.1, so 0.2 is on the limit and not eligible.
    units = pairs((1.0, 0.5), (-1.0, 0.5), (0.3, 0.0), (0.2, -9.0), (-0.5, -0.1))
    result = sign_agreement(units)
    assert result.n_eligible == 4
    assert result.fraction == pytest.approx(0.5)


def test_sign_agreement_without_eligible_units() -> None:
    result = sign_agreement(pairs((0.1, 1.0)))
    assert (result.n_eligible, result.fraction) == (0, None)


def test_interval_coverage_includes_the_bounds() -> None:
    units = pairs((1.0, 0.0), (-1.0, 0.0), (1.5, 0.0), (0.0, 0.0))
    result = interval_coverage(units, protocol())
    assert (result.n_covered, result.empirical) == (3, 0.75)


def test_coverage_band_allows_for_clusters_and_for_all_quantities() -> None:
    # Review finding 17: units of a subject share the baseline shots.
    units = [scored(f"u{i}", 0.0, 0.0, cluster=f"c{i // 2}") for i in range(40)]
    rules = protocol(
        quantities=("club_speed", "ball_speed", "back_spin"),
        rungs__paired_study__within_cluster_correlation=1.0,
    )
    result = interval_coverage(units, rules)
    expected = coverage_band(
        [2] * 20,
        level=0.9,
        confidence=1.0 - (1.0 - 0.95) / 3,
        within_cluster_correlation=1.0,
        draws=20000,
        seed=7,
    )
    independent = interval_coverage(units, protocol())
    assert (result.band_low, result.band_high) == (expected.low, expected.high)
    assert result.band_low < independent.band_low
    assert (result.band_method, independent.band_method) == (
        "simulated_cluster_null",
        "exact_binomial",
    )


def test_noise_floor_by_hand() -> None:
    threshold = ResolvedThreshold("club_speed", 1.0, "declared", 1.5)
    units = [
        scored("a", 0.0, 0.0, n_baseline=2, n_intervention=2),  # variance 1
        scored("b", 0.0, 0.0, n_baseline=4, n_intervention=4),  # variance 1/2
    ]
    assert noise_floor(units, threshold) == pytest.approx(math.sqrt(0.75))


def test_noise_floor_ignores_held_out_spread() -> None:
    threshold = ResolvedThreshold("club_speed", 1.0, "declared", 1.5)
    quiet = [scored("a", 0.0, 0.0, standard_error=0.0)]
    loud = [scored("a", 0.0, 0.0, standard_error=9.0)]
    assert noise_floor(quiet, threshold) == noise_floor(loud, threshold)


def test_noise_floor_refuses_another_quantity() -> None:
    with pytest.raises(ScoringRefusedError):
        noise_floor(
            pairs((0.0, 0.0)), ResolvedThreshold("ball_speed", 1.0, "declared", 1.0)
        )


@pytest.mark.parametrize("metric", [rmse, mae, bias, sign_agreement])
def test_metrics_refuse_empty_and_mixed_units(metric: Any) -> None:
    mixed = [scored("a", 0.0, 0.0), scored("b", 0.0, 0.0, quantity="ball_speed")]
    for units in ([], mixed):
        with pytest.raises(ScoringRefusedError):
            metric(units)


def test_baseline_test_uses_the_registered_cluster_interval() -> None:
    units = [
        scored(f"u{i}", 1.0 + 0.1 * i, 1.0, cluster=f"c{i % 3}", regression=0.2)
        for i in range(9)
    ]
    result = compare_with_baseline(units, "kinematic_regression", 0.8).mse_reduction
    reduction = [
        (0.2 - u.measured.change) ** 2 - (1.0 - u.measured.change) ** 2 for u in units
    ]
    expected = cluster_mean_interval(
        reduction, [u.cluster_id for u in units], confidence=0.8
    )
    assert (result.low, result.high) == pytest.approx((expected.low, expected.high))
    assert (result.confidence, result.n_clusters) == (0.8, 3)


def test_a_worthless_model_rarely_beats_the_baseline() -> None:
    # Review finding 7: with six clusters of two units the percentile bootstrap
    # let about 7 % of worthless models pass instead of 2.5 %. A regression value
    # r and a change r/2 + noise make both baselines equally wrong on average. Of
    # 1500 studies 37.5 are nominal with standard deviation 6; 60 is almost four
    # above that, while 7 % would be 105.
    rng = np.random.default_rng(17175)
    wins = 0
    for _ in range(1500):
        units = [
            BaselineUnit(
                f"u{i}",
                f"c{i // 2}",
                measured(f"u{i}", 0.5 * regression + error),
                {"no_change": 0.0, "kinematic_regression": regression},
            )
            for i, (regression, error) in enumerate(rng.normal(size=(12, 2)).tolist())
        ]
        result = benchmark_baselines(units, GATES, frozenset({"cal"}))
        wins += result.mse_reduction.low > 0.0
    assert wins <= 60


def test_baseline_test_refuses_one_cluster() -> None:
    units = [scored(f"u{i}", 1.0, 1.0) for i in range(3)]
    with pytest.raises(ScoringRefusedError):
        compare_with_baseline(units, "no_change", 0.95)


def test_sharpness_by_hand() -> None:
    # The noise of the change is 1 * sqrt(1/2 + 1/2) = 1, so a 90 % interval needs
    # a half width of 1.6449; three times that must give a ratio of three.
    rule = ResolvedThreshold("club_speed", 1.0, "declared", 1.5)
    unit = scored(
        "a", 0.0, 0.0, half_width=3 * 1.6448536, n_baseline=2, n_intervention=2
    )
    assert sharpness([unit], rule, 0.9) == pytest.approx(3.0, rel=1e-6)


@pytest.mark.parametrize(
    "changes",
    [
        {"receipt": None},
        {"receipt": {"model_change": 1.0}},
        {"cluster_id": ""},
        {"baseline_changes": {}},
        {"baseline_changes": {"no_change": 0.1, "kinematic_regression": 0.0}},
        {"measured": None},
    ],
)
def test_scored_unit_refuses(changes: dict[str, Any]) -> None:
    unit = scored("a", 1.0, 1.0)
    with pytest.raises(ContractError):
        replace(unit, **changes)


def test_scored_unit_refuses_a_receipt_without_an_answer() -> None:
    unit = scored("a", 1.0, 1.0)
    no_op = spec(intervention_condition=dict(spec().baseline_condition))
    for bad, message in (
        (receipt(0.0, (0.0, 0.0), intervention=no_op), "no-op"),
        (blocked_receipt(), "blocked"),
        (receipt(1.0, None), "no predictive interval"),
        (receipt(1.0, (0.0, 2.0), "ball_speed"), "does not predict club_speed"),
    ):
        with pytest.raises(ScoringRefusedError, match=message):
            replace(unit, receipt=bad)


def test_scored_unit_reads_everything_from_its_receipt() -> None:
    unit = scored("a", 1.0, 2.0, half_width=0.5, cluster="block-1")
    assert (unit.unit_id, unit.subject_id) == ("a@block-1", "S1")
    assert unit.model_change == 2.0
    assert unit.model_predictive_interval == (1.5, 2.5)
    assert unit.interval_level == 0.9
    assert unit.plant == ("manufactured", "1")
    assert unit.adaptation_assumption == "fixed_hand_motion"
    assert unit.receipt_digest == unit.receipt.digest()
    assert unit.intervention_digest == spec().digest()
    assert unit.intervention_kind == spec().kind


def test_scored_unit_is_immutable_and_round_trips() -> None:
    unit = scored("a", 1.0, 1.0)
    with pytest.raises(TypeError):
        operator.setitem(unit.baseline_changes, "no_change", 5.0)
    assert ScoredUnit.from_dict(json.loads(json.dumps(unit.to_dict()))) == unit


def baseline_units(values: Sequence[tuple[float, float]]) -> list[BaselineUnit]:
    """Return units from ``(measured, regression)`` pairs, one cluster each."""
    return [
        BaselineUnit(
            unit_id=f"u{i}",
            cluster_id=f"c{i}",
            measured=measured(f"u{i}", change),
            baseline_changes={"no_change": 0.0, "kinematic_regression": regression},
        )
        for i, (change, regression) in enumerate(values)
    ]


def test_benchmark_compares_baselines_and_supports_no_claim() -> None:
    result = benchmark_baselines(
        baseline_units([(2.0, 1.0), (4.0, 3.0)]), GATES, frozenset({"cal"})
    )
    assert result.no_change.rmse == pytest.approx(math.sqrt(10.0))
    assert result.kinematic_regression.rmse == pytest.approx(1.0)
    assert result.regression_skill == pytest.approx(0.9)
    assert result.mse_reduction.estimate == pytest.approx(9.0)
    assert result.supports_claim is False
    document = json.loads(json.dumps(result.to_dict()))
    assert "model" not in json.dumps(document)
    assert BaselineBenchmark.from_dict(document) == result
    with pytest.raises(ContractError, match="no claim"):
        BaselineBenchmark.from_dict(document | {"supports_claim": True})


def test_benchmark_refuses_leaks_repeats_and_small_samples() -> None:
    units = baseline_units([(2.0, 1.0), (4.0, 3.0)])
    with pytest.raises(SplitLeakError):
        benchmark_baselines(units, GATES, frozenset({"u1"}))
    leaked = BaselineUnit(
        "u9",
        "c9",
        measured("u9", 1.0, split_role="calibration"),
        units[0].baseline_changes,
    )
    with pytest.raises(SplitLeakError):
        benchmark_baselines([*units, leaked], GATES, frozenset())
    with pytest.raises(ScoringRefusedError, match="twice"):
        benchmark_baselines([*units, units[0]], GATES, frozenset())
    with pytest.raises(ScoringRefusedError, match="needs"):
        benchmark_baselines(units[:1], GATES, frozenset())
    no_regression = BaselineUnit("u9", "c9", measured("u9", 1.0), {"no_change": 0.0})
    with pytest.raises(ScoringRefusedError, match="missing"):
        benchmark_baselines([*units, no_regression], GATES, frozenset())
