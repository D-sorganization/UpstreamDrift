"""Noise from changes that are truly zero, and its Student t (epic #17175).

All data is generated.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from scipy import stats

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.gate_statistics import (
    student_t_variates,
    student_t_width_factor,
)
from src.shared.python.prediction_validation.protocol import (
    NULL_CHANGE_SD,
    ResolvedThreshold,
)
from src.shared.python.prediction_validation.repeat_blocks import (
    NullChange,
    NullChangeNoise,
    null_change_repeatability,
)

pytestmark = pytest.mark.unit

#: Two-sided 99.9 % quantile for the Monte-Carlo tolerances below.
Z999 = stats.norm.ppf(0.9995)


def null(block: str, change: float, **changes: Any) -> NullChange:
    """Return a club-speed null change of two visits with ten shots each."""
    fields: dict[str, Any] = {
        "quantity": "club_speed",
        "block_id": block,
        "change": change,
        "n_first": 10,
        "n_second": 10,
    }
    return NullChange(**(fields | changes))


def nulls(values: Any, **changes: Any) -> list[NullChange]:
    """Return one null change per value."""
    return [null(f"b{i}", float(v), **changes) for i, v in enumerate(values)]


def test_by_hand() -> None:
    # 3^2 / (1/2 + 1/2) = 9 and 1^2 / (1/4 + 1/4) = 2: variance 11 / 2.
    changes = [
        null("a", 3.0, n_first=2, n_second=2),
        null("b", -1.0, n_first=4, n_second=4),
    ]
    found = null_change_repeatability(changes, 2)
    assert set(found) == {"club_speed"}
    result = found["club_speed"]
    assert result.repeatability_sd == pytest.approx(math.sqrt(5.5))
    assert result.degrees_of_freedom == 2
    assert result.between_block_ratio is None


def test_every_block_counts_whoever_hit_it_and_a_common_change_is_noise() -> None:
    # The mean is known to be zero, so a common offset is not subtracted.
    found = null_change_repeatability(nulls([1.0] * 12), 12)["club_speed"]
    assert found.degrees_of_freedom == 12
    assert found.repeatability_sd == pytest.approx(math.sqrt(5.0))


def test_order_of_blocks_and_of_visits_does_not_matter() -> None:
    values = np.random.default_rng(3).normal(size=9)
    first = null_change_repeatability(nulls(values), 9)
    assert null_change_repeatability(nulls(values)[::-1], 9) == first
    assert null_change_repeatability(nulls(-values), 9) == first


def test_the_result_feeds_the_existing_threshold() -> None:
    noise = null_change_repeatability(nulls([0.3, -0.3, 0.3]), 3)["club_speed"]
    threshold = ResolvedThreshold(
        "club_speed",
        noise.repeatability_sd,
        NULL_CHANGE_SD,
        2.0,
        noise.degrees_of_freedom,
    )
    # Same shot counts: the noise of a change is the spread of the null changes.
    assert threshold.change_noise_sd(10, 10) == pytest.approx(0.3)


def test_quantities_are_separate_and_the_diagnostic_needs_each_of_them() -> None:
    changes = [
        *nulls([1.0, -1.0]),
        *nulls([2.0, 2.0], quantity="ball_speed"),
    ]
    found = null_change_repeatability(
        changes, 2, between_block_sd={"club_speed": 5.0, "ball_speed": 5.0}
    )
    assert list(found) == ["ball_speed", "club_speed"]
    assert found["club_speed"].between_block_ratio == pytest.approx(math.sqrt(5.0))
    assert found["ball_speed"].between_block_ratio == pytest.approx(math.sqrt(1.25))
    with pytest.raises(ContractError, match="between_block_sd"):
        null_change_repeatability(changes, 2, between_block_sd={"club_speed": 5.0})


def test_refusals() -> None:
    changes = nulls([1.0, 2.0, 3.0])
    with pytest.raises(ContractError, match="3 null changes .* asks for 4"):
        null_change_repeatability(changes, 4)
    with pytest.raises(ContractError, match="no null change"):
        null_change_repeatability([], 1)
    with pytest.raises(ContractError, match="counted twice"):
        null_change_repeatability([*changes, null("b0", 9.0)], 2)
    with pytest.raises(ContractError, match="no spread"):
        null_change_repeatability(nulls([0.0, 0.0]), 2)
    with pytest.raises(ContractError):
        null_change_repeatability(changes, 0)
    with pytest.raises(ContractError):
        null_change_repeatability(changes, 2, between_block_sd={"club_speed": 0.0})


@pytest.mark.parametrize(
    "changes",
    [
        {"quantity": "nonsense"},
        {"block_id": ""},
        {"change": math.nan},
        {"n_first": 1},
        {"n_second": 1},
    ],
)
def test_a_malformed_null_change_is_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ContractError):
        replace(null("b", 1.0), **changes)


def test_a_malformed_result_is_refused() -> None:
    NullChangeNoise("club_speed", 1.0, 12, None)
    for bad in ((0.0, 12, None), (1.0, 0, None), (1.0, 12, 0.0), (1.0, 12, math.inf)):
        with pytest.raises(ContractError):
            NullChangeNoise("club_speed", *bad)


def test_an_offset_between_blocks_cancels_and_drift_inside_them_counts() -> None:
    """Shots with SD 1, visits of ten: a known variance per shot of 1 or 1.5."""
    rng = np.random.default_rng(17187)
    blocks, repeats = 12, 400
    # A visit effect with variance 0.05 adds 10 * 0.05 per shot.
    for visit_variance, expected in ((0.0, 1.0), (0.05, 1.5)):
        found = []
        for _ in range(repeats):
            offset = rng.normal(0.0, 5.0, (blocks, 1))
            visits = rng.normal(0.0, math.sqrt(0.1 + visit_variance), (blocks, 2))
            means = offset + visits
            values = means[:, 1] - means[:, 0]
            noise = null_change_repeatability(nulls(values), blocks)["club_speed"]
            found.append(noise.repeatability_sd**2)
        band = Z999 * math.sqrt(2 / blocks / repeats)
        assert np.mean(found) == pytest.approx(expected, rel=band)


@pytest.mark.parametrize("degrees", [1, 6, 12, 24])
def test_the_width_factor_gives_the_exact_student_interval(degrees: int) -> None:
    for level in (0.5, 0.9, 0.99):
        z = stats.norm.isf((1 - level) / 2)
        half = z * student_t_width_factor(level, degrees)
        assert 1 - 2 * stats.t.sf(half, degrees) == pytest.approx(level)
        assert student_t_width_factor(level, degrees) > 1.0


def test_the_width_factor_vanishes_for_a_known_noise() -> None:
    assert student_t_width_factor(0.9, 10**7) == pytest.approx(1.0, abs=1e-6)


def test_variates_keep_the_order_and_quantiles_of_the_normal_draws() -> None:
    normal = np.array([[-9.0, -1.6448536269514722, 0.0], [0.3, 1.0, 9.0]])
    found = student_t_variates(normal, 12)
    assert found.shape == normal.shape
    assert np.array_equal(np.argsort(found, axis=None), np.argsort(normal, axis=None))
    assert found[0, 1] == pytest.approx(stats.t.ppf(0.05, 12))
    assert found[0, 2] == pytest.approx(0.0, abs=1e-15)
    # Computed from the small tail on both sides, so far draws stay finite.
    assert found[0, 0] == -found[1, 2]
    assert np.isfinite(found).all()
    assert normal[0, 0] == -9.0


def test_variates_agree_with_the_width_factor() -> None:
    z = stats.norm.isf(0.05)
    t = student_t_variates(np.array([z]), 7)[0]
    assert t / z == pytest.approx(student_t_width_factor(0.9, 7))


def test_student_refusals() -> None:
    for degrees in (0, -1, 2.5, True, None):
        with pytest.raises(ContractError):
            student_t_width_factor(0.9, degrees)
        with pytest.raises(ContractError):
            student_t_variates(np.zeros(2), degrees)
    for level in (0.0, 1.0, math.nan):
        with pytest.raises(ContractError):
            student_t_width_factor(level, 5)
    for values in ([math.nan], [math.inf]):
        with pytest.raises(ContractError, match="finite"):
            student_t_variates(np.array(values), 5)
