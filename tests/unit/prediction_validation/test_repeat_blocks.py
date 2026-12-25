"""Noise from same-shaft repeat blocks (epic #17175). All data is generated."""

from __future__ import annotations

import math
import statistics
from typing import Any

import numpy as np
import pytest
from scipy import stats

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.measurement import OutcomeMeasurement
from src.shared.python.prediction_validation.repeat_blocks import (
    repeat_block_repeatability,
)
from tests.unit.prediction_validation.test_measurement import shot

pytestmark = pytest.mark.unit


def blocks(values: list[list[float]], **changes: Any) -> list[OutcomeMeasurement]:
    """Return one reference block per inner list."""
    fields = {"epoch_id": "e1", "instrument_id": "monitor"} | changes
    prefix = f"{fields.get('subject_id', '')}{fields['epoch_id']}"
    return [
        shot(f"{prefix}-{b}-{i}", value=value, block_id=f"b{b}", **fields)
        for b, shots in enumerate(values)
        for i, value in enumerate(shots)
    ]


def sd(measurements: list[OutcomeMeasurement], minimum: int = 2) -> float:
    """Return the club-speed result."""
    return repeat_block_repeatability(measurements, "stock", minimum)["club_speed"]


def test_by_hand() -> None:
    # Means 1 and 4 of two shots: MSB = 2 * (1.5^2 + 1.5^2) / 1 = 9, MSW = 2.
    assert sd(blocks([[0.0, 2.0], [3.0, 5.0]])) == pytest.approx(3.0)
    # Equal means: MSB = 0 < MSW = 2, so (0 + 4) / (1 + 2) is the variance.
    assert sd(blocks([[0.0, 2.0], [0.0, 2.0]])) == pytest.approx(math.sqrt(4 / 3))


def test_the_level_of_a_golfer_or_an_epoch_is_not_noise() -> None:
    first = blocks([[0.0, 2.0], [3.0, 5.0]])
    for changes in ({"subject_id": "S02"}, {"epoch_id": "e2"}):
        second = blocks([[100.0, 102.0], [103.0, 105.0]], **changes)
        assert sd([*first, *second]) == pytest.approx(3.0)


def test_other_shafts_order_and_lone_blocks_do_not_matter() -> None:
    first = blocks([[0.0, 2.0], [3.0, 5.0]])
    other = blocks([[9.0, 1.0], [50.0, 70.0]], condition_id="soft", subject_id="S09")
    lone = blocks([[7.0, 90.0]], epoch_id="e9")
    assert sd([*other, *first[::-1], *lone]) == sd(first)


def test_refusals() -> None:
    first = blocks([[0.0, 2.0], [3.0, 5.0]])
    with pytest.raises(ContractError, match="2 repeat blocks"):
        sd(first, minimum=3)
    with pytest.raises(ContractError, match="0 repeat blocks"):
        sd(blocks([[0.0, 2.0]]))
    with pytest.raises(ContractError, match="no spread"):
        sd(blocks([[1.0, 1.0], [1.0, 1.0]]))
    with pytest.raises(ContractError, match="no block or epoch"):
        sd([shot("a"), shot("b")])


def test_block_drift_is_counted_and_pure_shot_noise_is_recovered() -> None:
    # Shots with SD 1 in blocks of 10. A block effect with SD 0.5 makes the
    # variance of a block mean 0.1 + 0.25, an effective per-shot variance of 3.5.
    rng = np.random.default_rng(17187)
    n_blocks, repeats = 12, 200
    found: dict[float, list[float]] = {0.0: [], 0.5: []}
    for drift, results in found.items():
        for _ in range(repeats):
            level = rng.normal(0.0, drift, (n_blocks, 1)) if drift else 0.0
            values = level + rng.normal(size=(n_blocks, 10))
            results.append(sd(blocks(values.tolist())) ** 2)
    # With drift the variance is 3.5 chi2(11)/11 except where pooled, which is
    # rare. The mean of 200 has relative SD sqrt(2/11/200); 99.9 % two-sided.
    band = stats.norm.ppf(0.9995) * math.sqrt(2 / 11 / repeats)
    assert statistics.fmean(found[0.5]) == pytest.approx(3.5, rel=band)
    # Without drift the estimate is at least the pooled one, so it can only be
    # conservative: its mean is not below the true variance of one.
    pooled_band = stats.norm.ppf(0.9995) * math.sqrt(2 / 119 / repeats)
    assert statistics.fmean(found[0.0]) >= 1.0 - pooled_band
