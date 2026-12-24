"""Noise of a measured change, from same-shaft repeat blocks (MPL-12).

The reference shaft is hit in several calibration blocks of one epoch. The true
change between two such blocks is zero, so the spread of their means shows what a
measured change looks like without any effect: shot noise, drift and fatigue.

The result is an effective per-shot standard deviation: a mean of ``n`` shots has
standard error ``sd / sqrt(n)``. It is known before held-out data is read, so
receipts and accuracy limits use the same number. Drift that both shafts of a
scored block share cancels in the measured change but not here, so the noise can
be overstated, never understated, by slow drift.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.measurement import (
    MIN_SHOTS_PER_CONDITION,
    OutcomeMeasurement,
)

__all__ = ["repeat_block_repeatability"]

#: Shot values per block of one golfer and epoch.
_Group = dict[str, list[float]]


def repeat_block_repeatability(
    measurements: Iterable[OutcomeMeasurement],
    reference_shaft_id: str,
    min_repeat_blocks: int,
) -> Mapping[str, float]:
    """Return the effective per-shot standard deviation by quantity.

    With block means ``m_b`` of ``n_b`` shots, the mean square between the blocks
    of one golfer and epoch, pooled over golfers and epochs, estimates the
    variance. When it is below the mean square within blocks, the two are pooled,
    which is the restricted-maximum-likelihood answer that blocks add nothing.

    Args:
        measurements: Calibration records. Those of other shafts, and blocks
            without a second block of the same golfer and epoch, are ignored.
        reference_shaft_id: Condition id of the reference shaft.
        min_repeat_blocks: Registered minimum of repeat blocks per quantity.

    Raises:
        ContractError: If a record has no block or epoch, or a quantity has too
            few repeat blocks or no spread.
    """
    groups: dict[str, dict[tuple[str, ...], _Group]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    quantities = set()
    for item in measurements:
        quantities.add(item.quantity)
        if item.condition_id != reference_shaft_id:
            continue
        if item.block_id is None or item.epoch_id is None:
            raise ContractError(f"{item.measurement_id} has no block or epoch")
        key = (item.dataset_id, item.subject_id, item.epoch_id)
        groups[item.quantity][key][item.block_id].append(item.value)
    return {
        quantity: _effective_sd(
            quantity, list(groups[quantity].values()), min_repeat_blocks
        )
        for quantity in sorted(quantities)
    }


def _effective_sd(quantity: str, groups: Sequence[_Group], minimum: int) -> float:
    # Sorted so that rounding, and hence the result, ignores record order.
    usable = [
        sorted(sorted(v) for v in group.values() if len(v) >= MIN_SHOTS_PER_CONDITION)
        for group in groups
    ]
    usable = sorted(blocks for blocks in usable if len(blocks) >= 2)
    n_blocks = sum(len(blocks) for blocks in usable)
    if n_blocks < max(minimum, 2):
        raise ContractError(
            f"{quantity}: {n_blocks} repeat blocks on the reference shaft, the "
            f"pre-registration asks for {minimum}"
        )
    between = math.fsum(_between_squares(blocks) for blocks in usable)
    shots = [shots for blocks in usable for shots in blocks]
    within = math.fsum(statistics.variance(v) * (len(v) - 1) for v in shots)
    between_freedom = n_blocks - len(usable)
    within_freedom = sum(len(v) - 1 for v in shots)
    variance = between / between_freedom
    if variance < within / within_freedom:
        variance = (between + within) / (between_freedom + within_freedom)
    if variance <= 0.0:
        raise ContractError(f"{quantity}: repeat blocks show no spread")
    return math.sqrt(variance)


def _between_squares(blocks: Sequence[Sequence[float]]) -> float:
    """Return the weighted squares of block means about their common mean."""
    total = sum(len(shots) for shots in blocks)
    centre = math.fsum(value for shots in blocks for value in shots) / total
    return math.fsum(
        len(shots) * (statistics.fmean(shots) - centre) ** 2 for shots in blocks
    )
