"""Noise of a measured change, from same-shaft repeat blocks (MPL-12).

The reference shaft is hit in several calibration blocks of one epoch. The true
change between two such blocks is zero, so the spread of their means shows what a
measured change looks like without any effect: shot noise, drift and fatigue.

The result is an effective per-shot standard deviation: a mean of ``n`` shots has
standard error ``sd / sqrt(n)``. It is known before held-out data is read, so
receipts and accuracy limits use the same number. Drift that both shafts of a
scored block share cancels in the measured change but not here, so the noise can
be overstated, never understated, by slow drift.

:func:`null_change_repeatability` avoids that. It takes changes measured *inside*
repeat blocks, between two visits to the same shaft. Their true value is zero, and
whatever a block's shots share cancels in them exactly as in a scored change.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.measurement import (
    MIN_SHOTS_PER_CONDITION,
    OutcomeMeasurement,
)
from src.shared.python.prediction_validation.vocabulary import (
    ContractRecord,
    is_scorable_quantity,
    require_count,
    require_finite,
    require_positive,
    require_text,
)

__all__ = [
    "NullChange",
    "NullChangeNoise",
    "null_change_repeatability",
    "repeat_block_repeatability",
]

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


@dataclass(frozen=True)
class NullChange(ContractRecord):
    """Measured change between two visits to one shaft inside one repeat block.

    Attributes:
        quantity: Scored quantity.
        block_id: Repeat block, unique over all golfers and datasets of a study.
        change: Mean of the second visit minus mean of the first, in SI units.
        n_first: Shots averaged in the first visit.
        n_second: Shots averaged in the second visit.
    """

    quantity: str
    block_id: str
    change: float
    n_first: int
    n_second: int

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        _require_quantity(self.quantity)
        require_text(self.block_id, "block_id")
        self._normalise(
            change=require_finite(self.change, "change"),
            n_first=require_count(self.n_first, "n_first", MIN_SHOTS_PER_CONDITION),
            n_second=require_count(self.n_second, "n_second", MIN_SHOTS_PER_CONDITION),
        )

    @property
    def per_shot_square(self) -> float:
        """Estimate of the effective per-shot variance from this change alone."""
        return self.change**2 / (1.0 / self.n_first + 1.0 / self.n_second)


@dataclass(frozen=True)
class NullChangeNoise(ContractRecord):
    """Noise of one quantity as its null changes show it.

    Attributes:
        quantity: Scored quantity.
        repeatability_sd: Effective per-shot standard deviation: a change between
            means of ``a`` and ``b`` shots has standard error
            ``sd * sqrt(1 / a + 1 / b)``.
        degrees_of_freedom: Of that estimate; one per repeat block.
        between_block_ratio: The between-block estimate of the same number over
            this one, or ``None`` if it was not given. About one without offsets
            between blocks; it says how much :func:`repeat_block_repeatability`
            would have loosened the gates. It is a diagnostic, not a gate.
    """

    quantity: str
    repeatability_sd: float
    degrees_of_freedom: int
    between_block_ratio: float | None

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        _require_quantity(self.quantity)
        self._normalise(
            repeatability_sd=require_positive(
                self.repeatability_sd, "repeatability_sd"
            ),
            degrees_of_freedom=require_count(
                self.degrees_of_freedom, "degrees_of_freedom", 1
            ),
        )
        if self.between_block_ratio is not None:
            self._normalise(
                between_block_ratio=require_positive(
                    self.between_block_ratio, "between_block_ratio"
                )
            )


def _require_quantity(name: str) -> None:
    if not is_scorable_quantity(name):
        raise ContractError(f"{name!r} is not a scored quantity")


def null_change_repeatability(
    changes: Iterable[NullChange],
    min_degrees_of_freedom: int,
    *,
    between_block_sd: Mapping[str, float] | None = None,
) -> Mapping[str, NullChangeNoise]:
    """Return the noise of a measured change from changes that are truly zero.

    With null changes ``d_i`` between visits of ``a_i`` and ``b_i`` shots, the
    variance per shot is the mean of ``d_i**2 / (1 / a_i + 1 / b_i)``. The mean
    of the null changes is known to be zero and is therefore not estimated:

    - every block gives one degree of freedom, however the blocks are spread over
      golfers and epochs;
    - a systematic difference between a first and a second visit counts as noise.
      That is right where the scored blocks are counterbalanced, because the same
      effect then enters their changes with either sign.

    For independent normal changes, ``degrees_of_freedom * sd**2`` over the true
    variance is chi-squared, so intervals need
    :func:`~.gate_statistics.student_t_variates`.

    Drift between the visits of a block is counted for the shot counts and the
    spacing the repeat blocks have. It fits scored changes only if their visits
    are as long and as far apart.

    Args:
        changes: One per repeat block and quantity, from calibration data.
        min_degrees_of_freedom: Registered minimum per quantity.
        between_block_sd: Result of :func:`repeat_block_repeatability` for the
            same blocks, for the diagnostic ratio.

    Raises:
        ContractError: If there is no change, a block is counted twice, a
            quantity has too few changes or no spread, or ``between_block_sd``
            lacks a quantity.
    """
    minimum = require_count(min_degrees_of_freedom, "min_degrees_of_freedom", 1)
    squares: dict[str, dict[str, float]] = defaultdict(dict)
    for item in changes:
        if item.block_id in squares[item.quantity]:
            raise ContractError(f"{item.quantity}: {item.block_id} is counted twice")
        squares[item.quantity][item.block_id] = item.per_shot_square
    if not squares:
        raise ContractError("there is no null change to estimate the noise from")
    return {
        quantity: _null_noise(quantity, squares[quantity], minimum, between_block_sd)
        for quantity in sorted(squares)
    }


def _null_noise(
    quantity: str,
    squares: Mapping[str, float],
    minimum: int,
    between_block_sd: Mapping[str, float] | None,
) -> NullChangeNoise:
    count = len(squares)
    if count < minimum:
        raise ContractError(
            f"{quantity}: {count} null changes from repeat blocks, the "
            f"pre-registration asks for {minimum}"
        )
    # fsum is exact, so the result ignores the order of the blocks.
    deviation = math.sqrt(math.fsum(squares.values()) / count)
    if deviation <= 0.0:
        raise ContractError(f"{quantity}: null changes show no spread")
    ratio = None
    if between_block_sd is not None:
        if quantity not in between_block_sd:
            raise ContractError(f"between_block_sd lacks {quantity}")
        between = require_positive(between_block_sd[quantity], "between_block_sd")
        ratio = between / deviation
    return NullChangeNoise(quantity, deviation, count, ratio)
