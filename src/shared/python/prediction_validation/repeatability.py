"""Shot-to-shot repeatability from calibration measurements (issue #17177).

The accuracy gate compares a model's error with the noise of the measured
changes. That noise level comes from calibration shots only: taking it from
held-out shots would let the held-out result set its own threshold.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable

from src.shared.python.prediction_validation.errors import (
    ContractError,
    SplitLeakError,
)
from src.shared.python.prediction_validation.measurement import (
    MIN_SHOTS_PER_CONDITION,
    OutcomeMeasurement,
    measurement_set_digest,
)
from src.shared.python.prediction_validation.vocabulary import SplitRole

__all__ = ["calibration_repeatability", "smallest_reference_count"]


def calibration_repeatability(
    measurements: Iterable[OutcomeMeasurement],
) -> dict[str, float]:
    """Return the pooled within-cell standard deviation of each quantity.

    A cell is one subject under one condition in one dataset; subject
    pseudonyms are only unique within a dataset. Sample variances are pooled
    with their degrees of freedom: ``sqrt(sum((n - 1) s^2) / sum(n - 1))``.
    Cells with a single shot carry no information and are skipped.

    Args:
        measurements: Calibration records, in any order.

    Returns:
        Standard deviation in SI units per quantity present.

    Raises:
        SplitLeakError: If any record is held out.
        ContractError: If there are no records, a shot is repeated, or a
            quantity has no cell with two shots or no spread at all.
    """
    records = tuple(measurements)
    leaked = [r.measurement_id for r in records if r.split_role is SplitRole.HELD_OUT]
    if leaked:
        raise SplitLeakError(
            f"repeatability must not use held-out measurements: {leaked[:5]}"
        )
    # Called for its refusals: an empty set, or a shot counted twice, which
    # would understate the spread.
    measurement_set_digest(records)
    cells: dict[str, dict[tuple[str, str, str], list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for record in records:
        cell = (record.dataset_id, record.subject_id, record.condition_id)
        cells[record.quantity][cell].append(record.value)
    return {
        quantity: _pooled_sd(quantity, cells[quantity].values())
        for quantity in sorted(cells)
    }


def smallest_reference_count(measurements: Iterable[OutcomeMeasurement]) -> int:
    """Return the fewest calibration shots behind any reference mean.

    A reference mean is the mean of one subject's shots of one quantity under one
    condition. Cells with too few shots for a mean are left out, as they are when
    changes are formed.

    Raises:
        ContractError: If no cell has enough shots.
    """
    counts = Counter((m.cell_id, m.quantity) for m in measurements)
    usable = [n for n in counts.values() if n >= MIN_SHOTS_PER_CONDITION]
    if not usable:
        raise ContractError("no calibration cell has enough shots for a mean")
    return min(usable)


def _pooled_sd(quantity: str, cells: Iterable[list[float]]) -> float:
    # Sorted so that rounding, and hence the result, ignores record order.
    repeated = sorted(
        sorted(cell) for cell in cells if len(cell) >= MIN_SHOTS_PER_CONDITION
    )
    if not repeated:
        raise ContractError(
            f"{quantity}: no subject and condition has "
            f"{MIN_SHOTS_PER_CONDITION} calibration shots"
        )
    degrees = sum(len(cell) - 1 for cell in repeated)
    squares = math.fsum(statistics.variance(c) * (len(c) - 1) for c in repeated)
    if squares <= 0.0:
        raise ContractError(f"{quantity}: calibration shots show no spread")
    return math.sqrt(squares / degrees)
