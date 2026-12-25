"""Noise of a paired study, from its own repeat blocks (epic #17175, MPL-12).

A repeat block holds two visits to the reference shaft. The change between them is
formed exactly like a scored change: inside one block, over the first planned
number of valid shots of each visit, and only if
:func:`~.comparability.exclusion_code` lets the pair stand. Its true value is zero,
and whatever the shots of a block share cancels in it as it does in a scored change.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from src.shared.python.prediction_validation.comparability import (
    ExclusionCode,
    PairMetadata,
    VisitMetadata,
    exclusion_code,
)
from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.measurement import OutcomeMeasurement
from src.shared.python.prediction_validation.repeat_blocks import (
    NullChange,
    NullChangeNoise,
    null_change_repeatability,
    repeat_block_repeatability,
)
from src.shared.python.prediction_validation.study_plan import (
    BlockPlan,
    Observation,
    StudyPlan,
)
from src.shared.python.prediction_validation.study_records import (
    StudyDataManifest,
    listed,
)
from src.shared.python.prediction_validation.vocabulary import PredictionStatus

__all__ = [
    "LostRepeatBlock",
    "admitted_losses",
    "lost_repeat_blocks",
    "null_changes",
    "repeat_block_shortfalls",
    "study_noise",
]

_MIN_PARTNERS = 2


@dataclass(frozen=True)
class LostRepeatBlock:
    """A planned repeat block that gave no null change for one quantity.

    Attributes:
        block_id: The block.
        quantity: Quantity it gave no null change for.
        code: Why its two visits do not make a pair.
        rules: Registered exclusion rules that the data manifest states for its shots
            and this quantity, sorted.
    """

    block_id: str
    quantity: str
    code: ExclusionCode
    rules: tuple[str, ...]


def _shots_by_id(
    calibration: Sequence[OutcomeMeasurement], quantity: str
) -> dict[str, OutcomeMeasurement]:
    return {m.shot_id: m for m in calibration if m.quantity == quantity}


def _valid_shots(
    plan: StudyPlan,
    block: BlockPlan,
    visit: int,
    found: Mapping[str, OutcomeMeasurement],
) -> tuple[OutcomeMeasurement, ...]:
    """Return the shots of one visit that have a value, in the order they were hit."""
    ids = block.shot_ids(plan.reference_shaft_id, visit)
    return tuple(found[shot] for shot in ids if shot in found)


def _exclusion(
    plan: StudyPlan, block: BlockPlan, visits: Sequence[Sequence[OutcomeMeasurement]]
) -> ExclusionCode | None:
    """Return why the rules of a scored pair refuse these two visits, or ``None``.

    A null change needs no prediction. A quantity that the instrument derives keeps
    its noise, because its limits have to exist although none of its pairs is scored.
    """
    instrument = plan.instrument_of(block).instrument_id
    first, second = (
        VisitMetadata(
            n_valid=len(shots),
            is_ambiguous=False,  # refused for calibration data
            epoch_id=str(shots[0].epoch_id) if shots else block.epoch_id,
            instrument_id=str(shots[0].instrument_id) if shots else instrument,
        )
        for shots in visits
    )
    return exclusion_code(
        PairMetadata(
            receipt_status=PredictionStatus.PREDICTED,
            has_bench_record=True,  # a plan has one for every shaft
            observation=Observation.DIRECT,
            epoch_id=block.epoch_id,
            instrument_id=instrument,
            shots_needed=plan.scored_shots_per_shaft,
            reference=first,
            held_out=second,
        )
    )


def null_changes(
    plan: StudyPlan, calibration: Sequence[OutcomeMeasurement], quantity: str
) -> tuple[NullChange, ...]:
    """Return the second visit minus the first for every usable repeat block.

    Args:
        plan: Study plan.
        calibration: Valid calibration records.
        quantity: Quantity to compare.
    """
    found = _shots_by_id(calibration, quantity)
    needed = plan.scored_shots_per_shaft
    changes = []
    for block in plan.repeat_blocks:
        first, second = (_valid_shots(plan, block, visit, found) for visit in (0, 1))
        if _exclusion(plan, block, (first, second)) is None:
            before, after = (
                statistics.fmean(shot.value for shot in shots[:needed])
                for shots in (first, second)
            )
            changes.append(
                NullChange(quantity, block.block_id, after - before, needed, needed)
            )
    return tuple(changes)


def lost_repeat_blocks(
    plan: StudyPlan,
    calibration: Sequence[OutcomeMeasurement],
    manifest: StudyDataManifest,
    quantity: str,
) -> tuple[LostRepeatBlock, ...]:
    """Return every planned repeat block that :func:`null_changes` leaves out.

    Args:
        plan: Study plan.
        calibration: Valid calibration records.
        manifest: Data manifest, which states the excluded shots.
        quantity: Quantity to look at.
    """
    found = _shots_by_id(calibration, quantity)
    stated = {
        (item.shot_id, item.rule)
        for item in manifest.exclusions
        if item.quantity in (None, quantity)
    }
    lost = []
    for block in plan.repeat_blocks:
        visits = [_valid_shots(plan, block, visit, found) for visit in (0, 1)]
        code = _exclusion(plan, block, visits)
        if code is not None:
            shots = {
                shot
                for visit in (0, 1)
                for shot in block.shot_ids(plan.reference_shaft_id, visit)
            }
            rules = tuple(sorted({rule for shot, rule in stated if shot in shots}))
            lost.append(LostRepeatBlock(block.block_id, quantity, code, rules))
    return tuple(lost)


def admitted_losses(planned: int, min_yield: float) -> int:
    """Return how many of ``planned`` repeat blocks may give no null change."""
    kept = range(planned, -1, -1)
    return sum(blocks / planned >= min_yield for blocks in kept if blocks < planned)


def repeat_block_shortfalls(
    plan: StudyPlan,
    calibration: Sequence[OutcomeMeasurement],
    manifest: StudyDataManifest,
    quantities: Sequence[str],
    min_yield: float,
) -> dict[str, str]:
    """Return why the noise of a quantity rests on too few of its repeat blocks.

    The calibration values are known when the exclusions are written, so whoever
    writes them could leave out the calm blocks: the noise would look larger and the
    accuracy limit and the intervals would be wider than they should be.

    Args:
        plan: Study plan.
        calibration: Valid calibration records.
        manifest: Data manifest.
        quantities: Scored quantities.
        min_yield: Registered share of the planned repeat blocks.
    """
    planned = max(len(plan.repeat_blocks), 1)
    shortfalls = {}
    for quantity in quantities:
        lost = lost_repeat_blocks(plan, calibration, manifest, quantity)
        if len(lost) > admitted_losses(planned, min_yield):
            shortfalls[quantity] = (
                f"{quantity}: less than the registered share {min_yield:g} of the "
                "planned repeat blocks gave a null change; without one: "
                f"{listed(item.block_id for item in lost)}"
            )
    return shortfalls


def _between_blocks(
    plan: StudyPlan, calibration: Sequence[OutcomeMeasurement], quantity: str
) -> dict[str, float] | None:
    """Return what the retired rule gives for the first visits, or ``None``.

    It needs two blocks of one golfer and epoch, which this rung does not ask for.
    """
    found = _shots_by_id(calibration, quantity)
    shots = [
        shot
        for block in plan.repeat_blocks
        for shot in _valid_shots(plan, block, 0, found)
    ]
    try:
        reference = plan.reference_shaft_id
        return dict(repeat_block_repeatability(shots, reference, _MIN_PARTNERS))
    except ContractError:
        return None


def study_noise(
    plan: StudyPlan,
    calibration: Sequence[OutcomeMeasurement],
    min_degrees_of_freedom: int,
) -> dict[str, NullChangeNoise]:
    """Return the noise of a measured change by quantity, from the repeat blocks.

    Args:
        plan: Study plan.
        calibration: Valid calibration records.
        min_degrees_of_freedom: Registered minimum per quantity. A repeat block that
            lost too many shots gives none, so plan more blocks than that.

    Raises:
        ContractError: If a quantity has fewer usable repeat blocks than registered,
            or its null changes show no spread.
    """
    noise: dict[str, NullChangeNoise] = {}
    for quantity in sorted({m.quantity for m in calibration}):
        changes = null_changes(plan, calibration, quantity)
        if not changes:
            raise ContractError(
                f"{quantity}: no repeat block has two valid visits to the reference "
                f"shaft, the pre-registration asks for {min_degrees_of_freedom}"
            )
        between = _between_blocks(plan, calibration, quantity)
        noise |= null_change_repeatability(
            changes, min_degrees_of_freedom, between_block_sd=between
        )
    return noise
