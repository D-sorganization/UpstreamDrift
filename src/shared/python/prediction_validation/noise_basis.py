"""What the noise of a paired study is made of, and when it is too large (#17175).

The accuracy limit and the interval width are multiples of the noise that the study's
own repeat blocks show, so whatever makes that noise larger loosens every gate. The
registered ceiling bounds it (:func:`noise_blockers`). Below the ceiling a reader has
to judge, and :func:`repeat_block_table` shows what there is to judge: the null change
of every repeat block, where one outlying block is visible, and how many shots each of
its visits lost, where a pattern of exclusions is.

All of it comes from calibration data, which is known before the seal. Nothing here
looks at a held-out value.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.measurement import OutcomeMeasurement
from src.shared.python.prediction_validation.preregistration import (
    MIN_FREEDOM_FLOOR,
    PreRegistration,
)
from src.shared.python.prediction_validation.repeat_blocks import NullChange
from src.shared.python.prediction_validation.study_noise import (
    null_changes,
    repeat_block_shortfalls,
)
from src.shared.python.prediction_validation.study_plan import StudyPlan
from src.shared.python.prediction_validation.study_records import (
    StudyDataManifest,
    StudyRecords,
    check_study_records,
)
from src.shared.python.prediction_validation.vocabulary import (
    SCORED_QUANTITIES,
    SplitRole,
)

__all__ = [
    "RepeatBlockBasis",
    "joined_reasons",
    "noise_blockers",
    "noise_floor_lines",
    "null_change_sd",
    "repeat_block_basis",
    "repeat_block_table",
]

_VISITS: Final = (0, 1)


@dataclass(frozen=True)
class RepeatBlockBasis:
    """What one repeat block adds to the noise of one quantity.

    Attributes:
        block_id: The block.
        quantity: The quantity.
        change: Its null change in SI units, or ``None`` if it gave none.
        excluded: Shots that the data manifest excludes, by visit.
    """

    block_id: str
    quantity: str
    change: float | None
    excluded: tuple[int, int]


def repeat_block_basis(
    plan: StudyPlan,
    calibration: Sequence[OutcomeMeasurement],
    manifest: StudyDataManifest,
    quantities: Sequence[str],
) -> tuple[RepeatBlockBasis, ...]:
    """Return every planned repeat block for every quantity, in the order of the plan.

    Args:
        plan: Study plan.
        calibration: Valid calibration records.
        manifest: Data manifest, which states the excluded shots.
        quantities: Scored quantities.
    """
    basis = []
    for quantity in quantities:
        found = {
            c.block_id: c.change for c in null_changes(plan, calibration, quantity)
        }
        for block in plan.repeat_blocks:
            first, second = (
                sum(
                    manifest.excludes(shot, quantity)
                    for shot in block.shot_ids(plan.reference_shaft_id, visit)
                )
                for visit in _VISITS
            )
            change = found.get(block.block_id)
            basis.append(
                RepeatBlockBasis(block.block_id, quantity, change, (first, second))
            )
    return tuple(basis)


def null_change_sd(changes: Sequence[NullChange]) -> float:
    """Return the standard deviation of null changes, whose mean is known to be zero."""
    return math.sqrt(math.fsum(item.change**2 for item in changes) / len(changes))


def _ceiling_excesses(
    plan: StudyPlan,
    calibration: Sequence[OutcomeMeasurement],
    quantities: Sequence[str],
    ceilings: Mapping[str, float | None],
) -> dict[str, str]:
    """Return which quantities are noisier than registered, with the reason."""
    excesses = {}
    for quantity in quantities:
        changes = null_changes(plan, calibration, quantity)
        ceiling, unit = ceilings[quantity], SCORED_QUANTITIES[quantity]
        if ceiling is None:
            excesses[quantity] = f"{quantity}: no noise ceiling is registered"
        elif changes and (noise := null_change_sd(changes)) > ceiling:
            excesses[quantity] = (
                f"{quantity}: the standard deviation {noise:.4g} {unit} of its null "
                f"changes is above the registered ceiling {ceiling:g} {unit}, so every "
                "limit would be too loose"
            )
    return excesses


def joined_reasons(*reasons: Mapping[str, str]) -> dict[str, str]:
    """Return all reasons of every quantity in one text each."""
    joined: dict[str, str] = {}
    for mapping in reasons:
        for quantity, reason in mapping.items():
            before = joined.get(quantity)
            joined[quantity] = reason if before is None else f"{before}; {reason}"
    return joined


def noise_blockers(
    plan: StudyPlan,
    calibration: Sequence[OutcomeMeasurement],
    manifest: StudyDataManifest,
    preregistration: PreRegistration,
) -> dict[str, str]:
    """Return why the noise of a quantity cannot carry its limits, by quantity.

    Either too few of the planned repeat blocks gave a null change, or the null changes
    are larger than the registered ceiling admits.
    """
    quantities = preregistration.scored_quantities
    rules = preregistration.paired_study
    return joined_reasons(
        repeat_block_shortfalls(
            plan, calibration, manifest, quantities, rules.min_repeat_block_yield
        ),
        _ceiling_excesses(plan, calibration, quantities, rules.max_noise_sd),
    )


def noise_floor_lines(
    plan: StudyPlan,
    preregistration: PreRegistration,
    manifest: StudyDataManifest,
    records: StudyRecords,
) -> list[str]:
    """Return the noise of the repeat blocks of a calibration file, for a person.

    Raises:
        PredictionValidationError: If a record is held out, generated, missing,
            unplanned or implausible, or a quantity has too few null changes.
    """
    records.require_measured()
    visits = check_study_records(
        plan, preregistration, manifest, records, SplitRole.CALIBRATION
    )
    shots = tuple(m for visit in visits.values() for m in visit.values)
    quantities = preregistration.scored_quantities
    ceilings = preregistration.paired_study.max_noise_sd
    lines = ["standard deviation of a null change, from the repeat blocks:"]
    for quantity in quantities:
        changes = null_changes(plan, shots, quantity)
        if len(changes) < MIN_FREEDOM_FLOOR:
            raise ContractError(f"{quantity}: fewer than two null changes")
        unit, ceiling = SCORED_QUANTITIES[quantity], ceilings[quantity]
        lines.append(
            f"{quantity}: {null_change_sd(changes):.4g} {unit}, {len(changes)} degrees "
            "of freedom, ceiling "
            + ("not decided" if ceiling is None else f"{ceiling:g} {unit}")
        )
    basis = repeat_block_basis(plan, shots, manifest, quantities)
    return [*lines, "", *repeat_block_table(basis)]


def _cell(item: RepeatBlockBasis, *, hidden: bool) -> str:
    counts = f"({item.excluded[0]}, {item.excluded[1]})"
    if hidden:
        return f"blocked {counts}"
    return f"{'none' if item.change is None else format(item.change, '+.3g')} {counts}"


def repeat_block_table(
    basis: Sequence[RepeatBlockBasis], hidden: frozenset[str] = frozenset()
) -> list[str]:
    """Return a Markdown table with one row per repeat block.

    A cell holds the null change and, in brackets, the excluded shots of the first and
    of the second visit.

    Args:
        basis: Result of :func:`repeat_block_basis`.
        hidden: Quantities that are blocked, whose null changes are not shown.
    """
    quantities = list(dict.fromkeys(item.quantity for item in basis))
    rows: dict[str, list[str]] = {}
    for item in basis:
        cell = _cell(item, hidden=item.quantity in hidden)
        rows.setdefault(item.block_id, []).append(cell)
    head = [f"{name} [{SCORED_QUANTITIES[name]}]" for name in quantities]
    return [
        f"| Repeat Block | {' | '.join(head)} |",
        f"| --- |{' --- |' * len(quantities)}",
        *(f"| {block} | {' | '.join(cells)} |" for block, cells in rows.items()),
    ]
