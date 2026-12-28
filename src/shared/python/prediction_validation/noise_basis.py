"""What the noise of a paired study is made of, and when it is too large (#17175).

The accuracy limit and the interval width are multiples of the noise that the study's
own repeat blocks show, so whatever makes that noise larger loosens every gate. The
registered ceiling bounds it (:func:`noise_blockers`). Below the ceiling a reader has
to judge, and :func:`repeat_block_table` shows what there is to judge: the null change
of every repeat block, where one outlying block is visible, and how many shots each of
its visits lost, where a pattern of exclusions is. :func:`ceiling_comparison` puts every
ceiling beside the noise of the study, where one entered in another unit stands out.

:func:`pilot_basis` computes the ceilings from repeat blocks of a pilot.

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
from src.shared.python.prediction_validation.noise_ceilings import (
    MAX_CEILING_FACTOR,
    NoiseCeilingBasis,
    familiar,
    require_ceiling_factor,
)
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
    "ceiling_comparison",
    "joined_reasons",
    "noise_blockers",
    "noise_floor_lines",
    "null_change_sd",
    "pilot_basis",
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


def _pilot_shots(
    plan: StudyPlan,
    preregistration: PreRegistration,
    manifest: StudyDataManifest,
    records: StudyRecords,
) -> tuple[OutcomeMeasurement, ...]:
    """Return the valid calibration records of a file that needs no signed plan."""
    records.require_measured()
    visits = check_study_records(
        plan, preregistration, manifest, records, SplitRole.CALIBRATION
    )
    return tuple(m for visit in visits.values() for m in visit.values)


def _pilot_shortfalls(
    plan: StudyPlan,
    preregistration: PreRegistration,
    manifest: StudyDataManifest,
    shots: Sequence[OutcomeMeasurement],
) -> dict[str, str]:
    """Return which quantities lost too many repeat blocks, with the counts.

    The minimum degrees of freedom and the yield are those that the pre-registration
    asks of a study.
    """
    quantities, rules = preregistration.scored_quantities, preregistration.paired_study
    minimum = rules.min_null_change_degrees_of_freedom
    few = {}
    for quantity in quantities:
        found = len(null_changes(plan, shots, quantity))
        if found < minimum:
            few[quantity] = (
                f"{quantity}: {found} of {len(plan.repeat_blocks)} planned repeat "
                f"blocks gave a null change, but the registered minimum is {minimum}"
            )
    return joined_reasons(
        few,
        repeat_block_shortfalls(
            plan, shots, manifest, quantities, rules.min_repeat_block_yield
        ),
    )


def _pilot_noise(
    plan: StudyPlan, shots: Sequence[OutcomeMeasurement], quantities: Sequence[str]
) -> dict[str, tuple[float, int]]:
    """Return the noise of every quantity with its degrees of freedom."""
    noise = {}
    for quantity in quantities:
        changes = null_changes(plan, shots, quantity)
        if len(changes) < MIN_FREEDOM_FLOOR:
            raise ContractError(f"{quantity}: fewer than two null changes")
        noise[quantity] = null_change_sd(changes), len(changes)
    return noise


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
    shots = _pilot_shots(plan, preregistration, manifest, records)
    quantities = preregistration.scored_quantities
    ceilings = preregistration.paired_study.max_noise_sd
    lines = ["standard deviation of a null change, from the repeat blocks:"]
    for quantity, (noise, freedom) in _pilot_noise(plan, shots, quantities).items():
        unit, ceiling = SCORED_QUANTITIES[quantity], ceilings[quantity]
        lines.append(
            f"{quantity}: {familiar(noise, unit)}, {freedom} degrees of freedom, "
            "ceiling " + ("not decided" if ceiling is None else familiar(ceiling, unit))
        )
    short = _pilot_shortfalls(plan, preregistration, manifest, shots)
    if short:
        lines += ["too few repeat blocks for a noise ceiling:", *short.values()]
    basis = repeat_block_basis(plan, shots, manifest, quantities)
    return [
        *lines,
        f"records digest: {records.digest()}",
        "",
        *repeat_block_table(basis),
    ]


def _design(plan: StudyPlan) -> dict[str, object]:
    """Return what of a plan the noise of a measured change depends on."""
    reference = next(
        s.bench_record_digest
        for s in plan.shafts
        if s.shaft_id == plan.reference_shaft_id
    )
    return {
        "reference shaft and bench record": (plan.reference_shaft_id, reference),
        "golfers": tuple(sorted(plan.golfers)),
        "instruments": tuple(sorted(i.instrument_id for i in plan.instruments)),
        "scored shots per visit": plan.scored_shots_per_shaft,
    }


def pilot_basis(
    pilot: StudyPlan,
    preregistration: PreRegistration,
    manifest: StudyDataManifest,
    records: StudyRecords,
    *,
    study: StudyPlan,
    factor: float,
) -> tuple[NoiseCeilingBasis, dict[str, int]]:
    """Return ceilings of ``factor`` times the noise of a pilot, with its freedom.

    Args:
        pilot: Plan of the pilot; a draft suffices.
        preregistration: Rules with the ranges the pilot is read against.
        manifest: Data manifest of the pilot.
        records: Calibration records of the pilot.
        study: Plan of the study that the ceilings are for.
        factor: The owner's ratio of a ceiling to the noise.

    Raises:
        PredictionValidationError: If the pilot is the study itself, has another
            golfer, instrument, reference shaft or number of shots, lost more repeat
            blocks than the pre-registration allows a study, or as
            :func:`noise_floor_lines`.
    """
    factor = require_ceiling_factor(factor)
    if pilot.study_id == study.study_id:
        raise ContractError(
            "the pilot has the study id of the study itself; the noise ceilings must "
            "come from data that are not part of the study"
        )
    planned, own = _design(study), _design(pilot)
    other = [name for name, value in planned.items() if own[name] != value]
    if other:
        stated = "; ".join(f"{n}: {own[n]}, study {planned[n]}" for n in other)
        raise ContractError(
            f"the pilot differs from the study in {stated}. Its noise says nothing "
            "about this study"
        )
    shots = _pilot_shots(pilot, preregistration, manifest, records)
    short = _pilot_shortfalls(pilot, preregistration, manifest, shots)
    if short:
        raise ContractError(
            f"the pilot has too few repeat blocks for a noise ceiling: "
            f"{'; '.join(short.values())}"
        )
    noise = _pilot_noise(pilot, shots, preregistration.scored_quantities)
    return (
        NoiseCeilingBasis.from_pilot(
            {name: sd for name, (sd, _) in noise.items()}, factor, records.digest()
        ),
        {name: freedom for name, (_, freedom) in noise.items()},
    )


def ceiling_comparison(
    basis: Sequence[RepeatBlockBasis], ceilings: Mapping[str, float | None]
) -> list[str]:
    """Return every ceiling beside the noise of this study's repeat blocks.

    It uses calibration data alone, so it can be read before the seal is sent.

    Args:
        basis: Result of :func:`repeat_block_basis`.
        ceilings: Registered ceilings.
    """
    lines = ["noise of this study beside the registered ceiling:"]
    for name in dict.fromkeys(item.quantity for item in basis):
        changes = [
            item.change
            for item in basis
            if item.quantity == name and item.change is not None
        ]
        ceiling, unit = ceilings[name], SCORED_QUANTITIES[name]
        if not changes or ceiling is None:
            lines.append(f"{name}: no noise or no ceiling")
            continue
        noise = math.sqrt(math.fsum(change**2 for change in changes) / len(changes))
        ratio = ceiling / noise if noise else math.inf
        line = (
            f"{name}: noise {familiar(noise, unit)}, ceiling "
            f"{familiar(ceiling, unit)}, {ratio:.3g} times the noise"
        )
        if ratio > MAX_CEILING_FACTOR:
            line += (
                f". CHECK THIS CEILING: above {MAX_CEILING_FACTOR:g} times the noise "
                "it stops nothing; was it entered in another unit?"
            )
        lines.append(line)
    return lines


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
