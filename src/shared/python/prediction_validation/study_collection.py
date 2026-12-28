"""The collection log of a paired study and its data manifest (epic #17175).

The log is filled while data is collected and holds no measured value: for every
planned shot the epoch and instrument it was measured with, any exclusion decided
from instrument status or capture gates, and whether two records claim it. The
data manifest follows from it and from the raw export files, which are hashed
byte by byte and never parsed.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.fill_in import (
    IDENTITY_COLUMNS,
    FillInRow,
    PlannedShot,
    cell_error,
    check_identity,
    fill_in_text,
    identity_cells,
    planned_shots,
    read_fill_in,
)
from src.shared.python.prediction_validation.preregistration import PreRegistration
from src.shared.python.prediction_validation.study_plan import StudyPlan
from src.shared.python.prediction_validation.study_records import (
    MISSING_QUANTITY,
    SHOT_EXCLUSION_RULES,
    RawExport,
    RelocatedVisit,
    ShotExclusion,
    StudyDataManifest,
    check_data_manifest,
)

__all__ = [
    "LOG_COLUMNS",
    "collection_log_text",
    "data_manifest_from",
    "hashed_exports",
]

_PLACE: Final = ("epoch_id", "instrument_id")
_DEVIATION: Final = ("excluded_rule", "missing_quantities", "ambiguous")
LOG_COLUMNS: Final = (*IDENTITY_COLUMNS, *_PLACE, *_DEVIATION)
#: Rules that remove a whole shot.
_SHOT_RULES: Final = tuple(sorted(SHOT_EXCLUSION_RULES - {MISSING_QUANTITY}))
_LIST_SEPARATOR: Final = ";"
_CHUNK_BYTES: Final = 1 << 20


def collection_log_text(plan: StudyPlan) -> str:
    """Return the empty log: every planned shot with its planned epoch."""
    instruments = {
        block.block_id: plan.instrument_of(block).instrument_id for block in plan.blocks
    }
    rows = (
        identity_cells(shot)
        | {
            "epoch_id": shot.block.epoch_id,
            "instrument_id": instruments[shot.block.block_id],
        }
        for shot in planned_shots(plan)
    )
    return fill_in_text(LOG_COLUMNS, rows)


def hashed_exports(directory: Path) -> tuple[RawExport, ...]:
    """Return the name and SHA-256 of every file in ``directory``, unparsed.

    Files whose names start with a dot, which file managers add, are left out.

    Raises:
        ContractError: If there is no export or there is a subdirectory, which
            the exports of a data manifest cannot name.
        OSError: If a file cannot be read.
    """
    exports = []
    for path in sorted(directory.iterdir()):
        if path.name.startswith("."):
            continue
        if not path.is_file():
            raise ContractError(f"{path} is not a file; put every export in one folder")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(_CHUNK_BYTES):
                digest.update(chunk)
        exports.append(RawExport(path.name, digest.hexdigest()))
    if not exports:
        raise ContractError(f"{directory} holds no raw export")
    return tuple(exports)


def _logged_rows(path: Path, plan: StudyPlan) -> list[tuple[FillInRow, PlannedShot]]:
    """Return one row for every planned shot, matched to it."""
    shots = {shot.shot_id: shot for shot in planned_shots(plan)}
    found: dict[str, tuple[FillInRow, PlannedShot]] = {}
    for row in read_fill_in(path, LOG_COLUMNS):
        name = row.cells["shot_id"]
        if name not in shots:
            problem = f"the plan does not contain shot {name!r}"
            raise cell_error(path, row.number, "shot_id", problem)
        if name in found:
            raise cell_error(path, row.number, "shot_id", f"{name} is entered twice")
        check_identity(path, row, shots[name])
        found[name] = (row, shots[name])
    absent = [name for name in shots if name not in found]
    if absent:
        raise ContractError(f"{path} has no row for shot {absent[0]} of the plan")
    return list(found.values())


def _exclusions(
    path: Path, row: FillInRow, shot: str, quantities: Sequence[str]
) -> list[ShotExclusion]:
    rule, missing = row.cells["excluded_rule"], row.cells["missing_quantities"]
    if rule and rule not in _SHOT_RULES:
        problem = f"{rule!r} is not one of {list(_SHOT_RULES)}"
        raise cell_error(path, row.number, "excluded_rule", problem)
    names = missing.split(_LIST_SEPARATOR) if missing else []
    if rule and names:
        problem = f"the whole shot is excluded by {rule}; leave this blank"
        raise cell_error(path, row.number, "missing_quantities", problem)
    if set(names) - set(quantities) or len(set(names)) != len(names):
        problem = (
            f"{missing!r} must list scored quantities once each, separated by "
            f"{_LIST_SEPARATOR!r}: {list(quantities)}"
        )
        raise cell_error(path, row.number, "missing_quantities", problem)
    if rule:
        return [ShotExclusion(shot, None, rule)]
    return [ShotExclusion(shot, name, MISSING_QUANTITY) for name in names]


def _place(path: Path, row: FillInRow) -> tuple[str, str]:
    for column in _PLACE:
        if not row.cells[column].strip():
            raise cell_error(path, row.number, column, "blank")
    return row.cells["epoch_id"], row.cells["instrument_id"]


def data_manifest_from(
    plan: StudyPlan,
    preregistration: PreRegistration,
    log: Path,
    export_directory: Path,
) -> StudyDataManifest:
    """Return the data manifest of a filled collection log and the raw exports.

    A scored visit whose kept shots state another epoch or instrument than the
    plan's becomes a relocated visit.

    Raises:
        ContractError: If the log is incomplete or malformed, a visit was
            measured in two places, or the library refuses what it states.
        OSError: If a file cannot be read.
    """
    exclusions: list[ShotExclusion] = []
    ambiguous: list[str] = []
    places: dict[tuple[str, str, int], tuple[str, str]] = {}
    planned: dict[tuple[str, str, int], tuple[str, str]] = {}
    for row, shot in _logged_rows(log, plan):
        if shot.warm_up:
            for column in _DEVIATION:
                if row.cells[column]:
                    problem = "a warm-up shot is dropped anyway; leave this blank"
                    raise cell_error(log, row.number, column, problem)
            continue
        exclusions += _exclusions(
            log, row, shot.shot_id, preregistration.scored_quantities
        )
        if row.cells["ambiguous"] not in ("", "yes"):
            problem = f"{row.cells['ambiguous']!r} must be 'yes' or blank"
            raise cell_error(log, row.number, "ambiguous", problem)
        if row.cells["ambiguous"]:
            ambiguous.append(shot.shot_id)
        visit = (shot.block.block_id, shot.shaft_id, shot.visit)
        place = _place(log, row)
        if places.setdefault(visit, place) != place:
            problem = f"the other shots of this visit say {places[visit]}"
            raise cell_error(log, row.number, "epoch_id", problem)
        instrument = plan.instrument_of(shot.block).instrument_id
        planned[visit] = (shot.block.epoch_id, instrument)
    manifest = StudyDataManifest(
        plan_digest=plan.body_digest(),
        exports=hashed_exports(export_directory),
        exclusions=tuple(exclusions),
        relocated_visits=tuple(
            RelocatedVisit(block, shaft, *place)
            for (block, shaft, visit), place in places.items()
            if place != planned[block, shaft, visit]
        ),
        ambiguous_shots=tuple(ambiguous),
    )
    check_data_manifest(plan, preregistration, manifest)
    return manifest
