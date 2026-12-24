"""Measured values of a paired study as CSV fill-in files (epic #17175, MPL-12).

One file per split role, one row per planned shot, one column per scored quantity
and per registered kinematic feature, with its unit in the column name. The reader
gives the :class:`~.study_records.StudyRecords` that sealing and scoring take.

A value that does not exist is entered as :data:`EXCLUDED`. The exclusion itself
is the one of the data manifest, written before sealing from the collection log:
the marker and the manifest must agree, shot by shot and quantity by quantity.

Which shots a file holds is checked before any value is parsed, so a held-out
file offered as calibration data is refused without reading it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Final, NamedTuple

from src.shared.python.prediction_validation.fill_in import (
    IDENTITY_COLUMNS,
    FillInRow,
    PlannedShot,
    cell_error,
    check_identity,
    fill_in_text,
    identity_cells,
    parse_number,
    planned_shots,
    read_fill_in,
)
from src.shared.python.prediction_validation.measurement import OutcomeMeasurement
from src.shared.python.prediction_validation.plausible_values import (
    PlausibleRange,
    range_problem,
    remedy_for,
)
from src.shared.python.prediction_validation.preregistration import PreRegistration
from src.shared.python.prediction_validation.study_plan import StudyPlan
from src.shared.python.prediction_validation.study_records import (
    StudyDataManifest,
    StudyRecords,
)
from src.shared.python.prediction_validation.vocabulary import (
    SCORED_QUANTITIES,
    SplitRole,
)

__all__ = [
    "EXCLUDED",
    "SOURCE_COLUMNS",
    "read_shot_files",
    "shot_columns",
    "shot_file_text",
]

#: Cell of a value the data manifest excludes.
EXCLUDED: Final = "excluded"
#: Where a row's values come from.
SOURCE_COLUMNS: Final = ("raw_export", "dataset_id", "rights_status")
_CAPTURE: Final = "capture_not_admitted"


class _Row(NamedTuple):
    path: Path
    row: FillInRow
    shot: PlannedShot


class _Bound(NamedTuple):
    """What a filled cell of one column may hold."""

    name: str
    unit: str
    allowed: PlausibleRange
    remedy: str


def _bounds(preregistration: PreRegistration, role: SplitRole) -> dict[str, _Bound]:
    """Return the registered range of every value column."""
    rule, remedy = preregistration.kinematic_regression, remedy_for(role)
    return {
        f"{name} [{units[name]}]": _Bound(name, units[name], ranges[name], remedy)
        for units, ranges in (
            (SCORED_QUANTITIES, preregistration.plausible_ranges),
            (rule.feature_units, rule.feature_ranges),
        )
        for name in ranges
    }


def _plausible_number(
    path: Path, row: FillInRow, column: str, bounds: Mapping[str, _Bound]
) -> float:
    """Return the number of one cell; refuse one outside its registered range."""
    value = parse_number(path, row, column)
    name, unit, allowed, remedy = bounds[column]
    problem = range_problem(name, value, unit, allowed, remedy)
    if problem is not None:
        raise cell_error(path, row.number, column, problem)
    return value


def _columns(names: Sequence[str], units: Mapping[str, str]) -> dict[str, str]:
    """Return ``{name: column}`` with the unit of every name."""
    return {name: f"{name} [{units[name]}]" for name in names}


def shot_columns(preregistration: PreRegistration) -> tuple[str, ...]:
    """Return the columns of a shot file under ``preregistration``."""
    rule = preregistration.kinematic_regression
    return (
        *IDENTITY_COLUMNS,
        *SOURCE_COLUMNS,
        *_columns(preregistration.scored_quantities, SCORED_QUANTITIES).values(),
        *_columns(rule.features, rule.feature_units).values(),
    )


def shot_file_text(
    plan: StudyPlan,
    preregistration: PreRegistration,
    role: SplitRole,
    *,
    dataset_id: str,
    rights_status: str,
) -> str:
    """Return the empty fill-in file of one split role. It holds no measurement."""
    stated = {"dataset_id": dataset_id, "rights_status": rights_status}
    rows = (identity_cells(shot) | stated for shot in planned_shots(plan, role))
    return fill_in_text(shot_columns(preregistration), rows)


def _matched_rows(
    paths: Sequence[Path],
    plan: StudyPlan,
    columns: Sequence[str],
    manifest: StudyDataManifest,
    role: SplitRole,
) -> list[_Row]:
    """Match every row to its planned shot; no value cell is looked at."""
    shots = {shot.shot_id: shot for shot in planned_shots(plan)}
    matched: list[_Row] = []
    seen: set[str] = set()
    for path in paths:
        for row in read_fill_in(path, columns):
            name = row.cells["shot_id"]
            shot = shots.get(name)
            if shot is None:
                problem = f"the plan does not contain shot {name!r}"
                raise cell_error(path, row.number, "shot_id", problem)
            actual = plan.role_of(shot.block)
            if actual is not role:
                problem = (
                    f"{name} is a {actual.value} shot in a file read as {role.value} "
                    "data; refused before any value is read"
                )
                raise cell_error(path, row.number, "shot_id", problem)
            check_identity(path, row, shot)
            if name in seen and not manifest.is_ambiguous(name):
                problem = (
                    f"{name} is entered twice and the data manifest does not name it "
                    "as ambiguous"
                )
                raise cell_error(path, row.number, "shot_id", problem)
            seen.add(name)
            matched.append(_Row(path, row, shot))
    return matched


def _quantity_values(
    entry: _Row,
    columns: Mapping[str, str],
    manifest: StudyDataManifest,
    bounds: Mapping[str, _Bound],
) -> dict[str, float]:
    """Return the values of the quantities that the manifest does not exclude."""
    path, row, shot = entry
    values = {}
    for quantity, column in columns.items():
        excluded = manifest.excludes(shot.shot_id, quantity)
        marked = row.cells[column] == EXCLUDED
        if marked != excluded:
            if marked:
                problem = f"marked {EXCLUDED}, but the data manifest does not say so"
            elif not row.cells[column]:
                problem = (
                    f"blank; a value that was not recorded is entered as {EXCLUDED} "
                    "and must be in the data manifest"
                )
            else:
                problem = f"the data manifest excludes it, so enter {EXCLUDED}"
            raise cell_error(path, row.number, column, problem)
        if not excluded:
            values[quantity] = _plausible_number(path, row, column, bounds)
    return values


def _features(
    entry: _Row,
    columns: Mapping[str, str],
    rules: set[str],
    has_values: bool,
    bounds: Mapping[str, _Bound],
) -> dict[str, float] | None:
    """Return the kinematics of a shot, or ``None`` if it has none."""
    path, row, _ = entry
    marked = [column for column in columns.values() if row.cells[column] == EXCLUDED]
    if _CAPTURE in rules:
        for column in columns.values():
            if column not in marked:
                problem = f"the capture was not admitted, so enter {EXCLUDED}"
                raise cell_error(path, row.number, column, problem)
        return None
    if marked:
        if has_values or len(marked) != len(columns):
            problem = (
                f"{EXCLUDED} needs the rule {_CAPTURE} in the data manifest, or a shot "
                "without any value and every feature marked"
            )
            raise cell_error(path, row.number, marked[0], problem)
        return None
    return {
        name: _plausible_number(path, row, column, bounds)
        for name, column in columns.items()
    }


def _source(entry: _Row, exports: Mapping[str, str]) -> str:
    path, row, _ = entry
    for column in ("dataset_id", "rights_status"):
        if not row.cells[column].strip():
            raise cell_error(path, row.number, column, "blank")
    name = row.cells["raw_export"]
    if name not in exports:
        problem = f"{name!r} is not a raw export of the data manifest"
        raise cell_error(path, row.number, "raw_export", problem)
    return exports[name]


def _check_warm_up(entry: _Row, columns: Iterable[str]) -> None:
    """A dropped shot may be left blank; what is typed must still be a value."""
    path, row, _ = entry
    for column in columns:
        if row.cells[column] not in ("", EXCLUDED):
            parse_number(path, row, column)


def read_shot_files(
    paths: Sequence[Path],
    plan: StudyPlan,
    preregistration: PreRegistration,
    manifest: StudyDataManifest,
    role: SplitRole,
) -> StudyRecords:
    """Read the filled files of one split role.

    Whether every planned shot is there is for
    :func:`~.study_records.check_study_records` to decide, as for any records.

    Raises:
        ContractError: If a file, a row or a cell is not as described above, or a
            value lies outside its registered plausible range.
        OSError: If a file cannot be read.
    """
    quantities = _columns(preregistration.scored_quantities, SCORED_QUANTITIES)
    rule = preregistration.kinematic_regression
    features = _columns(rule.features, rule.feature_units)
    exports = {export.name: export.sha256 for export in manifest.exports}
    rules: dict[str, set[str]] = {}
    for item in manifest.exclusions:
        rules.setdefault(item.shot_id, set()).add(item.rule)
    measurements: list[OutcomeMeasurement] = []
    kinematics: dict[str, dict[str, float]] = {}
    columns, bounds = shot_columns(preregistration), _bounds(preregistration, role)
    for entry in _matched_rows(paths, plan, columns, manifest, role):
        path, row, shot = entry
        if shot.warm_up:
            _check_warm_up(entry, bounds)
            continue
        values = _quantity_values(entry, quantities, manifest, bounds)
        stated = rules.get(shot.shot_id, set())
        found = _features(entry, features, stated, bool(values), bounds)
        if found is not None:
            if kinematics.setdefault(shot.shot_id, found) != found:
                problem = "two rows of one shot state different kinematics"
                raise cell_error(path, row.number, "shot_id", problem)
        if not values:
            continue
        source = _source(entry, exports)
        epoch, instrument = manifest.measured_in(plan, shot.block, shot.shaft_id)
        measurements += [
            OutcomeMeasurement(
                measurement_id=f"{shot.shot_id}#{quantity}",
                subject_id=shot.block.golfer_id,
                condition_id=shot.shaft_id,
                quantity=quantity,
                value=value,
                unit=SCORED_QUANTITIES[quantity],
                split_role=role,
                source_sha256=source,
                dataset_id=row.cells["dataset_id"],
                rights_status=row.cells["rights_status"],
                block_id=shot.block.block_id,
                epoch_id=epoch,
                instrument_id=instrument,
            )
            for quantity, value in values.items()
        ]
    # The unit is part of every column name, which the reader compared.
    return StudyRecords(tuple(measurements), kinematics, rule.feature_units)
