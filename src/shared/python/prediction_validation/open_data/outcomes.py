"""Turn the MultiSenseGolf annotation table into contract outcome records.

The dataset publishes no club column and no equipment change. Every shot of a
participant therefore belongs to one condition,
:data:`NATURAL_CONDITION_ID`, and the dataset contains **no equipment
intervention**: it can never support a measured equipment change.

The split is owned by ``split.py``. This module only asks a caller-supplied
function for the role of each swing and refuses when there is no answer.

**Held-out cells.** A load names one role. A row of the other role is read only
as far as its participant and swing number, and is then dropped: its outcome
cells are neither converted nor kept.
"""

from __future__ import annotations

import csv
import hashlib
import re
import tempfile
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.measurement import OutcomeMeasurement
from src.shared.python.prediction_validation.open_data.dataset_root import (
    MULTISENSE_RIGHTS_STATUS,
)
from src.shared.python.prediction_validation.open_data.identifiability import (
    audit_observed_columns,
    expected_annotation_columns,
)
from src.shared.python.prediction_validation.vocabulary import (
    SCORED_QUANTITIES,
    SplitRole,
    require_enum,
)

if TYPE_CHECKING:
    from shared.python.launch_monitor.schema import ImportedSession

__all__ = [
    "NATURAL_CONDITION_ID",
    "load_outcome_measurements",
    "swing_unit_id",
    "swing_units_by_subject",
    "unregistered_swings",
]

#: The one condition every shot of a participant was hit under.
NATURAL_CONDITION_ID: Final = "natural"
_PARTICIPANT_COUNT: Final = 24
_PARTICIPANT_PATTERN: Final = re.compile(r"[Pp]?([0-9]+)")
_SWING_PATTERN: Final = re.compile(r"[0-9]+")
_DIGIT: Final = re.compile(r"[0-9]")
_SWING_COLUMN: Final = "source::Swing Number"
#: SI unit the importer stores for each published unit.
_SI_UNIT: Final = {"m/s": "m/s", "m": "m", "deg": "rad", "rpm": "rad/s"}


def swing_unit_id(participant: str, swing_number: int | str) -> str:
    """Return the split and join key of one swing: ``multisense_golf:P01/3``.

    Args:
        participant: ``P01`` to ``P24`` (the bare number is also accepted).
        swing_number: Positive swing number; ``"03"`` and ``3`` are equal.

    Raises:
        ContractError: If either part is not a valid identity.
    """
    label = _PARTICIPANT_PATTERN.fullmatch(str(participant).strip())
    if label is None or not 1 <= int(label.group(1)) <= _PARTICIPANT_COUNT:
        raise ContractError(f"participant must be P01..P24, got {participant!r}")
    swing = str(swing_number).strip()
    if not _SWING_PATTERN.fullmatch(swing) or int(swing) < 1:
        raise ContractError(f"swing number must be positive, got {swing_number!r}")
    return f"multisense_golf:P{int(label.group(1)):02d}/{int(swing)}"


def _hashed_lines(source: str | Path, digest: hashlib._Hash | None) -> Iterator[str]:
    """Yield the decoded lines of a file while hashing the same bytes."""
    with Path(source).open("rb") as stream:
        for number, line in enumerate(stream):
            if digest is not None:
                digest.update(line)
            yield line.decode("utf-8-sig" if number == 0 else "utf-8")


def _swing_rows(
    source: str | Path, digest: hashlib._Hash | None = None
) -> Iterator[tuple[str, dict[str, str]]]:
    """Yield ``(unit id, raw cells by header)``, interpreting identities only.

    Raises:
        ContractError: If the file cannot be read, a column is missing, a row
            has too few or too many cells, or a swing is repeated.
    """
    participant, swing, *_ = expected_annotation_columns()
    seen: set[str] = set()
    try:
        reader = csv.DictReader(_hashed_lines(source, digest))
        audit_observed_columns(reader.fieldnames or ())
        for row in reader:
            if None in row or None in row.values():
                raise ContractError(
                    f"row {reader.line_num} does not match the header's columns"
                )
            unit_id = swing_unit_id(row[participant], row[swing])
            if unit_id in seen:
                raise ContractError(f"annotation table repeats swing {unit_id}")
            seen.add(unit_id)
            yield unit_id, row
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise ContractError(f"cannot read annotation table {source}: {exc}") from exc


def _import_rows(rows: Sequence[dict[str, str]]) -> ImportedSession:
    """Run the annotation importer on these rows and on nothing else.

    The importer owns cell parsing and takes a path, so the rows go through a
    temporary file that no other row ever enters.
    """
    # Imported on use: the importer loads pandas and the Tools launch monitor.
    from src.tools.launch_monitor_model import multisense_golf

    with tempfile.TemporaryDirectory() as folder:
        table = Path(folder) / "rows.csv"
        with table.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        try:
            return multisense_golf.import_multisense_golf_annotations(table)
        except ValueError as exc:
            raise ContractError(f"annotation import refused: {exc}") from exc


def _scored_columns(session: ImportedSession) -> tuple[str, ...]:
    """Return the published scored metrics after checking columns and units."""
    from src.tools.launch_monitor_model.multisense_golf import (
        MULTISENSE_GOLF_COLUMN_MAP,
    )

    quantities: list[str] = []
    needed = ["player", _SWING_COLUMN]
    source_units = session.manifest.source_units
    for quantity, unit in MULTISENSE_GOLF_COLUMN_MAP.values():
        if quantity not in SCORED_QUANTITIES:
            continue
        recorded = source_units.get(quantity)
        if recorded != unit or _SI_UNIT.get(unit) != SCORED_QUANTITIES[quantity]:
            raise ContractError(
                f"{quantity} unit mismatch: published {recorded!r}, expected "
                f"{unit!r} stored as {SCORED_QUANTITIES[quantity]!r}"
            )
        quantities.append(quantity)
        needed += [quantity, f"status::{quantity}"]
    absent = [name for name in needed if name not in session.shots.columns]
    if absent:
        raise ContractError(f"session lacks columns {absent}")
    return tuple(quantities)


def _reported_swings(
    session: ImportedSession,
) -> Iterator[tuple[str, str, dict[str, float]]]:
    """Yield ``(unit id, participant, reported values)`` for swings with any."""
    quantities = _scored_columns(session)
    for row in session.shots.to_dict(orient="records"):
        participant = str(row["player"])
        values = {
            quantity: row[quantity]
            for quantity in quantities
            if row[f"status::{quantity}"] == "reported"
        }
        if values:
            yield swing_unit_id(participant, row[_SWING_COLUMN]), participant, values


def swing_units_by_subject(source: str | Path) -> dict[str, tuple[str, ...]]:
    """Return every swing of the annotation table, grouped by participant.

    This is the input of the split plan. It reads identities only, so building
    a split looks at no outcome cell. A swing the launch monitor did not register
    is therefore in the plan and has to be excluded by the registered rule, see
    :func:`unregistered_swings`.

    Raises:
        ContractError: If the table is malformed or repeats a swing.
    """
    grouped: dict[str, list[str]] = {}
    for unit_id, _ in _swing_rows(source):
        subject = unit_id.rpartition(":")[2].partition("/")[0]
        grouped.setdefault(subject, []).append(unit_id)
    return {subject: tuple(units) for subject, units in grouped.items()}


def unregistered_swings(source: str | Path) -> frozenset[str]:
    """Return the swings for which no scored outcome was published.

    It asks only whether a cell holds a digit. No value is converted, compared
    or returned, for either role, so the exclusion cannot depend on an outcome.

    Raises:
        ContractError: If the table is malformed or repeats a swing.
    """
    from src.tools.launch_monitor_model import multisense_golf

    columns = [
        header
        for header, (quantity, _) in multisense_golf.MULTISENSE_GOLF_COLUMN_MAP.items()
        if quantity in SCORED_QUANTITIES
    ]
    return frozenset(
        unit_id
        for unit_id, row in _swing_rows(source)
        if not any(_DIGIT.search(row[column]) for column in columns)
    )


def _role(split_role_of: Callable[[str], Any], unit_id: str) -> SplitRole:
    try:
        role = split_role_of(unit_id)
    except LookupError as exc:
        raise ContractError(f"no split role for swing {unit_id}") from exc
    return require_enum(SplitRole, role, f"split role of {unit_id}")


def load_outcome_measurements(
    source: str | Path,
    *,
    role: SplitRole,
    split_role_of: Callable[[str], SplitRole],
    source_sha256: str,
) -> tuple[OutcomeMeasurement, ...]:
    """Return one record per swing of ``role`` and reported scored quantity.

    Args:
        source: The annotation CSV.
        role: The only role whose outcome cells are parsed.
        split_role_of: Role of a :func:`swing_unit_id`; raise ``LookupError``
            when unknown. It is asked for every swing of the table.
        source_sha256: Expected digest of the annotation file.

    Returns:
        Records in SI units whose ``measurement_id`` is
        ``<swing unit id>#<quantity>``.

    Raises:
        ContractError: On a malformed table, a digest or unit mismatch, a
            repeated swing, an unknown split role, or a role without any
            reported outcome.
    """
    wanted = require_enum(SplitRole, role, "role")
    digest = hashlib.sha256()
    rows = [
        row
        for unit_id, row in _swing_rows(source, digest)
        if _role(split_role_of, unit_id) is wanted
    ]
    if digest.hexdigest() != source_sha256:
        raise ContractError(
            f"source_sha256 {source_sha256!r} does not match the annotation file "
            f"{digest.hexdigest()!r}"
        )
    if not rows:
        raise ContractError(f"no reported scored outcome: no {wanted.value} swing")
    session = _import_rows(rows)
    records = [
        OutcomeMeasurement(
            measurement_id=f"{unit_id}#{quantity}",
            subject_id=participant,
            condition_id=NATURAL_CONDITION_ID,
            quantity=quantity,
            value=float(value),
            unit=SCORED_QUANTITIES[quantity],
            split_role=wanted,
            source_sha256=source_sha256,
            dataset_id=session.metadata["dataset_id"],
            rights_status=MULTISENSE_RIGHTS_STATUS,
        )
        for unit_id, participant, values in _reported_swings(session)
        for quantity, value in values.items()
    ]
    if not records:
        raise ContractError(f"no reported scored outcome for the {wanted.value} role")
    return tuple(records)
