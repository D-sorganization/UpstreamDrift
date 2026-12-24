"""Strict CSV fill-in files of a paired study (epic #17175, MPL-12).

A command writes a file with the columns and the identity of every row, a person
types the rest in a spreadsheet, and one reader takes it back. Nothing is guessed
or repaired: every refusal names the file, the row and the column, with rows
counted as a spreadsheet shows them, the header being row 1.

The planned shots listed here are the rows of the shot files and of the
collection log.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Final, NamedTuple

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.study_plan import BlockPlan, StudyPlan
from src.shared.python.prediction_validation.vocabulary import (
    MAX_MAGNITUDE,
    SplitRole,
)

__all__ = [
    "IDENTITY_COLUMNS",
    "MAX_FILL_IN_BYTES",
    "FillInRow",
    "PlannedShot",
    "cell_error",
    "check_identity",
    "fill_in_text",
    "identity_cells",
    "parse_number",
    "planned_shots",
    "read_fill_in",
]

#: A study of a few thousand shots is well below this.
MAX_FILL_IN_BYTES: Final = 5_000_000
#: Columns that say which planned shot a row is. A command writes them.
IDENTITY_COLUMNS: Final = (
    "shot_id",
    "block_id",
    "golfer_id",
    "shaft_id",
    "visit",
    "warm_up",
)
_HEADER_ROW: Final = 1
#: ``float`` also takes "nan", "inf" and "1_000", which are refused here.
_NUMBER: Final = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?")
_UNIT_SEPARATOR: Final = " ["


class FillInRow(NamedTuple):
    """One row with its spreadsheet row number and its cells by column."""

    number: int
    cells: Mapping[str, str]


class PlannedShot(NamedTuple):
    """One shot of the plan; ``visit`` counts the visits to its shaft from 0."""

    block: BlockPlan
    shaft_id: str
    visit: int
    shot_id: str
    warm_up: bool


def planned_shots(
    plan: StudyPlan, role: SplitRole | None = None
) -> Iterator[PlannedShot]:
    """Yield every planned shot, warm-up included, in the order it is hit."""
    blocks = plan.blocks if role is None else plan.blocks_of(role)
    for block in blocks:
        for shaft, visit in block.visits:
            for shot in block.warm_up_ids(shaft, visit):
                yield PlannedShot(block, shaft, visit, shot, True)
            for shot in block.shot_ids(shaft, visit):
                yield PlannedShot(block, shaft, visit, shot, False)


def identity_cells(shot: PlannedShot) -> dict[str, str]:
    """Return the identity columns of a shot."""
    return {
        "shot_id": shot.shot_id,
        "block_id": shot.block.block_id,
        "golfer_id": shot.block.golfer_id,
        "shaft_id": shot.shaft_id,
        "visit": str(shot.visit + 1),
        "warm_up": "yes" if shot.warm_up else "no",
    }


def cell_error(path: Path, row: int, column: str, problem: str) -> ContractError:
    """Return the refusal of one cell."""
    return ContractError(f"{path}, row {row}, column {column}: {problem}")


def check_identity(path: Path, row: FillInRow, shot: PlannedShot) -> None:
    """Refuse a row whose identity columns were changed.

    Raises:
        ContractError: If a column does not say what the plan says.
    """
    for column, planned in identity_cells(shot).items():
        if row.cells[column] != planned:
            raise cell_error(
                path,
                row.number,
                column,
                f"the plan says {planned!r} for this shot, got {row.cells[column]!r}",
            )


def parse_number(path: Path, row: FillInRow, column: str) -> float:
    """Return the number of one cell, written with a decimal point.

    Raises:
        ContractError: If the cell is anything else.
    """
    text = row.cells[column]
    if not _NUMBER.fullmatch(text):
        problem = "blank" if not text else f"{text[:40]!r} is not a number"
        raise cell_error(path, row.number, column, problem)
    value = float(text)
    if not math.isfinite(value) or abs(value) > MAX_MAGNITUDE:
        problem = f"{text[:40]!r} is not finite, or larger than any value can be"
        raise cell_error(path, row.number, column, problem)
    return value


def fill_in_text(columns: Sequence[str], rows: Iterable[Mapping[str, str]]) -> str:
    """Return the CSV text; a column a row does not name is left empty."""
    stream = io.StringIO()
    writer = csv.DictWriter(stream, list(columns), restval="", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def read_fill_in(path: Path, columns: Sequence[str]) -> tuple[FillInRow, ...]:
    """Read a fill-in file that has exactly ``columns``, in any order.

    A row in which every cell is empty, which spreadsheets add, is skipped.

    Raises:
        ContractError: If the file is too large, is not UTF-8 CSV, or its columns
            or a row do not have that shape.
        OSError: If it cannot be read.
    """
    with path.open("rb") as handle:
        data = handle.read(MAX_FILL_IN_BYTES + 1)
    if len(data) > MAX_FILL_IN_BYTES:
        raise ContractError(f"{path} is larger than {MAX_FILL_IN_BYTES} bytes")
    try:
        # A spreadsheet's "CSV UTF-8" starts with a byte order mark.
        text = data.decode("utf-8-sig")
        lines = list(csv.reader(io.StringIO(text, newline=""), strict=True))
    except (UnicodeDecodeError, csv.Error) as exc:
        kind = type(exc).__name__
        raise ContractError(f"{path} is not a UTF-8 CSV file ({kind})") from exc
    if not lines:
        raise ContractError(f"{path} is empty")
    header = lines[0]
    _check_header(path, header, columns)
    rows = []
    for number, cells in enumerate(lines[1:], start=_HEADER_ROW + 1):
        if not any(cells):
            continue
        if len(cells) != len(header):
            column = header[min(len(cells), len(header) - 1)]
            problem = f"the row has {len(cells)} cells, the header {len(header)}"
            raise cell_error(path, number, column, problem)
        rows.append(FillInRow(number, dict(zip(header, cells, strict=True))))
    return tuple(rows)


def _check_header(path: Path, header: Sequence[str], columns: Sequence[str]) -> None:
    """Refuse other columns, naming an unexpected one only by its place.

    The file can be another one, held-out records included, so what it holds is not
    repeated.
    """
    named = {name.split(_UNIT_SEPARATOR)[0]: name for name in columns}
    seen: set[str] = set()
    for place, name in enumerate(header, start=1):
        if name in seen:
            raise cell_error(path, _HEADER_ROW, name, "the column is there twice")
        if name in columns:
            seen.add(name)
            continue
        expected = named.get(name.split(_UNIT_SEPARATOR)[0].strip())
        problem = (
            "unknown column; this may be another file"
            if expected is None
            else f"the registered unit is required, so the column is {expected!r}"
        )
        raise cell_error(path, _HEADER_ROW, f"number {place}", problem)
    for name in columns:
        if name not in seen:
            raise cell_error(path, _HEADER_ROW, name, "missing column")
