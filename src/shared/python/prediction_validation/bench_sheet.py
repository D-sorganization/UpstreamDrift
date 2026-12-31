"""A shaft bench record as a CSV fill-in file (epic #17175, issue #17186).

One row per entry of the record, named by its path, with what to type in the
``note`` column. Units are fixed by the record and are part of the note; the
digest of the raw data file is computed, not typed.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Final

from src.shared.python.prediction_validation.bench_record import (
    BENCH_RECORD_SCHEMA_NAME,
    ShaftBenchRecord,
)
from src.shared.python.prediction_validation.fill_in import (
    FillInRow,
    cell_error,
    fill_in_text,
    parse_number,
    read_fill_in,
)
from src.shared.python.prediction_validation.schema_validation import (
    validate_document,
)
from src.shared.python.prediction_validation.vocabulary import require_count

__all__ = ["bench_record_from_sheet", "bench_sheet_text"]

_COLUMNS: Final = ("field", "value", "note")
_TEXT: Final = "text"
_NUMBER: Final = "number"
_WHOLE: Final = "whole number"
_BOOLEAN: Final = "true or false"
_PROCEDURE: Final = (
    ("instrument", _TEXT, ""),
    ("calibration_date", _TEXT, "YYYY-MM-DD"),
    ("method", _TEXT, ""),
    ("repeats", _WHOLE, "at least 3 for a measured record"),
    ("remounted_between_repeats", _BOOLEAN, ""),
)
_SPREAD: Final = ("repeat_sd", "standard_uncertainty")
#: ``(path, kind, note)``; a ``None`` kind marks a constant that is not asked.
Field = tuple[str, str | None, Any]


def _procedure(prefix: str) -> Iterator[Field]:
    for name, kind, note in _PROCEDURE:
        yield f"{prefix}.procedure.{name}", kind, note


def _quantity(prefix: str, unit: str) -> Iterator[Field]:
    yield f"{prefix}.unit", None, unit
    for name in ("value", *_SPREAD):
        yield f"{prefix}.{name}", _NUMBER, unit
    yield from _procedure(prefix)


def _profile(prefix: str, stations: int) -> Iterator[Field]:
    yield f"{prefix}.unit", None, "N m^2"
    for name in ("span_start_m", "span_end_m", "test_span_m"):
        yield f"{prefix}.{name}", _NUMBER, "m"
    for index in range(stations):
        station = f"{prefix}.stations.{index}"
        yield f"{station}.position_m", _NUMBER, "m from the butt end"
        for name in ("value", *_SPREAD):
            yield f"{station}.{name}", _NUMBER, "N m^2"
    yield from _procedure(prefix)


def _fields(stations: int, torsion_stations: int) -> Iterator[Field]:
    for name in ("shaft_id", "description", "trim_state", "bending_plane"):
        yield name, _TEXT, ""
    for name, unit in (("length", "m"), ("mass", "kg"), ("balance_point", "m")):
        yield from _quantity(name, unit)
    yield from _quantity("clamped_frequency.frequency", "Hz")
    yield "clamped_frequency.clamp_length_m", _NUMBER, "m"
    yield "clamped_frequency.tip_mass_kg", _NUMBER, "kg"
    yield from _profile("bending_stiffness", stations)
    if torsion_stations:
        yield from _profile("torsional_stiffness", torsion_stations)
    else:
        yield from _quantity("torsional_stiffness.stiffness", "N m^2")
        yield "torsional_stiffness.gauge_length_m", _NUMBER, "m"
    yield "measured_on", _TEXT, "YYYY-MM-DD"
    yield "operator", _TEXT, "accountable person"
    yield "raw_data_reference", _TEXT, "where the raw loads and deflections are kept"
    yield "measured", _BOOLEAN, "true only for a physical shaft"


def bench_sheet_text(shaft_id: str, *, stations: int, torsion_stations: int) -> str:
    """Return the empty sheet of one shaft.

    Args:
        shaft_id: Identifier marked on the shaft.
        stations: Bending stations, at least 2.
        torsion_stations: Torsion stations, or 0 for one value over a gauge length.
    """
    require_count(stations, "stations", 2)
    require_count(torsion_stations, "torsion_stations", 0)
    rows = (
        {
            "field": name,
            "value": shaft_id if name == "shaft_id" else "",
            "note": f"{kind}; {note}".rstrip("; "),
        }
        for name, kind, note in _fields(stations, torsion_stations)
        if kind is not None
    )
    return fill_in_text(_COLUMNS, rows)


def _value(path: Path, row: FillInRow, kind: str) -> Any:
    text = row.cells["value"]
    where = f"value of {row.cells['field']}"
    if not text.strip():
        raise cell_error(path, row.number, where, "blank")
    if kind == _TEXT:
        return text
    if kind == _BOOLEAN:
        if text.casefold() not in ("true", "false"):
            problem = f"{text!r} must be true or false"
            raise cell_error(path, row.number, where, problem)
        return text.casefold() == "true"
    number = parse_number(path, FillInRow(row.number, {where: text}), where)
    if kind == _NUMBER:
        return number
    if not number.is_integer():
        raise cell_error(path, row.number, where, f"{text!r} is not a whole number")
    return int(number)


def _station_count(rows: dict[str, FillInRow], prefix: str) -> int:
    count = 0
    while f"{prefix}.stations.{count}.position_m" in rows:
        count += 1
    return count


def _set(document: dict[str, Any], name: str, value: Any) -> None:
    parts = name.split(".")
    node: Any = document
    for part, following in zip(parts, parts[1:], strict=False):
        if isinstance(node, list):
            if int(part) == len(node):
                node.append({})
            node = node[int(part)]
        else:
            node = node.setdefault(part, [] if following.isdigit() else {})
    node[parts[-1]] = value


def bench_record_from_sheet(sheet: Path, raw_data: Path) -> ShaftBenchRecord:
    """Return the record of a filled sheet and its raw data file.

    Raises:
        ContractError: If the sheet is not filled as asked or the record is
            refused.
        OSError: If a file cannot be read.
    """
    rows: dict[str, FillInRow] = {}
    for row in read_fill_in(sheet, _COLUMNS):
        name = row.cells["field"]
        if name in rows:
            raise cell_error(sheet, row.number, "field", f"{name} is there twice")
        rows[name] = row
    expected = list(
        _fields(
            max(_station_count(rows, "bending_stiffness"), 2),
            _station_count(rows, "torsional_stiffness"),
        )
    )
    asked = {name for name, kind, _ in expected if kind is not None}
    for name, row in rows.items():
        if name not in asked:
            raise cell_error(sheet, row.number, "field", f"unknown field {name!r}")
    document: dict[str, Any] = {"schema": ShaftBenchRecord.schema}
    for name, kind, note in expected:
        if kind is None:
            _set(document, name, note)
        elif name in rows:
            _set(document, name, _value(sheet, rows[name], kind))
        else:
            raise cell_error(sheet, 1, "field", f"no row for {name}")
    document["raw_data_sha256"] = hashlib.sha256(raw_data.read_bytes()).hexdigest()
    validate_document(BENCH_RECORD_SCHEMA_NAME, document)
    return ShaftBenchRecord.from_dict(document)
