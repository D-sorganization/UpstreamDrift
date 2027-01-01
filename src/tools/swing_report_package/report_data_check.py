"""Validation of a written report data folder (#18229).

A hash only shows that a file is the one the manifest was written for. Someone who
edits a file can record its new hash, so the contents are checked against each
other and against the dictionary as well.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.tools.swing_report_package import report_data_rules as rules
from src.tools.swing_report_package.runner import content_hash

_Manifest = dict[str, Any]
_DATA_SUFFIXES = (".csv", ".json", ".parquet")


def channel_table_text(channels: Sequence[Mapping[str, Any]]) -> str:
    """The text of ``data_dictionary.csv`` for the manifest's channels."""
    frame = pd.DataFrame(list(channels), columns=list(rules.ENTRY))
    return str(frame.to_csv(index=False, lineterminator="\n"))


def _channel_columns(channels: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Series table -> the columns its channels declare, checked one by one."""
    dictionary = rules.load_dictionary()
    declared: dict[str, list[str]] = {}
    for channel in channels:
        name = channel["id"]
        row = dictionary.get(name)
        same = row is not None and all(channel.get(k) == row[k] for k in rules.FIXED)
        rules.require(same, f"{name} differs from the dictionary")
        components = dictionary[name]["components"]
        labels = rules.labels_of(name, components, channel["columns"])
        for label in labels:
            rules.check_identifier(f"a label of {name}", label)
        own = rules.columns_of(name, components, labels)
        ok = channel["columns"] == own and len(set(labels)) == len(labels)
        rules.require(ok, f"{name}: columns differ from its dictionary components")
        rules.check_text(f"{name} note", channel["note"])
        declared.setdefault(channel["table"], ["time_s"]).extend(own)
    ids = [channel["id"] for channel in channels]
    rules.require(len(set(ids)) == len(ids), "a channel is listed twice")
    return declared


def _check_tables(manifest: _Manifest, series: Mapping[str, list[str]]) -> None:
    """Exactly the expected tables, each with its own columns and file kinds."""
    columns: dict[str, list[str]] = dict(series)
    columns |= {"events": list(rules.RECORD), "metrics": list(rules.RECORD)}
    columns["data_dictionary"] = list(rules.ENTRY)
    ids = [table["id"] for table in manifest["tables"]]
    message = "the manifest has undeclared, missing or repeated tables"
    rules.require(sorted(ids) == sorted(columns), message)
    for table in manifest["tables"]:
        name, kinds = table["id"], set(table["files"])
        same = table["columns"] == columns[name]
        rules.require(same, f"{name} has undeclared or missing columns")
        fixed = rules.RECORD_TABLES.get(name)
        allowed = [set(fixed)] if fixed else [{"csv"}, {"csv", "parquet"}]
        rules.require(kinds in allowed, f"{name} has the wrong kinds of file")


def _check_files(folder: Path, manifest: _Manifest) -> None:
    """Every listed file is unchanged, and no data file is left off the list."""
    listed = {"manifest.json"}
    for table in manifest["tables"]:
        for kind, file in table["files"].items():
            path = folder / file["path"]
            same = path.is_file() and content_hash(path) == file["sha256"]
            rules.require(same, f"{path.name} was changed or is missing")
            own = f"{table['id']}.{kind}"
            rules.require(path.name == own, f"{path.name} is not the file {own}")
            listed.add(path.name)
    extra = sorted(
        path.name
        for path in folder.iterdir()
        if path.suffix.lower() in _DATA_SUFFIXES and path.name not in listed
    )
    rules.require(not extra, f"{', '.join(extra)} is not listed in the manifest")


def _csv_rows(path: Path, columns: Sequence[str]) -> list[list[str]]:
    """The data rows of a CSV file whose header is exactly ``columns``."""
    with path.open(encoding="utf-8", newline="") as file:
        head, *rows = list(csv.reader(file)) or [[]]
    rules.require(
        head == list(columns), f"{path.name} has undeclared or missing columns"
    )
    full = all(len(row) == len(head) for row in rows)
    rules.require(full, f"{path.name} has rows of the wrong length")
    return rows


def _count(path: Path, found: int, table: Mapping[str, Any]) -> None:
    message = f"{path.name} holds {found} rows, the manifest says {table['rows']}"
    rules.require(found == table["rows"], message)


def _parquet(path: Path, columns: Sequence[str]) -> np.ndarray:
    from pyarrow.parquet import read_schema

    names = list(read_schema(path).names)
    rules.require(
        names == list(columns), f"{path.name} has undeclared or missing columns"
    )
    frame = pd.read_parquet(path, engine="pyarrow")
    numeric = all(kind == np.float64 for kind in frame.dtypes)
    rules.require(numeric, f"{path.name} must hold numbers")
    return frame.to_numpy(dtype=np.float64)


def _series(folder: Path, table: Mapping[str, Any]) -> np.ndarray:
    """The numbers of a time series table, the same in each of its files."""
    path = folder / f"{table['id']}.csv"
    rows = _csv_rows(path, table["columns"])
    _count(path, len(rows), table)
    values = np.array(
        [[float(cell) if cell else math.nan for cell in row] for row in rows],
        dtype=np.float64,
    ).reshape(len(rows), len(table["columns"]))
    if "parquet" in table["files"]:
        twin = folder / f"{table['id']}.parquet"
        other = _parquet(twin, table["columns"])
        _count(twin, len(other), table)
        same = np.array_equal(values, other, equal_nan=True)
        rules.require(same, f"{twin.name} differs from {path.name}")
    return values


def _check_series(folder: Path, manifest: _Manifest) -> None:
    dictionary = rules.load_dictionary()
    time_s: np.ndarray | None = None
    for table in manifest["tables"]:
        if table["id"] in rules.RECORD_TABLES:
            continue
        values = _series(folder, table)
        rules.check_time(values[:, 0])
        time_s = values[:, 0] if time_s is None else time_s
        same = np.array_equal(time_s, values[:, 0])
        rules.require(same, f"{table['id']}: time_s differs between tables")
        for channel in manifest["channels"]:
            if channel["table"] != table["id"]:
                continue
            chosen = [table["columns"].index(c) for c in channel["columns"]]
            name = channel["id"]
            components = dictionary[name]["components"]
            rules.check_samples(name, components, values[:, chosen])


def _check_records(folder: Path, table: Mapping[str, Any]) -> None:
    """Events or metrics: CSV and JSON hold the same, acceptable records."""
    path = folder / f"{table['id']}.csv"
    records: list[dict[str, Any]] = [
        dict(zip(rules.RECORD, row, strict=True))
        for row in _csv_rows(path, table["columns"])
    ]
    _count(path, len(records), table)
    for record in records:
        record["value"] = float(record["value"])
    twin = folder / f"{table['id']}.json"
    other = json.loads(twin.read_text(encoding="utf-8"))
    shaped = isinstance(other, list) and all(
        isinstance(record, dict) and set(record) == set(rules.RECORD)
        for record in other
    )
    rules.require(shaped, f"{twin.name} has undeclared or missing columns")
    _count(twin, len(other), table)
    rules.check_records(other)
    rules.require(records == other, f"{twin.name} differs from {path.name}")


def _check_dictionary(folder: Path, manifest: _Manifest) -> None:
    table = next(t for t in manifest["tables"] if t["id"] == "data_dictionary")
    path = folder / "data_dictionary.csv"
    rows = _csv_rows(path, table["columns"])
    _count(path, len(rows), table)
    expected = channel_table_text(manifest["channels"])
    _, *wanted = list(csv.reader(io.StringIO(expected)))
    rules.require(rows == wanted, f"{path.name} differs from the manifest channels")


def validate_report_data(folder: Path) -> dict[str, Any]:
    """Return the manifest of ``folder``; ``ValueError`` names the first fault.

    Postcondition: the manifest follows the schema and the dictionary, every data
    file is listed and unchanged, CSV, JSON and Parquet hold the same values in
    the stated number of rows, and the coverage list matches the channels.
    """
    from jsonschema import Draft202012Validator

    try:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"no readable manifest.json: {error}") from error
    for fault in Draft202012Validator(rules.load_schema()).iter_errors(manifest):
        raise ValueError(f"schema: {fault.json_path}: {fault.message}")
    rules.unit_direction(manifest["target_direction"])
    _check_tables(manifest, _channel_columns(manifest["channels"]))
    _check_files(folder, manifest)
    _check_series(folder, manifest)
    for table in manifest["tables"]:
        if table["id"] in ("events", "metrics"):
            _check_records(folder, table)
    _check_dictionary(folder, manifest)
    present = [channel["id"] for channel in manifest["channels"]]
    reasons = {k: v for row in manifest["coverage"] for k, v in row["reasons"].items()}
    expected = rules.coverage(present, reasons)
    same = manifest["coverage"] == expected
    rules.require(same, "coverage differs from the channels present")
    return dict(manifest)
