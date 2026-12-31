"""Versioned data folder behind a swing report package (#18229).

``report_data_dictionary.csv`` fixes the units, frame and sign of every channel. A
producer only supplies numbers and how they were obtained. See the package README.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import numbers
from pathlib import Path
import re
import shutil
from typing import Any

import numpy as np
import pandas as pd

from src.tools.swing_report_package import report_data_rules as rules
from src.tools.swing_report_package.report_data_check import (
    channel_table_text,
    validate_report_data,
)
from src.tools.swing_report_package.report_data_rules import (
    SOURCE_CLASSES,
    load_dictionary,
)
from src.tools.swing_report_package.runner import content_hash

__all__ = [
    "SCHEMA_VERSION",
    "SOURCE_CLASSES",
    "Channel",
    "ReportData",
    "Scalar",
    "load_dictionary",
    "validate_report_data",
    "write_report_data",
]

SCHEMA_VERSION = "1.0.0"
#: A JSON string that starts like a local path, or holds a backslash.
_LOCAL_PATH = re.compile(r'"(/|~|[A-Za-z]:|[^"]*\\\\)')


@dataclass(frozen=True)
class Channel:
    """Samples of one dictionary channel, time first (NaN is a missing sample)."""

    values: np.ndarray
    source_class: str
    labels: tuple[str, ...] = ()  # joints, segments or loads
    uncertainty: float | None = None  # one standard deviation, None when unknown
    note: str = ""  # assumptions


@dataclass(frozen=True)
class Scalar:
    """A metric, or an event with its time in seconds as ``value``."""

    id: str
    title: str
    value: float
    units: str
    source_class: str
    assumption: str = ""  # an assumed input the number depends on


@dataclass(frozen=True)
class ReportData:
    """Everything one report data folder holds. ``inputs`` maps a role to a file.

    ``missing`` says, for each channel a showcase video needs and this data does
    not have, why it is absent.
    """

    time_s: np.ndarray
    channels: Mapping[str, Channel]
    target_direction: tuple[float, float, float]
    handedness: str
    synthetic: bool
    events: Sequence[Scalar] = ()
    metrics: Sequence[Scalar] = ()
    inputs: Mapping[str, Path] = field(default_factory=dict)
    settings: Mapping[str, Any] = field(default_factory=dict)
    missing: Mapping[str, str] = field(default_factory=dict)


def _values(name: str, channel: Channel, samples: int, width: int) -> np.ndarray:
    try:
        values = np.asarray(channel.values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name}: values must be numbers") from error
    fits = values.ndim >= 1 and len(values) == samples and values[0].size == width
    rules.require(fits, f"{name} has shape {values.shape} for {width} columns")
    return values


def _entry(
    name: str, row: Mapping[str, str], columns: list[str], channel: Channel
) -> dict[str, Any]:
    """The manifest entry of one channel."""
    spread = channel.uncertainty
    if spread is not None:
        number = isinstance(spread, numbers.Real) and not isinstance(spread, bool)
        rules.require(number, f"{name}: uncertainty must be a number or None")
        spread = float(spread)
    rules.check_text(f"{name} note", channel.note)
    for label in channel.labels:
        rules.check_identifier(f"a label of {name}", label)
    fixed = {key: row[key] for key in rules.FIXED}
    given = {"source_class": channel.source_class, "uncertainty": spread}
    return {"id": name, **fixed, "columns": columns, **given, "note": channel.note}


def _series(data: ReportData) -> tuple[dict[str, pd.DataFrame], list[dict[str, Any]]]:
    """Wide tables by id, and the manifest entry of every channel."""
    time_s = np.asarray(data.time_s, dtype=np.float64)
    rules.check_time(time_s)
    rules.require(data.channels, "a report needs at least one channel")
    dictionary, entries = load_dictionary(), []
    parts: dict[str, dict[str, np.ndarray]] = {}
    for name, channel in data.channels.items():
        rules.require(name in dictionary, f"{name} is not in the dictionary")
        row = dictionary[name]
        columns = rules.columns_of(name, row["components"], channel.labels)
        entries.append(_entry(name, row, columns, channel))
        values = _values(name, channel, time_s.size, len(columns))
        flat = values.reshape(time_s.size, -1)
        rules.check_samples(name, row["components"], flat)
        table = parts.setdefault(row["table"], {"time_s": time_s})
        table.update(zip(columns, flat.T, strict=True))
    return {name: pd.DataFrame(columns) for name, columns in parts.items()}, entries


def _records(items: Sequence[Scalar]) -> pd.DataFrame:
    records = [{key: getattr(item, key) for key in rules.RECORD} for item in items]
    rules.check_records(records)
    for record in records:
        record["value"] = float(record["value"])
    return pd.DataFrame(records, columns=list(rules.RECORD))


def _settings_digest(settings: Mapping[str, Any]) -> str:
    try:
        text = json.dumps(settings, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"settings must hold JSON values: {error}") from error
    rules.require(not _LOCAL_PATH.search(text), "settings hold a local path")
    return f"sha256:{hashlib.sha256(text.encode()).hexdigest()}"


def _inputs(files: Mapping[str, Path]) -> list[dict[str, str]]:
    roles = rules.input_roles()
    for role in files:
        rules.require(role in roles, f"an input role must be one of {list(roles)}")
    return [{"role": r, "sha256": content_hash(p)} for r, p in files.items()]


def _coverage(data: ReportData) -> list[dict[str, Any]]:
    dictionary = load_dictionary()
    for name in data.missing:
        rules.require(name in dictionary, f"{name} is not in the dictionary")
        absent = name not in data.channels
        rules.require(absent, f"{name} has a reason but is present")
    return rules.coverage(data.channels, data.missing)


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")  # same bytes everywhere


def _stamp(when: datetime | None) -> str:
    """``when``, or now, as UTC text to the second."""
    when = when or datetime.now(timezone.utc)
    rules.require(when.utcoffset() is not None, "generated_utc needs a time zone")
    return when.astimezone(timezone.utc).isoformat(timespec="seconds")


def _save(frame: pd.DataFrame, name: str, kinds: Sequence[str], root: Path) -> dict:
    files = {}
    for kind in kinds:
        path = root / f"{name}.{kind}"
        if kind == "csv":
            frame.to_csv(path, index=False, lineterminator="\n")
        elif kind == "parquet":
            frame.to_parquet(path, engine="pyarrow", index=False)
        else:  # not DataFrame.to_json, which keeps only ten decimal places
            records = frame.to_dict(orient="records")
            _write_text(path, json.dumps(records, indent=2, allow_nan=False))
        files[kind] = {"path": path.name, "sha256": content_hash(path)}
    return {"id": name, "rows": len(frame), "columns": list(frame), "files": files}


def _save_dictionary(channels: list[dict[str, Any]], root: Path) -> dict:
    path = root / "data_dictionary.csv"
    _write_text(path, channel_table_text(channels))
    files = {"csv": {"path": path.name, "sha256": content_hash(path)}}
    columns = list(rules.ENTRY)
    table = {"id": "data_dictionary", "rows": len(channels)}
    return table | {"columns": columns, "files": files}


def write_report_data(
    data: ReportData,
    out: Path,
    *,
    parquet: bool = True,
    generated_utc: datetime | None = None,
) -> Path:
    """Write ``data`` to the new folder ``out`` and return its manifest path.

    Only the digest of ``data.settings`` is recorded. Give ``generated_utc`` to get
    the same bytes from the same data; otherwise the manifest holds the time now.

    Preconditions: ``out`` does not exist and ``generated_utc`` has a time zone.
    Postcondition: ``out`` exists only if it is complete and valid. Raises
    ``ValueError`` on bad data.
    """
    rules.require(not out.exists(), f"output already exists: {out}")
    target = rules.unit_direction(data.target_direction)
    digest = _settings_digest(data.settings)
    stamp = _stamp(generated_utc)
    tables, channels = _series(data)
    kinds = ("csv", "parquet") if parquet else ("csv",)
    plan: list[tuple[str, pd.DataFrame, Sequence[str]]] = [
        (name, frame, kinds) for name, frame in tables.items()
    ]
    for name, items in (("events", data.events), ("metrics", data.metrics)):
        plan.append((name, _records(items), rules.RECORD_TABLES[name]))
    inputs = _inputs(data.inputs)
    coverage = _coverage(data)
    manifest: dict[str, Any] = {
        "schema": "upstreamdrift.report_data",
        "schema_version": SCHEMA_VERSION,
        "generated_utc": stamp,
        "synthetic": data.synthetic,
        "axes": "right-handed, z up, metres",
        "target_direction": target.tolist(),
        "handedness": data.handedness,
        "inputs": inputs,
        "settings_sha256": digest,
        "channels": channels,
        "coverage": coverage,
    }
    out.mkdir(parents=True)
    try:
        saved = [_save(f, name, k, out) for name, f, k in plan]
        manifest["tables"] = [*saved, _save_dictionary(channels, out)]
        path = out / "manifest.json"
        _write_text(path, json.dumps(manifest, indent=2, allow_nan=False))
        validate_report_data(out)
    except BaseException:
        shutil.rmtree(out)
        raise
    return path
