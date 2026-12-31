"""Versioned data folder behind a swing report package (#18229).

``report_data_dictionary.csv`` fixes the units, frame and sign of every channel. A
producer only supplies numbers and how they were obtained. See the package README.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
from typing import Any

import numpy as np
import pandas as pd

from src.tools.swing_report_package.runner import content_hash

SCHEMA_VERSION = "1.0.0"
SOURCE_CLASSES = ("measured", "fitted", "estimated")
_HERE = Path(__file__).parent
_FIXED = ("table", "title", "units", "frame", "sign", "derivation")
#: A JSON string that starts like a local path, or holds a backslash.
_LOCAL_PATH = re.compile(r'"(/|~|[A-Za-z]:|[^"]*\\\\)')
_AXES = ("xy", "xyz", "wxyz")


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
    """Everything one report data folder holds. ``inputs`` maps a role to a file."""

    time_s: np.ndarray
    channels: Mapping[str, Channel]
    target_direction: tuple[float, float, float]
    handedness: str
    synthetic: bool
    events: Sequence[Scalar] = ()
    metrics: Sequence[Scalar] = ()
    inputs: Mapping[str, Path] = field(default_factory=dict)
    settings: Mapping[str, Any] = field(default_factory=dict)


def load_dictionary() -> dict[str, dict[str, str]]:
    """Channel id -> its dictionary row."""
    text = (_HERE / "report_data_dictionary.csv").read_text(encoding="utf-8")
    return {row["channel"]: row for row in csv.DictReader(text.splitlines())}


def _require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _columns(name: str, components: str, labels: Sequence[str]) -> list[str]:
    """Column names of a channel, last component fastest."""
    parts = components.split()
    _require(bool(labels) == ("labels" in parts), f"{name}: check its labels")
    columns = [f"{name}__{label}" for label in labels] or [name]
    rest = [part for part in parts if part != "labels"]
    names = list(rest[0]) if rest and rest[0] in _AXES else rest
    return [f"{c}__{part}" for c in columns for part in names] or columns


def _series(data: ReportData) -> tuple[dict[str, pd.DataFrame], list[dict[str, Any]]]:
    """Wide tables by id, and the manifest entry of every channel."""
    time_s = np.asarray(data.time_s, dtype=np.float64)
    ok = time_s.ndim == 1 and time_s.size > 1 and np.isfinite(time_s).all()
    _require(ok and (np.diff(time_s) > 0).all(), "time_s must strictly increase")
    dictionary, entries = load_dictionary(), []
    parts: dict[str, dict[str, np.ndarray]] = {}
    for name, channel in data.channels.items():
        _require(name in dictionary, f"{name} is not in the dictionary")
        row = dictionary[name]
        columns = _columns(name, row["components"], channel.labels)
        values = np.asarray(channel.values, dtype=np.float64)
        fits = len(values) == time_s.size and values[0].size == len(columns)
        _require(fits, f"{name} has shape {values.shape} for {len(columns)} columns")
        _require(not np.isinf(values).any(), f"{name} holds infinite values")
        if name == "segment_quat_wxyz":
            unit = np.allclose(np.linalg.norm(values, axis=-1), 1.0, equal_nan=True)
            _require(unit, f"{name} must hold unit quaternions")
        table = parts.setdefault(row["table"], {"time_s": time_s})
        table.update(zip(columns, values.reshape(time_s.size, -1).T, strict=True))
        entry = {"id": name, **{key: row[key] for key in _FIXED}, "columns": columns}
        given = ("source_class", "uncertainty", "note")
        entries.append(entry | {key: getattr(channel, key) for key in given})
    return {name: pd.DataFrame(columns) for name, columns in parts.items()}, entries


def _records(items: Sequence[Scalar]) -> pd.DataFrame:
    for item in items:
        _require(item.source_class in SOURCE_CLASSES, f"{item.id}: bad source class")
        _require(np.isfinite(item.value), f"{item.id} must be finite")
    _require(len({i.id for i in items}) == len(items), "ids must be unique")
    return pd.DataFrame(items, columns=[f.name for f in fields(Scalar)])


def _coverage(names: Mapping[str, Any]) -> list[dict[str, Any]]:
    """For every showcase video, its channels and those that are missing."""
    wanted: dict[str, list[str]] = {}
    for name, row in load_dictionary().items():
        for video in row["videos"].split():
            wanted.setdefault(video, []).append(name)
    return [
        {"video": video, "channels": ids, "missing": [i for i in ids if i not in names]}
        for video, ids in wanted.items()
    ]


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")  # same bytes everywhere


def _stamp(when: datetime | None) -> str:
    """``when``, or now, as UTC text to the second."""
    when = when or datetime.now(timezone.utc)
    _require(when.utcoffset() is not None, "generated_utc needs a time zone")
    return when.astimezone(timezone.utc).isoformat(timespec="seconds")


def _save(frame: pd.DataFrame, name: str, kinds: Sequence[str], root: Path) -> dict:
    files = {}
    for kind in kinds:
        path = root / f"{name}.{kind}"
        if kind == "csv":
            frame.to_csv(path, index=False, lineterminator="\n")
        elif kind == "parquet":
            frame.to_parquet(path, engine="pyarrow", index=False)
        else:
            _write_text(path, frame.to_json(orient="records", indent=2))
        files[kind] = {"path": path.name, "sha256": content_hash(path)}
    return {"id": name, "rows": len(frame), "columns": list(frame), "files": files}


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
    _require(not out.exists(), f"output already exists: {out}")
    target = np.asarray(data.target_direction, dtype=np.float64)
    unit = target.shape == (3,) and abs(np.linalg.norm(target) - 1.0) < 1e-6
    _require(unit, "target_direction must be a unit 3-vector")
    settings = json.dumps(data.settings, sort_keys=True, allow_nan=False)
    _require(not _LOCAL_PATH.search(settings), "settings hold a local path")
    stamp = _stamp(generated_utc)
    tables, channels = _series(data)
    kinds = ("csv", "parquet") if parquet else ("csv",)
    plan = [(name, frame, kinds) for name, frame in tables.items()]
    plan.append(("events", _records(data.events), ("csv", "json")))
    plan.append(("metrics", _records(data.metrics), ("csv", "json")))
    plan.append(("data_dictionary", pd.DataFrame(channels), ("csv",)))
    inputs = [{"role": r, "sha256": content_hash(p)} for r, p in data.inputs.items()]
    manifest: dict[str, Any] = {
        "schema": "upstreamdrift.report_data",
        "schema_version": SCHEMA_VERSION,
        "generated_utc": stamp,
        "synthetic": data.synthetic,
        "axes": "right-handed, z up, metres",
        "target_direction": target.tolist(),
        "handedness": data.handedness,
        "inputs": inputs,
        "settings_sha256": f"sha256:{hashlib.sha256(settings.encode()).hexdigest()}",
        "channels": channels,
        "coverage": _coverage(data.channels),
    }
    out.mkdir(parents=True)
    try:
        manifest["tables"] = [_save(f, name, k, out) for name, f, k in plan]
        path = out / "manifest.json"
        _write_text(path, json.dumps(manifest, indent=2, allow_nan=False))
        validate_report_data(out)
    except BaseException:
        shutil.rmtree(out)
        raise
    return path


def _header(path: Path, kind: str) -> list[str] | None:
    """The column names a table file holds itself; None where it has no header."""
    if kind == "csv":
        with path.open(encoding="utf-8", newline="") as file:
            return next(csv.reader(file), [])
    if kind == "parquet":
        from pyarrow.parquet import read_schema

        return list(read_schema(path).names)
    return None


def validate_report_data(folder: Path) -> dict[str, Any]:
    """Return the manifest of ``folder``; ``ValueError`` names the first fault."""
    from jsonschema import Draft202012Validator

    try:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"no readable manifest.json: {error}") from error
    schema = json.loads((_HERE / "report_data.schema.json").read_text(encoding="utf-8"))
    for fault in Draft202012Validator(schema).iter_errors(manifest):
        raise ValueError(f"schema: {fault.json_path}: {fault.message}")
    dictionary = load_dictionary()
    declared: dict[str, list[str]] = {}
    for channel in manifest["channels"]:
        row = dictionary.get(channel["id"])
        same = row is not None and all(channel.get(k) == row[k] for k in _FIXED)
        _require(same, f"{channel['id']} differs from the dictionary")
        declared.setdefault(channel["table"], ["time_s"]).extend(channel["columns"])
    tables = {table["id"]: table for table in manifest["tables"]}
    series = {row["table"] for row in dictionary.values()} & set(tables)
    held = {name: tables[name]["columns"] for name in series}
    _require(held == declared, "a table has undeclared or missing columns")
    for table in tables.values():
        for kind, file in table["files"].items():
            path = folder / file["path"]
            same = path.is_file() and content_hash(path) == file["sha256"]
            _require(same, f"{path.name} was changed or is missing")
            own = _header(path, kind) in (None, table["columns"])
            _require(own, f"{path.name} has undeclared or missing columns")
    return manifest
