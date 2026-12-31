"""Rules the report data writer and validator share (#18229)."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import csv
import json
import numbers
from pathlib import Path
import re
from typing import Any

import numpy as np

HERE = Path(__file__).parent
SOURCE_CLASSES = ("measured", "fitted", "estimated")
FIXED = ("table", "title", "units", "frame", "sign", "derivation")
#: Keys of a manifest channel, and the columns of ``data_dictionary.csv``.
ENTRY = ("id", *FIXED, "columns", "source_class", "uncertainty", "note")
#: Columns of ``events`` and ``metrics``.
RECORD = ("id", "title", "value", "units", "source_class", "assumption")
#: Tables that are not time series, with the file kinds each has.
RECORD_TABLES = {
    "events": ("csv", "json"),
    "metrics": ("csv", "json"),
    "data_dictionary": ("csv",),
}
#: Channels whose samples are unit vectors or quaternions.
UNIT_CHANNELS = ("axis_direction", "segment_quat_wxyz")
_AXES = ("xy", "xyz", "wxyz")
_IDENTIFIER = re.compile(r"[a-z][a-z0-9]*(_[a-z0-9]+)*")
#: What a file path looks like inside prose. Unit spellings such as m/s are not one.
_PATH = re.compile(
    r"\\|://"  # a backslash or a URL
    r"|(?<![^\s\"'(=:,;\[<{])(?:~|\.\.?)?/(?=[^\s/])"  # /x, ~/x, ./x, ../x
    r"|(?<![A-Za-z])[A-Za-z]:/"  # C:/x
    r"|[\w.-]{2,}/[\w.-]{2,}/"  # folder/folder/
    r"|\.(c3d|trc|mot|sto|csv|tsv|json|parquet|npz|npy|mat|pkl|h5|xml|osim|urdf"
    r"|yaml|yml|txt|xlsx|mp4|mov|avi|png|jpg|jpeg)(?!\w)",  # a data file name
    re.IGNORECASE,
)


def require(condition: object, message: str) -> None:
    """Raise ``ValueError(message)`` unless ``condition`` holds."""
    if not condition:
        raise ValueError(message)


def load_dictionary() -> dict[str, dict[str, str]]:
    """Channel id -> its dictionary row."""
    text = (HERE / "report_data_dictionary.csv").read_text(encoding="utf-8")
    return {row["channel"]: row for row in csv.DictReader(text.splitlines())}


def load_schema() -> dict[str, Any]:
    """The JSON Schema of the report data manifest."""
    text = (HERE / "report_data.schema.json").read_text(encoding="utf-8")
    schema: dict[str, Any] = json.loads(text)
    return schema


def input_roles() -> Sequence[str]:
    """The roles an input file may have. A fixed list cannot carry a name."""
    roles: Sequence[str] = load_schema()["$defs"]["input"]["properties"]["role"]["enum"]
    return roles


def check_identifier(owner: str, text: object) -> None:
    """``text`` is lower-case words joined by single underscores."""
    ok = isinstance(text, str) and _IDENTIFIER.fullmatch(text)
    require(ok, f"{owner} is not a plain identifier (a-z, 0-9 and single _)")


def check_text(owner: str, text: object) -> None:
    """``text`` is one line of prose without a file path.

    Names of people cannot be told from other words, so this does not find them.
    """
    require(isinstance(text, str), f"{owner} must be text")
    plain = str(text).isprintable() and not _PATH.search(str(text))
    require(plain, f"{owner} holds a file path or a control character")


def _parts(components: str) -> list[str]:
    """The column suffixes of one label, or of a channel without labels."""
    rest = [part for part in components.split() if part != "labels"]
    return list(rest[0]) if rest and rest[0] in _AXES else rest


def columns_of(name: str, components: str, labels: Sequence[str]) -> list[str]:
    """Column names of a channel, last component fastest."""
    expected = "labels" in components.split()
    require(bool(labels) == expected, f"{name}: check its labels")
    columns = [f"{name}__{label}" for label in labels] or [name]
    return [f"{c}__{part}" for c in columns for part in _parts(components)] or columns


def labels_of(name: str, components: str, columns: Sequence[str]) -> list[str]:
    """The labels that ``columns`` of a channel name."""
    if "labels" not in components.split():
        return []
    firsts = columns[:: len(_parts(components)) or 1]
    return [column.removeprefix(f"{name}__").split("__")[0] for column in firsts]


def check_time(time_s: np.ndarray) -> None:
    """``time_s`` is one finite, strictly increasing vector of two or more."""
    ok = time_s.ndim == 1 and time_s.size > 1 and np.isfinite(time_s).all()
    require(ok and (np.diff(time_s) > 0).all(), "time_s must strictly increase")


def check_samples(name: str, components: str, values: np.ndarray) -> None:
    """Samples of one channel, time first: NaN is a gap, infinity is refused."""
    require(not np.isinf(values).any(), f"{name} holds infinite values")
    if name in UNIT_CHANNELS:
        vectors = values.reshape(len(values), -1, len(_parts(components)))
        gap = np.isnan(vectors).all(axis=-1)
        unit = np.isclose(np.linalg.norm(vectors, axis=-1), 1.0)
        require((gap | unit).all(), f"{name} must hold unit vectors")


def unit_direction(value: Any) -> np.ndarray:
    """``value`` as a unit 3-vector of numbers; booleans are not numbers."""
    message = "target_direction must be a unit 3-vector"
    try:
        items = list(value)
        boolean = any(isinstance(item, (bool, np.bool_)) for item in items)
        vector = np.asarray(items, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(message) from error
    unit = vector.shape == (3,) and abs(np.linalg.norm(vector) - 1.0) < 1e-6
    require(unit and not boolean, message)
    return vector


def check_records(records: Sequence[Mapping[str, Any]]) -> None:
    """Events or metrics: unique ids, finite numbers and no paths."""
    for record in records:
        check_identifier("an event or metric id", record["id"])
        name, value = record["id"], record["value"]
        number = isinstance(value, numbers.Real) and not isinstance(value, bool)
        require(number and np.isfinite(value), f"{name}: value must be a finite number")
        require(record["source_class"] in SOURCE_CLASSES, f"{name}: bad source class")
        for key in ("title", "units", "assumption"):
            check_text(f"{name} {key}", record[key])
    ids = [record["id"] for record in records]
    require(len(set(ids)) == len(ids), "ids must be unique")


def coverage(
    present: Collection[str], reasons: Mapping[str, str]
) -> list[dict[str, Any]]:
    """For every showcase video: its channels, those missing and why.

    Raises ``ValueError`` when a video's missing channel has no reason.
    """
    wanted: dict[str, list[str]] = {}
    for name, row in load_dictionary().items():
        for video in row["videos"].split():
            wanted.setdefault(video, []).append(name)
    rows = []
    for video, ids in wanted.items():
        missing = [i for i in ids if i not in present]
        for name in missing:
            reason = reasons.get(name, "")
            check_text(f"coverage: the reason for {name}", reason)
            require(reason.strip(), f"coverage: {name}: say why it is missing")
        why = {name: reasons[name] for name in missing}
        rows.append(
            {"video": video, "channels": ids, "missing": missing, "reasons": why}
        )
    return rows
