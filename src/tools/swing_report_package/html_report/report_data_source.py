"""Turn a report data folder (#18229) into a report document (#18234).

The folder's manifest says which channels each showcase item needs and which are
missing. This module arranges them in charts and works out nothing new. A folder that
fails ``validate_report_data`` is refused, so a wrong unit never reaches a page. The
folder holds no flags, so the document has none and says so.
"""

from __future__ import annotations

from collections.abc import Sequence
import csv
import json
import math
from pathlib import Path
import re

from ..report_data import validate_report_data
from ..runner import content_hash
from .content import SCHEMA, Document, validate_document
from .explanations import load_explanations

_BAND = ("tour_low_deg", "tour_high_deg")
#: File names the contract allows: no folder part, so nothing outside is read.
_FILE = re.compile(r"[a-z_]+\.(csv|json|parquet)")
_Columns = dict[str, list[float | None]]


def _words(name: str) -> str:
    return name.replace("_", " ").capitalize() if len(name) > 1 else name


def _data_file(folder: Path, file: Document) -> Path:
    """The path of a file the manifest lists, once its name is checked."""
    name = file["path"]
    if type(name) is not str or not _FILE.fullmatch(name):
        raise ValueError(f"{name!r} is not a file name of a data folder")
    path = (folder / name).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError(f"{name} leads out of the data folder")
    return path


def _text(folder: Path, file: Document) -> str:
    """The text of a file the manifest lists, once its name and hash are checked."""
    path = _data_file(folder, file)
    if content_hash(path) != file["sha256"]:
        raise ValueError(f"{path.name} was changed after it was written")
    return path.read_text("utf-8")


def _manifest(folder: Path) -> Document:
    """The manifest of ``folder``, once the whole folder passes validation.

    File names are checked first, so validation reads nothing outside the folder.
    """
    manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
    known = manifest["schema"] == "upstreamdrift.report_data"
    if not known or not manifest["schema_version"].startswith("1."):
        raise ValueError(f"{folder.name}: not report data of version 1")
    for table in manifest["tables"]:
        for file in table["files"].values():
            _data_file(folder, file)
    return validate_report_data(folder)


def _read(folder: Path) -> tuple[Document, _Columns]:
    """The manifest, and every number column of its tables."""
    try:
        manifest = _manifest(folder)
        columns: _Columns = {}
        for table in manifest["tables"]:
            if table["id"] not in {c["table"] for c in manifest["channels"]}:
                continue
            text = _text(folder, table["files"]["csv"])
            head, *rows = csv.reader(text.splitlines())
            for name, cells in zip(head, zip(*rows, strict=True), strict=True):
                values = [float(cell) if cell else math.nan for cell in cells]
                made = [v if math.isfinite(v) else None for v in values]
                if columns.setdefault(name, made) != made:
                    raise ValueError(f"{name} differs between tables")
        return manifest, columns
    except (AttributeError, ImportError, KeyError, OSError, TypeError) as error:
        raise ValueError(f"{folder.name}: unreadable report data: {error}") from error


def _records(folder: Path, manifest: Document, *names: str) -> list[list[Document]]:
    files = {table["id"]: table["files"].get("json") for table in manifest["tables"]}
    return [
        json.loads(_text(folder, files[name])) if files.get(name) else []
        for name in names
    ]


def _charts(channels: Sequence[Document], columns: _Columns) -> list[Document]:
    """One chart per quantity: cases, labels or axes that compare share a chart.

    A title "Grip Force: Total" is the case "Total" of the quantity "Grip Force".
    """
    charts: dict[tuple[str, str], Document] = {}
    for channel in channels:
        quantity, _, case = channel["title"].partition(": ")
        for column in channel["columns"]:
            parts = [_words(part) for part in column.split("__")[1:]]
            split = parts if case else parts[:-1]
            title = ", ".join([quantity, *split])
            name = case or (parts[-1] if parts else quantity)
            unit = "no unit" if channel["units"] == "1" else channel["units"]
            chart = charts.setdefault(
                (title, unit), {"title": title, "unit": unit, "series": []}
            )
            chart["series"].append({"name": name, "values": columns[column]})
    return list(charts.values())


def _add_band(charts: Sequence[Document], columns: _Columns) -> None:
    for chart in charts:
        label = chart["title"].rpartition(", ")[2]
        for column in list(columns):
            stem, _, name = column.partition("__")
            if stem == _BAND[0] and _words(name) == label:
                low, high = columns[column], columns[f"{_BAND[1]}__{name}"]
                chart["band"] = {"label": "Reference range", "low": low, "high": high}


def _items(manifest: Document, columns: _Columns) -> Document:
    channels = {channel["id"]: channel for channel in manifest["channels"]}
    items: Document = {}
    for entry in manifest["coverage"]:
        held = [channels[name] for name in entry["channels"] if name in channels]
        missing = ", ".join(entry["missing"])
        if not held:
            reason = f"The data folder lacks {missing}."
            items[entry["video"]] = {"unavailable": reason}
            continue
        item: Document = {"charts": _charts(held, columns)}
        if set(_BAND) <= set(channels) and entry["video"] == "tour-average":
            _add_band(item["charts"], columns)
        if missing:
            item["note"] = f"Not in the data folder: {missing}."
        items[entry["video"]] = item
    return items


def _quality(manifest: Document, columns: _Columns) -> list[Document]:
    channels = manifest["channels"]

    def titles(chosen: Sequence[Document]) -> str:
        return ", ".join(channel["title"] for channel in chosen) or "None"

    gaps = [c for c in channels if any(None in columns[n] for n in c["columns"])]
    vague = [c for c in channels if c["uncertainty"] is None]
    checks = [
        ("Channels with missing samples", "warn" if gaps else "pass", titles(gaps)),
        (
            "Channels without a stated uncertainty",
            "unknown" if vague else "pass",
            f"{len(vague)} of {len(channels)}",
        ),
        ("Flags and outliers", "unknown", "The data folder holds no flags."),
    ]
    for kind in ("measured", "fitted", "estimated"):
        chosen = [c for c in channels if c["source_class"] == kind]
        if chosen:
            state = "pass" if kind == "measured" else "warn"
            checks.append((f"{kind.capitalize()} channels", state, titles(chosen)))
    return [{"check": c, "status": s, "detail": d} for c, s, d in checks]


def _assumptions(manifest: Document, metrics: Sequence[Document]) -> list[Document]:
    affected: dict[str, list[str]] = {}
    for owner in (*manifest["channels"], *metrics):
        text = owner.get("note") or owner.get("assumption")
        if text:
            affected.setdefault(text, []).append(owner["title"])
    return [{"text": t, "effect": ", ".join(names)} for t, names in affected.items()]


def document_from_report_data(
    folder: Path, *, title: str = "Swing Report", videos: Path | None = None
) -> Document:
    """The report document of ``folder``.

    ``videos`` holds files named after an item, such as ``sway.mp4``; the document
    names them relative to it. Their place on the swing's clock is unknown, so they
    do not follow the charts.

    Raises:
        ValueError: If the folder is no valid report data of version 1.
    """
    manifest, columns = _read(folder)
    events, metrics = _records(folder, manifest, "events", "metrics")
    items = _items(manifest, columns)
    for name in load_explanations()["items"]:
        path = videos / f"{name}.mp4" if videos else None
        if path and path.is_file():
            item = items.setdefault(name, {})
            item.pop("unavailable", None)
            item["videos"] = [{"label": "Showcase Video", "file": path.name}]
    return validate_document(
        {
            "schema": SCHEMA,
            "title": title,
            "synthetic": manifest["synthetic"],
            "time_s": columns["time_s"],
            "events": [{"name": e["title"], "time_s": e["value"]} for e in events],
            "headline": [
                {
                    "label": metric["title"],
                    "value": metric["value"],
                    "unit": metric["units"],
                    "note": _words(metric["source_class"]),
                }
                for metric in metrics
            ],
            "flags": [],
            "items": items,
            "assumptions": _assumptions(manifest, metrics),
            "data_quality": _quality(manifest, columns),
        }
    )
