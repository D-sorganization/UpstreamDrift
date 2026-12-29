"""The offline swing portfolio: one HTML file for many swings (#17826).

``build_portfolio`` checks a portfolio document and computes everything a page
shows. ``render_portfolio`` puts that page data and the renderer into one HTML file
that loads nothing. The web app draws the same page data with the same renderer
(``portfolio.mjs``), so the two cannot drift apart.

A portfolio holds embedded documents only. The command line turns file names into
documents before it gets here; the API refuses them.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping
import hashlib
from importlib.resources import files
import json
import math
import re
from typing import Any

import numpy as np

from src.shared.python.anatomical_angles.wrist_release import WRIST_LABELS
from src.shared.python.biomechanics.conventions import finite_scalar

from .capture_comparison import compare_reports, uncertainty_status
from .capture_report import (
    REPORT_VERSION,
    SWING,
    Document,
    SwingReading,
    object_with,
    read_report,
    text,
)

PORTFOLIO, PAGE = "portfolio", "portfolio_page"
# Reports, and comparisons, in one portfolio. Bounds the work of one request.
MAX_ENTRIES = 50
_ID = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
_VIDEO = re.compile(r"data:video/(mp4|webm);base64,[A-Za-z0-9+/]+={0,2}")
_IMPORT = re.compile(
    r"^import \{[^}]*\} from '\./portfolio_parts\.mjs';$", re.MULTILINE
)
_EXPORT = re.compile(r"^export (?=function|const)", re.MULTILINE)
_TOKEN = re.compile(r"@@([a-z]+)@@")


def _list(value: Any, where: str) -> list[Any]:
    if type(value) is not list:
        raise ValueError(f"{where} must be a list")
    return value


def _entries_of(value: Any, where: str) -> list[Any]:
    items = _list(value, where)
    if len(items) > MAX_ENTRIES:
        raise ValueError(f"{where} takes at most {MAX_ENTRIES} entries")
    return items


def _video(value: Any, where: str) -> Document:
    doc = object_with(value, {"media", "impact_s"}, where)
    if type(doc["media"]) is not str or not _VIDEO.fullmatch(doc["media"]):
        raise ValueError(f"{where}/media must be an embedded MP4 or WebM video")
    if finite_scalar(doc["impact_s"], f"{where}/impact_s") < 0:
        raise ValueError(f"{where}/impact_s must not be negative")
    return doc


def _inclination_deg(reading: SwingReading) -> float | None:
    """Angle between the functional swing plane and the ground."""
    if reading.kind != SWING:
        return None
    manifest = reading.document["manifest"]
    normal = np.array(manifest["conventions"]["plane"]["normal"])
    cosine = abs(normal[2]) / np.linalg.norm(normal)
    return math.degrees(math.acos(min(cosine, 1.0)))


def _entries(value: Any) -> tuple[dict[str, SwingReading], list[Document]]:
    readings: dict[str, SwingReading] = {}
    entries = []
    for index, item in enumerate(_entries_of(value, "reports")):
        where = f"reports/{index}"
        doc = object_with(item, {"id", "report", "video"}, where)
        name = doc["id"]
        if type(name) is not str or not _ID.fullmatch(name) or name in readings:
            raise ValueError(
                f"{where}/id must be unique: lowercase letters, digits and hyphens"
            )
        reading = readings[name] = read_report(doc["report"])
        if doc["video"] is not None and reading.kind != SWING:
            raise ValueError(f"{where}: an averaged reference has no video")
        entries.append(
            {
                "id": name,
                "report": reading.document,
                "plane_inclination_deg": _inclination_deg(reading),
                "video": (
                    None
                    if doc["video"] is None
                    else _video(doc["video"], f"{where}/video")
                ),
            }
        )
    if not any(reading.kind == SWING for reading in readings.values()):
        raise ValueError("a portfolio needs at least one swing")
    return readings, entries


def _comparisons(value: Any, readings: Mapping[str, SwingReading]) -> list[Document]:
    pages: list[Document] = []
    seen = set()
    for index, item in enumerate(_entries_of(value, "comparisons")):
        where = f"comparisons/{index}"
        doc = object_with(item, {"baseline", "comparison", "pairing"}, where)
        pair = (doc["baseline"], doc["comparison"])
        if any(type(name) is not str or name not in readings for name in pair):
            raise ValueError(f"{where} must name two reports of this portfolio")
        if pair[0] == pair[1]:
            raise ValueError(f"{where} must name two different reports")
        if pair in seen:
            raise ValueError(f"{where} repeats an earlier comparison")
        seen.add(pair)
        first, second = (readings[name].document for name in pair)
        result = compare_reports(first, second, pairing=doc["pairing"])
        pages.append({"baseline": pair[0], "comparison": pair[1], "result": result})
    return pages


def _simulated(
    value: Any, content: str, readings: Mapping[str, SwingReading], where: str
) -> Document:
    """Check the fields both What-If results share."""
    doc = object_with(value, {"report", "label", "provenance", content}, where)
    text(doc["label"], f"{where}/label")
    if doc["provenance"] != "simulated":
        raise ValueError(f"{where}/provenance must be simulated")
    name = doc["report"]
    if type(name) is not str or name not in readings or readings[name].kind != SWING:
        raise ValueError(f"{where}/report must name a swing of this portfolio")
    return doc


def _dispersion(value: Any, readings: Mapping[str, SwingReading]) -> Document:
    where = "what_if/dispersion"
    doc = _simulated(value, "shots_m", readings, where)
    shots = _list(doc["shots_m"], f"{where}/shots_m")
    if len(shots) < 2 or any(type(s) is not list or len(s) != 2 for s in shots):
        raise ValueError(f"{where}/shots_m needs two or more [right, forward] pairs")
    points = np.array([[finite_scalar(v, where) for v in shot] for shot in shots])
    summary = {
        "count": len(points),
        "mean_m": points.mean(axis=0).tolist(),
        "sd_m": points.std(axis=0, ddof=1).tolist(),
    }
    return {**doc, "summary": summary}


def _sensitivity(value: Any, readings: Mapping[str, SwingReading]) -> Document:
    where = "what_if/sensitivity"
    doc = _simulated(value, "rows", readings, where)
    rows = []
    for index, item in enumerate(_list(doc["rows"], f"{where}/rows")):
        at = f"{where}/rows/{index}"
        labels = {"parameter", "units", "metric", "metric_units"}
        row = object_with(item, labels | {"change", "delta", "bounds"}, at)
        for key in labels:
            text(row[key], f"{at}/{key}")
        finite_scalar(row["change"], f"{at}/change")
        delta = finite_scalar(row["delta"], f"{at}/delta")
        bounds = _list(row["bounds"], f"{at}/bounds")
        if len(bounds) != 2:
            raise ValueError(f"{at}/bounds must be a low and a high limit")
        low, high = (finite_scalar(bound, f"{at}/bounds") for bound in bounds)
        if not low <= delta <= high:
            raise ValueError(f"{at}/delta must lie inside its bounds")
        rows.append({**row, "status": uncertainty_status(low, high)})
    if not rows:
        raise ValueError(f"{where}/rows needs one or more rows")
    return {**doc, "rows": rows}


def build_portfolio(document: Any) -> Document:
    """Validate a portfolio document and return the data its page shows.

    Raises:
        ValueError: If any part breaks its contract, or names a file.
    """
    keys = {"kind", "schema_version", "title", "reports", "comparisons", "what_if"}
    doc = object_with(document, keys, "portfolio")
    if doc["kind"] != PORTFOLIO or doc["schema_version"] != REPORT_VERSION:
        raise ValueError(f"expected a {PORTFOLIO} with schema_version {REPORT_VERSION}")
    readings, entries = _entries(doc["reports"])
    what_if = object_with(doc["what_if"], {"dispersion", "sensitivity"}, "what_if")
    readers = {"dispersion": _dispersion, "sensitivity": _sensitivity}
    return {
        "kind": PAGE,
        "schema_version": REPORT_VERSION,
        "title": text(doc["title"], "title"),
        "reports": entries,
        "comparisons": _comparisons(doc["comparisons"], readings),
        "what_if": {
            name: None if what_if[name] is None else read(what_if[name], readings)
            for name, read in readers.items()
        },
        "wrist_labels": {
            name: {"coaching": label.coaching, "isb": label.isb}
            for name, label in WRIST_LABELS.items()
        },
    }


def _compact(value: Any) -> Any:
    """Round to seven digits, far finer than any reported limit, to save space."""
    if type(value) is float:
        return float(f"{value:.7g}")
    if type(value) is list:
        return [_compact(item) for item in value]
    if type(value) is dict:
        return {key: _compact(item) for key, item in value.items()}
    return value


def render_portfolio(page: Document) -> str:
    """Return one self-contained HTML file for :func:`build_portfolio` output.

    Postcondition: the file loads nothing, and its content policy allows only the
    script it carries.
    """
    source = files(__package__)
    template, style, parts, views = (
        source.joinpath(name).read_text("utf-8")
        for name in (
            "portfolio.html",
            "portfolio.css",
            "portfolio_parts.mjs",
            "portfolio.mjs",
        )
    )
    # One script: the modules in order, without the import that joins them.
    renderer = _EXPORT.sub("", f"{parts}\n{_IMPORT.sub('', views)}")
    script = (
        f"{renderer}\nmountPortfolio(document.getElementById('app'), "
        "JSON.parse(document.getElementById('page').textContent), { links: true });\n"
    )
    data = json.dumps(
        _compact(page), allow_nan=False, ensure_ascii=True, separators=(",", ":")
    )
    for character in "<>&":
        data = data.replace(character, f"\\u{ord(character):04x}")
    tokens = {
        "policy": base64.b64encode(hashlib.sha256(script.encode()).digest()).decode(),
        "style": style,
        "script": script,
        "page": data,
    }
    return _TOKEN.sub(lambda match: tokens[match[1]], template)
