"""Core offline swing portfolio renderer (Slice 1, Refs #17826).

Validates a portfolio; renders one offline HTML file (assets in later slices).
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

from .capture_comparison import compare_reports
from .capture_report import REPORT_VERSION, SWING, Document, SwingReading, read_report

PORTFOLIO, PAGE = "portfolio", "portfolio_page"
_ID = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
_VIDEO = re.compile(r"data:video/(mp4|webm);base64,[A-Za-z0-9+/]+={0,2}")
_TOKEN = re.compile(r"@@([a-z]+)@@")
_EXTERNAL = re.compile(r"https?://", re.IGNORECASE)
_DEFAULT_STYLE = "body{margin:0;font-family:system-ui,sans-serif}"
_DEFAULT_SCRIPT = "document.getElementById('app').textContent=JSON.parse(document.getElementById('page').textContent).title??'';\n"


def object_with(value: Any, keys: set[str], where: str) -> Document:
    if type(value) is not dict or set(value) != keys:
        raise ValueError(f"{where} must be a JSON object with fields {sorted(keys)}")
    return value


def text(value: Any, where: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{where} must be non-empty text")
    return value


def _finite(value: Any, where: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{where} must be a finite real number, not bool")
    return finite_scalar(value, where)


def uncertainty_status(low: float, high: float) -> str:
    return "exceeds_uncertainty" if low > 0 or high < 0 else "within_uncertainty"


def _list(value: Any, where: str) -> list[Any]:
    if type(value) is not list:
        raise ValueError(f"{where} must be a list")
    return value


def _video(value: Any, where: str) -> Document:
    doc = object_with(value, {"media", "impact_s"}, where)
    if type(doc["media"]) is not str or not _VIDEO.fullmatch(doc["media"]):
        raise ValueError(f"{where}/media must be an embedded MP4 or WebM video")
    if _finite(doc["impact_s"], f"{where}/impact_s") < 0:
        raise ValueError(f"{where}/impact_s must not be negative")
    return doc


def _entries(value: Any) -> tuple[dict[str, SwingReading], list[Document]]:
    readings: dict[str, SwingReading] = {}
    entries: list[Document] = []
    for index, item in enumerate(_list(value, "reports")):
        where = f"reports/{index}"
        doc = object_with(item, {"id", "report", "video"}, where)
        name = doc["id"]
        if type(name) is not str or not _ID.fullmatch(name) or name in readings:
            raise ValueError(f"{where}/id must be unique: lowercase, digits, hyphens")
        reading = readings[name] = read_report(doc["report"])
        if doc["video"] is not None and reading.kind != SWING:
            raise ValueError(f"{where}: an averaged reference has no video")
        video = None if doc["video"] is None else _video(doc["video"], f"{where}/video")
        incl = None
        if reading.kind == SWING:
            normal = np.array(
                reading.document["manifest"]["conventions"]["plane"]["normal"]
            )
            norm = float(np.linalg.norm(normal))
            if not math.isfinite(norm) or norm == 0:
                raise ValueError("plane normal must be finite and non-zero")
            incl = math.degrees(math.acos(min(abs(float(normal[2])) / norm, 1.0)))
        entries.append(
            {
                "id": name,
                "report": reading.document,
                "plane_inclination_deg": incl,
                "video": video,
            }
        )
    if not any(r.kind == SWING for r in readings.values()):
        raise ValueError("a portfolio needs at least one swing")
    return readings, entries


def _comparisons(value: Any, readings: Mapping[str, SwingReading]) -> list[Document]:
    pages: list[Document] = []
    seen: set[tuple[str, str]] = set()
    for index, item in enumerate(_list(value, "comparisons")):
        where = f"comparisons/{index}"
        doc = object_with(item, {"baseline", "comparison", "pairing"}, where)
        pair = [doc["baseline"], doc["comparison"]]
        if any(type(n) is not str or n not in readings for n in pair):
            raise ValueError(f"{where} must name two reports of this portfolio")
        if pair[0] == pair[1]:
            raise ValueError(f"{where} must name two different reports")
        if (pair[0], pair[1]) in seen:
            raise ValueError(f"{where} duplicates comparison {pair[0]}->{pair[1]}")
        seen.add((pair[0], pair[1]))
        first, second = (readings[n].document for n in pair)
        result = compare_reports(first, second, pairing=doc["pairing"])
        pages.append({"baseline": pair[0], "comparison": pair[1], "result": result})
    return pages


def _simulated(
    value: Any, content: str, readings: Mapping[str, SwingReading], where: str
) -> Document:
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
    points = np.array(
        [[_finite(v, where) for v in shot] for shot in shots], dtype=float
    )
    summary = {
        "count": int(len(points)),
        "mean_m": points.mean(axis=0).tolist(),
        "sd_m": points.std(axis=0, ddof=1).tolist(),
    }
    return {**doc, "summary": summary}


def _sensitivity(value: Any, readings: Mapping[str, SwingReading]) -> Document:
    where = "what_if/sensitivity"
    doc = _simulated(value, "rows", readings, where)
    rows: list[Document] = []
    labels = {"parameter", "units", "metric", "metric_units"}
    for index, item in enumerate(_list(doc["rows"], f"{where}/rows")):
        at = f"{where}/rows/{index}"
        row = object_with(item, labels | {"change", "delta", "bounds"}, at)
        for key in labels:
            text(row[key], f"{at}/{key}")
        _finite(row["change"], f"{at}/change")
        delta = _finite(row["delta"], f"{at}/delta")
        bounds = _list(row["bounds"], f"{at}/bounds")
        if len(bounds) != 2:
            raise ValueError(f"{at}/bounds must be a low and a high limit")
        low, high = (_finite(b, f"{at}/bounds") for b in bounds)
        if not low <= delta <= high:
            raise ValueError(f"{at}/delta must lie inside its bounds")
        rows.append({**row, "status": uncertainty_status(low, high)})
    if not rows:
        raise ValueError(f"{where}/rows needs one or more rows")
    return {**doc, "rows": rows}


def build_portfolio(document: Any) -> Document:
    try:
        json.dumps(document, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "portfolio document must be finite JSON (allow_nan=False)"
        ) from exc
    doc = object_with(
        document,
        {"kind", "schema_version", "title", "reports", "comparisons", "what_if"},
        "portfolio",
    )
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
            n: None if what_if[n] is None else read(what_if[n], readings)
            for n, read in readers.items()
        },
        "wrist_labels": {
            n: {"coaching": label.coaching, "isb": label.isb}
            for n, label in WRIST_LABELS.items()
        },
    }


def _compact(value: Any) -> Any:
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("page must be finite JSON (allow_nan=False)")
        return float(f"{value:.7g}")
    if type(value) is list:
        return [_compact(i) for i in value]
    if type(value) is dict:
        return {k: _compact(v) for k, v in value.items()}
    return value


def _resource_text(name: str, default: str) -> str:
    try:
        return files(__package__).joinpath(name).read_text("utf-8")  # type: ignore[return-value]
    except (FileNotFoundError, ModuleNotFoundError, TypeError, ValueError):
        return default


def render_portfolio(
    page: Document, *, style: str | None = None, script: str | None = None
) -> str:
    """One offline HTML file; reject breakout/external assets before CSP hashing."""
    style_text = _DEFAULT_STYLE if style is None else style
    script_text = _DEFAULT_SCRIPT if script is None else script
    if "</script" in script_text.lower():
        raise ValueError("injected script must not contain raw </script>")
    if "</style" in style_text.lower():
        raise ValueError("injected style must not contain raw </style>")
    if _EXTERNAL.search(script_text) or _EXTERNAL.search(style_text):
        raise ValueError("injected script/style must not fetch external URLs")
    template = _resource_text("portfolio.html", "")
    if not template:
        raise ValueError("portfolio.html template is missing")
    data = json.dumps(
        _compact(page), allow_nan=False, ensure_ascii=True, separators=(",", ":")
    )
    for ch in "<>&":
        data = data.replace(ch, f"\\u{ord(ch):04x}")
    payload = script_text if script_text.endswith("\n") else script_text + "\n"
    tokens = {
        "policy": base64.b64encode(hashlib.sha256(payload.encode()).digest()).decode(),
        "style": style_text,
        "script": payload,
        "page": data,
    }
    rendered = _TOKEN.sub(lambda m: tokens[m[1]], template)
    if (
        "default-src 'none'" not in rendered
        or f"sha256-{tokens['policy']}" not in rendered
    ):
        raise ValueError("portfolio.html must declare strict offline CSP")
    return rendered
