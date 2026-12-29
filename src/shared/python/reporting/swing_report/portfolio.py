"""The data behind a swing portfolio page: many swings and their comparisons (#17826).

``build_portfolio`` checks a portfolio document and computes everything a page
shows, through the swing report and comparison services. A portfolio holds embedded
documents only; a file name is refused.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
import re
from typing import Any

import numpy as np

from src.shared.python.anatomical_angles.wrist_release import WRIST_LABELS
from src.shared.python.biomechanics.conventions import finite_scalar

from .capture_comparison import compare_reports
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
# Base64 text of all videos together, about 48 MB of video.
MAX_VIDEO_CHARACTERS = 64 * 2**20
_ID = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
_VIDEO = re.compile(r"data:video/(mp4|webm);base64,[A-Za-z0-9+/]+={0,2}")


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
    media = doc["media"]
    if (
        type(media) is not str
        or not _VIDEO.fullmatch(media)
        or (len(media) - media.index(",") - 1) % 4
    ):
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
    entries: list[Document] = []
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
    videos = (entry["video"] for entry in entries if entry["video"] is not None)
    if sum(len(video["media"]) for video in videos) > MAX_VIDEO_CHARACTERS:
        raise ValueError("the videos are too large for one portfolio")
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


def build_portfolio(document: Any) -> Document:
    """Validate a portfolio document and return the data its page shows.

    Raises:
        ValueError: If any part breaks its contract, or names a file.
    """
    keys = {"kind", "schema_version", "title", "reports", "comparisons"}
    doc = object_with(document, keys, "portfolio")
    if doc["kind"] != PORTFOLIO or doc["schema_version"] != REPORT_VERSION:
        raise ValueError(f"expected a {PORTFOLIO} with schema_version {REPORT_VERSION}")
    title = text(doc["title"], "title")
    readings, entries = _entries(doc["reports"])
    return {
        "kind": PAGE,
        "schema_version": REPORT_VERSION,
        "title": title,
        "reports": entries,
        "comparisons": _comparisons(doc["comparisons"], readings),
        "wrist_labels": {
            name: {"coaching": label.coaching, "isb": label.isb}
            for name, label in WRIST_LABELS.items()
        },
    }
