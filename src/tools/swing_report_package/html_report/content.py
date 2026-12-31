"""What a report document must hold (#18234).

The document is JSON. It carries finished results: the report shows them and works
out no biomechanics of its own. ``items`` is keyed by showcase or package catalogue
id; an id with nothing to show gives an ``unavailable`` reason. All series of a
report share ``time_s``. ``null`` is a gap in a series.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from pathlib import PurePosixPath
from typing import Any, TypeAlias

from .explanations import load_explanations

Document: TypeAlias = dict[str, Any]

SCHEMA = "swing-report-content/1"
#: Fewer reference swings than this and a flag is shown as provisional. A display
#: choice of this report, not a statistical test.
ENOUGH_REFERENCES = 30
SEVERITIES = ("outlier", "watch", "info")
CHECK_STATES = ("pass", "warn", "fail", "unknown")
VIDEO_TYPES = (".mp4", ".webm")
IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".webp")

_KEYS: dict[str, tuple[set[str], set[str]]] = {  # required, optional
    "document": (
        {"schema", "title", "synthetic", "time_s", "events", "flags", "items"}
        | {"assumptions", "data_quality"},
        {"subtitle", "headline"},
    ),
    "event": ({"name", "time_s"}, set()),
    "headline": ({"label", "value", "unit"}, {"note"}),
    "flag": (
        {"title", "severity", "value", "unit", "basis", "explanation"},
        {"range", "reference_count", "item"},
    ),
    "item": (set(), {"charts", "videos", "images", "unavailable", "note"}),
    "chart": ({"title", "unit", "series"}, {"band"}),
    "series": ({"name", "values"}, set()),
    "band": ({"label", "low", "high"}, set()),
    "video": ({"label", "file"}, {"start_s", "speed"}),
    "image": ({"label", "file"}, set()),
    "assumption": ({"text", "effect"}, set()),
    "check": ({"check", "status", "detail"}, set()),
}


def _fail(where: str, why: str) -> None:
    raise ValueError(f"{where}: {why}")


def _record(value: Any, kind: str, where: str) -> Document:
    required, optional = _KEYS[kind]
    if type(value) is not dict:
        _fail(where, "must be an object")
    if missing := sorted(required - set(value)):
        _fail(where, f"lacks {', '.join(missing)}")
    if unknown := sorted(set(value) - required - optional):
        _fail(where, f"has unknown keys {', '.join(unknown)}")
    return value


def _records(owner: Document, key: str, kind: str, where: str) -> list[Document]:
    value = owner.get(key, [])
    if type(value) is not list:
        _fail(f"{where}{key}", "must be a list")
    return [_record(v, kind, f"{where}{key}/{i}") for i, v in enumerate(value)]


def _text(owner: Document, keys: str, where: str) -> None:
    for key in keys.split():
        value = owner.get(key, "-")
        if type(value) is not str or not value.strip():
            _fail(f"{where}/{key}", "must be text")


def _number(value: Any, where: str, *, gap: bool = False) -> None:
    if value is None and gap:
        return
    if type(value) not in (int, float) or not math.isfinite(value):
        _fail(where, "must be a finite number" + (" or null" if gap else ""))


def _numbers(value: Any, where: str, size: int | None = None, gap: bool = True) -> None:
    if type(value) is not list or (size is not None and len(value) != size):
        _fail(where, f"must be a list of {size if size is not None else 'numbers'}")
    for number in value:
        _number(number, where, gap=gap)


def _file(owner: Document, types: tuple[str, ...], where: str) -> None:
    name = owner["file"]
    path = PurePosixPath(name) if type(name) is str else PurePosixPath("/")
    local = not path.is_absolute() and ".." not in path.parts
    if not local or "\\" in str(name) or ":" in str(name):
        _fail(f"{where}/file", "must be a relative path inside the document's folder")
    if path.suffix.lower() not in types:
        _fail(f"{where}/file", f"must end in one of {', '.join(types)}")


def _flag(flag: Document, items: Mapping[str, Any], where: str) -> None:
    _text(flag, "title unit basis explanation", where)
    _number(flag["value"], f"{where}/value")
    if flag["severity"] not in SEVERITIES:
        _fail(f"{where}/severity", f"must be one of {', '.join(SEVERITIES)}")
    limits, count = flag.get("range"), flag.get("reference_count")
    if limits is not None:
        _numbers(limits, f"{where}/range", 2, gap=False)
        if limits[0] >= limits[1]:
            _fail(f"{where}/range", "must be low then high")
    if flag["severity"] == "outlier":
        if limits is None or count is None:
            raise ValueError(f"{where}: an outlier needs a range and a reference_count")
        if limits[0] <= flag["value"] <= limits[1]:
            _fail(where, "an outlier's value must lie outside its range")
    if count is not None and (type(count) is not int or count < 1):
        _fail(f"{where}/reference_count", "must be a positive whole number")
    if flag.get("item") is not None and flag["item"] not in items:
        _fail(f"{where}/item", "must name an item of this report")


def _item(item: Document, samples: int, where: str) -> None:
    _text(item, "note", where)
    if item.get("unavailable") is not None:
        _text(item, "unavailable", where)
    charts = _records(item, "charts", "chart", f"{where}/")
    for i, chart in enumerate(charts):
        at = f"{where}/charts/{i}"
        _text(chart, "title unit", at)
        series = _records(chart, "series", "series", f"{at}/")
        if not series:
            _fail(f"{at}/series", "must not be empty")
        if len({str(line["name"]) for line in series}) != len(series):
            _fail(f"{at}/series", "names must differ")
        for line in series:
            _text(line, "name", at)
            _numbers(line["values"], f"{at}/{line['name']}", samples)
        if chart.get("band") is not None:
            band = _record(chart["band"], "band", f"{at}/band")
            _text(band, "label", f"{at}/band")
            for side in ("low", "high"):
                _numbers(band[side], f"{at}/band/{side}", samples)
    videos = _records(item, "videos", "video", f"{where}/")
    for i, video in enumerate(videos):
        _text(video, "label", f"{where}/videos/{i}")
        _file(video, VIDEO_TYPES, f"{where}/videos/{i}")
        _number(video.get("start_s", 0), f"{where}/videos/{i}/start_s")
        speed = video.get("speed", 1)
        _number(speed, f"{where}/videos/{i}/speed")
        if speed <= 0:
            _fail(f"{where}/videos/{i}/speed", "must be positive")
    images = _records(item, "images", "image", f"{where}/")
    for i, image in enumerate(images):
        _text(image, "label", f"{where}/images/{i}")
        _file(image, IMAGE_TYPES, f"{where}/images/{i}")
    if bool(charts or videos or images) == (item.get("unavailable") is not None):
        _fail(where, "needs something to show, or else a reason under 'unavailable'")


def validate_document(value: Any) -> Document:
    """Return ``value`` once it is known to meet the contract above.

    Raises:
        ValueError: Naming the part that breaks the contract.
    """
    doc = _record(value, "document", "document")
    if doc["schema"] != SCHEMA:
        _fail("schema", f"must be {SCHEMA}")
    _text(doc, "title subtitle", "document")
    if type(doc["synthetic"]) is not bool:
        _fail("synthetic", "must be true or false")
    time = doc["time_s"]
    _numbers(time, "time_s", gap=False)
    if len(time) < 2 or any(b <= a for a, b in zip(time, time[1:], strict=False)):
        _fail("time_s", "must increase and hold at least two samples")
    for i, event in enumerate(_records(doc, "events", "event", "")):
        _text(event, "name", f"events/{i}")
        _number(event["time_s"], f"events/{i}/time_s")
        if not time[0] <= event["time_s"] <= time[-1]:
            _fail(f"events/{i}/time_s", "must lie within time_s")
    for i, entry in enumerate(_records(doc, "headline", "headline", "")):
        _text(entry, "label unit note", f"headline/{i}")
        _number(entry["value"], f"headline/{i}/value", gap=True)
    items = doc["items"]
    if type(items) is not dict:
        _fail("items", "must be an object")
    if unknown := sorted(set(items) - set(load_explanations()["items"])):
        _fail("items", f"no explanation exists for {', '.join(unknown)}")
    for name, item in items.items():
        _item(_record(item, "item", f"items/{name}"), len(time), f"items/{name}")
    for i, flag in enumerate(_records(doc, "flags", "flag", "")):
        _flag(flag, items, f"flags/{i}")
    for i, entry in enumerate(_records(doc, "assumptions", "assumption", "")):
        _text(entry, "text effect", f"assumptions/{i}")
    for i, entry in enumerate(_records(doc, "data_quality", "check", "")):
        _text(entry, "check detail", f"data_quality/{i}")
        if entry["status"] not in CHECK_STATES:
            _fail(f"data_quality/{i}/status", f"one of {', '.join(CHECK_STATES)}")
    return doc
