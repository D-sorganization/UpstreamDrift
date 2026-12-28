"""Local hand path comparison and unresampled CSV export."""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import asdict
from html import escape
from importlib.resources import files
from io import StringIO

from .hand_path import HandPath, HandSample, MaybePoint, Point


def _label(text: str) -> str:
    """Protect spreadsheet text fields while leaving numeric columns numeric."""
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text


def _coordinates(point: MaybePoint) -> Point | tuple[None, None, None]:
    """Write a missing point as three empty fields."""
    return point if point is not None else (None, None, None)


def _relative(sample: HandSample) -> MaybePoint:
    """Express a visible midpoint relative to the waist without changing axes."""
    if sample.midpoint is None or sample.waist is None:
        return None
    x, y, z = sample.midpoint
    a, b, c = sample.waist
    return x - a, y - b, z - c


def hand_csv(path: HandPath) -> str:
    """Export ordered native observations in metres with an explicit event."""
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    labels = ("source", "calibration", "event", "left_site", "right_site", "waist_site")
    prefix = tuple(
        map(
            _label,
            (
                path.source,
                path.calibration,
                path.event,
                path.sites.left,
                path.sites.right,
                path.sites.waist,
            ),
        )
    )
    coordinates = [
        f"{part}_{axis}_m"
        for part in ("left", "right", "mid", "waist", "relative")
        for axis in "xyz"
    ]
    writer.writerow(
        (
            *labels,
            "stance_index",
            "event_index",
            "index",
            "offset_ms",
            *coordinates,
            "reach_m",
        )
    )
    for row in path.samples:
        writer.writerow(
            (
                *prefix,
                path.stance_index,
                path.event_index,
                row.index,
                row.time_ms,
                *_coordinates(row.left),
                *_coordinates(row.right),
                *_coordinates(row.midpoint),
                *_coordinates(row.waist),
                *_coordinates(_relative(row)),
                row.reach_m,
            )
        )
    return stream.getvalue()


def _encode(raw: bytes) -> str:
    """Serialize browser data without line wrapping."""
    return base64.b64encode(raw).decode("ascii")


def hand_html(paths: Sequence[HandPath], *, note: str = "") -> str:
    """Build a standalone replay for recordings aligned to a common event.

    Exported files include all named sites, positions, labels and embedded
    CSVs. Review the selected sources and note before sharing.
    """
    if len(paths) < 2 or len({p.source.strip() for p in paths}) != len(paths):
        raise ValueError("Choose at least two distinct recordings")
    if len({p.event for p in paths}) != 1:
        raise ValueError("Align all recordings to one event definition")
    start = max(p.samples[0].time_ms for p in paths)
    end = min(p.samples[-1].time_ms for p in paths)
    if start >= end:
        raise ValueError("A common time interval is required")
    data = [{**asdict(p), "csv": _encode(hand_csv(p).encode())} for p in paths]
    page = files(__package__).joinpath("hand_report.html").read_text("utf-8")
    script = page.split("<script>")[1].split("</script>")[0].encode()
    values = {
        "policy": _encode(hashlib.sha256(script).digest()),
        "note": escape(note),
        "study": escape(json.dumps(data, allow_nan=False, separators=(",", ":"))),
    }
    return re.sub(r"@@([a-z]+)@@", lambda m: values[m[1]], page)
