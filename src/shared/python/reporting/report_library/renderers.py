"""Deterministic chart renderer for the wrapped WP1 lane (#18326).

Pure functions of the input channel: same input, same bytes, every time.
Run-twice variance is measured by the core rendering twice and comparing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from typing import Any

SIZES = {"standard": (600, 400), "large": (1200, 800)}


def render_csv(time_s: Sequence[float], values: Sequence[float]) -> bytes:
    """Render the deterministic CSV data product."""
    lines = ["time_s,value"]
    lines.extend(f"{t:.17g},{v:.17g}" for t, v in zip(time_s, values, strict=True))
    return ("\n".join(lines) + "\n").encode("utf-8")


def render_svg(time_s: Sequence[float], values: Sequence[float], size: str) -> bytes:
    """Render the deterministic SVG chart for ``size``."""
    width, height = SIZES[size]
    lo_t, hi_t = time_s[0], time_s[-1]
    lo_v, hi_v = min(values), max(values)
    span_v = (hi_v - lo_v) or 1.0
    span_t = (hi_t - lo_t) or 1.0
    pad = 20
    points = " ".join(
        f"{pad + (t - lo_t) / span_t * (width - 2 * pad):.3f},"
        f"{height - pad - (v - lo_v) / span_v * (height - 2 * pad):.3f}"
        for t, v in zip(time_s, values, strict=True)
    )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
        f'<polyline fill="none" stroke="black" points="{points}"/></svg>\n'
    )
    return svg.encode("utf-8")


def render_chart_data(channel: Mapping[str, Any], size: str) -> bytes:
    """Render the JSON chart-data product."""
    doc = {
        "time_s": list(channel["time_s"]),
        "values": list(channel["values"]),
        "units": channel["units"],
        "frame": channel["frame"],
        "source_class": channel["source_class"],
        "size": size,
    }
    return (json.dumps(doc, sort_keys=True) + "\n").encode("utf-8")
