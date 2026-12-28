"""Offline comparison of angular velocity vectors from recorded swings."""

from __future__ import annotations

import base64
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from html import escape
from importlib.resources import files

from .golf_trajectory import GolfTrajectory
from .rotation_directions import direction_samples


def direction_html(
    trials: Sequence[tuple[GolfTrajectory, int]],
    pairs: Mapping[str, tuple[str, str]],
    *,
    event: str,
    max_step_ms: float,
    window_ms: tuple[float, float] = (-250, 100),
    note: str = "",
) -> str:
    """Render a private report on native clocks with trial zero as reference.

    Each trial needs an index for the same observed or explicitly estimated
    event. The browser retains derived speeds, angles and provenance labels.
    Only choose source labels and notes suitable for the recipient.
    """
    start, end = map(float, window_ms)
    if not (
        math.isfinite(start)
        and math.isfinite(end)
        and start <= 0 <= end
        and end > start
    ):
        raise ValueError("A finite interval must include the anchor")
    if not event.strip() or not pairs or any(not label.strip() for label in pairs):
        raise ValueError("Name each pair and the event")
    if not trials or len({s.source.strip() for s, _ in trials}) != len(trials):
        raise ValueError("Provide uniquely named trials")
    records = []
    for swing, anchor in trials:
        views = []
        for segments in pairs.values():
            samples = direction_samples(
                swing, segments, anchor, max_step_ms=max_step_ms
            )
            views.append(
                [
                    asdict(row)
                    for row in samples
                    if start - 1e-9 <= row.time_ms <= end + 1e-9
                ]
            )
        records.append(
            {
                "source": swing.source,
                "world": swing.world_frame,
                "calibration": swing.calibration_id,
                "views": views,
            }
        )
    model = {
        "event": event,
        "note": note,
        "maxStep": float(max_step_ms),
        "window": [start, end],
        "pairs": [(name, a, b) for name, (a, b) in pairs.items()],
        "trials": records,
    }
    template = files(__package__).joinpath("direction_report.html").read_text("utf-8")
    script = template.split("<script>")[1].split("</script>")[0]
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode("ascii")
    data = escape(json.dumps(model, allow_nan=False, separators=(",", ":")))
    return template.replace("@@hash@@", digest).replace("@@model@@", data)
