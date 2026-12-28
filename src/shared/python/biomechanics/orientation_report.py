"""Export a standalone, time-aligned orientation replay for coaching review."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from html import escape
from importlib.resources import files

import numpy as np

from .golf_trajectory import GolfTrajectory
from .orientation_replay import OrientationView, orientation_trace


def orientation_html(
    trials: Sequence[tuple[GolfTrajectory, int]],
    views: Mapping[str, OrientationView],
    *,
    event: str,
    anchors_ms: Sequence[float] = (0,),
    window_ms: tuple[float, float] = (-250, 100),
    note: str = "",
) -> str:
    """Return local HTML with event-relative curves for each view and pin.

    Pair each trial with its own sample index for the same explicitly named
    event. For disclosure review, all included curves, source labels, frames,
    calibration labels and notes travel with the file. No positions, raw
    matrices, recordings or third-party scripts are needed in the browser.
    """
    if not event.strip() or not views or any(not name.strip() for name in views):
        raise ValueError("Name the event and each segment view")
    labels = [swing.source.strip() for swing, _ in trials]
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("Provide one or more uniquely named trials")
    anchors = tuple(float(t) for t in anchors_ms)
    if (
        not anchors
        or len(set(anchors)) != len(anchors)
        or not np.isfinite(anchors).all()
    ):
        raise ValueError("Provide distinct finite anchor offsets")

    rows = []
    for swing, index in trials:
        traces = [
            [
                asdict(
                    orientation_trace(
                        swing, view, index, anchor_ms=offset, window_ms=window_ms
                    )
                )
                for offset in anchors
            ]
            for view in views.values()
        ]
        rows.append(
            {
                "source": swing.source,
                "world": swing.world_frame,
                "calibration": swing.calibration_id,
                "traces": traces,
            }
        )
    study = {
        "event": event,
        "window": [float(t) for t in window_ms],
        "views": list(views),
        "anchors": anchors,
        "trials": rows,
    }
    template = files(__package__).joinpath("orientation_report.html").read_text("utf-8")
    script = template.split("<script>")[1].split("</script>")[0]
    digest = hashlib.sha256(script.encode()).digest()
    tokens = {
        "policy": base64.b64encode(digest).decode("ascii"),
        "note": escape(note),
        "study": escape(json.dumps(study, allow_nan=False, separators=(",", ":"))),
    }
    return re.sub(r"@@([a-z]+)@@", lambda match: tokens[match[1]], template)
