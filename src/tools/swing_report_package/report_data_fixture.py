"""Made-up curves, without physical meaning, for every dictionary channel (#18229)."""

from __future__ import annotations

import numpy as np

from src.tools.swing_report_package import report_data as rd

BODIES = ("pelvis", "thorax", "lead_arm", "club")
LABELS = {"ground": ("lead_foot", "trail_foot"), "reference": ("pelvis", "thorax")}
_AXES = {"xy": 2, "xyz": 3, "wxyz": 4, "in_plane": 2}
_SIZE = {"N": 300.0, "N m": 20.0, "J": 150.0, "W": 1500.0, "deg/s": 900.0, "deg": 60.0}


def synthetic_report_data(samples: int = 121) -> rd.ReportData:
    """A complete made-up swing of ``samples`` times (at least two) over 1.2 s."""
    phase = np.linspace(0.0, 1.0, samples)
    channels = {}
    for name, row in rd.load_dictionary().items():
        parts = row["components"].split()
        labels = LABELS.get(row["table"], BODIES) if "labels" in parts else ()
        width = max(len(labels), 1) * max(_AXES.get(part, 1) for part in [*parts, ""])
        lag = np.arange(width) / 10.0
        values = np.sin(np.pi * (phase[:, None] - lag)) * _SIZE.get(row["units"], 1.0)
        if name.startswith("segment_quat"):
            half = 0.5 * (phase[:, None] + lag[: len(labels)])
            values = np.stack([np.cos(half), 0 * half, 0 * half, np.sin(half)], axis=-1)
        if row["sign"] == "Never negative":
            values = np.abs(values)
        if name == "axis_direction":
            values /= np.linalg.norm(values, axis=1, keepdims=True)
        channels[name] = rd.Channel(values, "estimated", labels, None, "Made-up curve")
    times = {"address": 0.0, "top": 0.8, "impact": 1.05, "finish": 1.2}
    return rd.ReportData(
        time_s=1.2 * phase,
        channels=channels,
        target_direction=(1.0, 0.0, 0.0),
        handedness="right",
        synthetic=True,
        events=[rd.Scalar(k, k.title(), t, "s", "estimated") for k, t in times.items()],
        metrics=[
            rd.Scalar("clubhead_speed", "Clubhead Speed", 45.0, "m/s", "fitted"),
            rd.Scalar(
                "carry", "Carry", 230.0, "m", "estimated", "Assumed centre strike"
            ),
        ],
    )
