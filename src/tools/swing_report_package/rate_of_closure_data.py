"""Rate-of-closure measures as report channels and viewer fields (#18584)."""

from __future__ import annotations

import numpy as np

from src.shared.python.biomechanics.rate_of_closure import RateOfClosure
from src.tools.swing_report_package.report_data import Channel, Scalar

#: Report channel id -> (viewer label, ``RateOfClosure`` field).
_SERIES = {
    "closure_deg_s": ("Handle twist velocity", "handle_twist_rad_s"),
    "swing_plane_velocity_deg_s": ("Swing plane velocity", "swing_plane_rad_s"),
    "clubhead_closing_deg_s": ("Clubhead closing velocity", "closing_rad_s"),
}


def closure_channels(result: RateOfClosure, source_class: str) -> dict[str, Channel]:
    """The three rates in deg/s, keyed by report data dictionary channel."""
    return {
        name: Channel(np.degrees(getattr(result, field)), source_class)
        for name, (_, field) in _SERIES.items()
    }


def closure_metrics(result: RateOfClosure, source_class: str) -> list[Scalar]:
    """Values at impact; a value the data cannot give is left out."""
    at = result.at_impact
    rows = [
        (name, label, getattr(at, field), np.degrees(1.0), "deg/s")
        for name, (label, field) in _SERIES.items()
    ]
    rows.append(
        (
            "figure_8_closing",
            "Closing velocity from the Figure 8 relation",
            at.figure_8_closing_rad_s,
            np.degrees(1.0),
            "deg/s",
        )
    )
    rows.append(
        (
            "twist_to_closing",
            "Twist to closing ratio",
            at.twist_to_closing_ratio,
            1,
            "1",
        )
    )
    return [
        Scalar(f"{name}_at_impact", f"{label} at impact", value * k, unit, source_class)
        for name, label, value, k, unit in rows
        if value is not None
    ]


def twist_release_event(result: RateOfClosure, source_class: str) -> list[Scalar]:
    """The Twist Release Point (p. 33), or nothing when HTV never turns closing."""
    time = result.twist_release_time_s
    if time is None:
        return []
    return [Scalar("twist_release", "Twist Release", time, "s", source_class)]


def closure_scene_fields(result: RateOfClosure) -> dict[str, np.ndarray]:
    """The model viewer's ``closure`` layer on the samples of ``result``."""
    values = [np.degrees(getattr(result, field)) for _, field in _SERIES.values()]
    return {
        "closure_names": np.array([label for label, _ in _SERIES.values()]),
        "closure_deg_s": np.stack(values, axis=1),
    }
