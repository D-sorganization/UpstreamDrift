"""Aligned plots of the interface wrench, both swings on identical scales."""

from __future__ import annotations

import textwrap
from collections.abc import Mapping
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray
from PIL import Image

from ..render.layout import BACKGROUND, FOREGROUND, SIDE_WIDTH
from .series import NOT_DETERMINABLE, Wrench

SWING_COLOURS = {"Subject": "#ff9f1c", "Reference": "#4cc9f0"}
_ROWS = ("Magnitude", "X", "Y", "Z")
_ORDER = (3, 0, 1, 2)
_GRID = "#6b7280"
_DPI = 100


def _image(figure: Figure) -> Image.Image:
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    return Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")


def _style(axis: Axes, events: list[str], title: str, title_px: int = 11) -> None:
    axis.set_facecolor(BACKGROUND)
    axis.set_title(title, color=FOREGROUND, fontsize=title_px)
    axis.set_xticks(range(len(events)), [e.title() for e in events])
    axis.set_xlim(0, len(events) - 1)
    axis.tick_params(colors=FOREGROUND, labelsize=max(9, title_px - 5))
    axis.grid(color=_GRID, alpha=0.4)
    for spine in axis.spines.values():
        spine.set_color(_GRID)


def _curves(
    axis: Axes,
    phase: NDArray[np.float64],
    curves: Mapping[str, NDArray[np.float64]],
) -> None:
    """Draw each swing; shade where it has no value."""
    for number, (name, values) in enumerate(curves.items()):
        colour = SWING_COLOURS[name]
        axis.plot(phase, values, color=colour, linewidth=2, label=name)
        axis.fill_between(
            phase,
            number / len(curves),
            (number + 1) / len(curves),
            where=np.isnan(values).tolist(),
            transform=axis.get_xaxis_transform(),
            color=colour,
            alpha=0.15,
            linewidth=0,
        )


def wrench_figure(wire: Mapping[str, Any], load: Wrench) -> Image.Image:
    """Components by row; absolute, normalised and difference by column."""
    phase = np.asarray(wire["phase"], dtype=np.float64)
    events = list(wire["events"])
    figure = Figure(figsize=(19.2, 10.8), dpi=_DPI, facecolor=BACKGROUND)
    axes = figure.subplots(4, 3, sharex=True)
    for row, (label, index) in enumerate(zip(_ROWS, _ORDER, strict=True)):
        absolute, normal, difference = axes[row]
        _curves(
            absolute,
            phase,
            {"Subject": load.subject[index], "Reference": load.reference[index]},
        )
        _curves(
            normal,
            phase,
            {
                "Subject": load.subject_normalised[index],
                "Reference": load.reference_normalised[index],
            },
        )
        delta = load.difference_normalised[index]
        sigma = load.uncertainty_normalised[index]
        difference.fill_between(
            phase, delta - sigma, delta + sigma, color=_GRID, alpha=0.5
        )
        difference.plot(phase, delta, color=FOREGROUND, linewidth=2)
        _style(absolute, events, f"{label} ({load.unit})")
        _style(normal, events, f"{label} ({load.normalised_unit})")
        _style(difference, events, f"{label}: Subject Minus Reference")
    axes[0][0].legend(labelcolor=FOREGROUND, frameon=False, fontsize=10)
    label = "Estimated" if load.estimated else "Determined"
    figure.suptitle(
        f"Net {load.quantity.title()}, Lower Body Acting on Upper Body "
        f"({label}; Course Frame)",
        color=FOREGROUND,
        fontsize=18,
    )
    footer = [
        f"Shaded: {NOT_DETERMINABLE}. Grey band: sensitivity uncertainty only.",
        *textwrap.wrap("; ".join(wire["limits"]), width=220),
    ]
    figure.text(0.01, 0.01, "\n".join(footer), color="#ffd166", fontsize=10)
    figure.tight_layout(rect=(0, 0.05, 1, 0.96))
    return _image(figure)


def side_panel(
    wire: Mapping[str, Any], loads: Mapping[str, Wrench], sample: int
) -> Image.Image:
    """Normalised magnitudes with a cursor at phase sample ``sample``."""
    phase = np.asarray(wire["phase"], dtype=np.float64)
    figure = Figure(figsize=(SIDE_WIDTH / _DPI, 7.0), dpi=_DPI, facecolor=BACKGROUND)
    axes = figure.subplots(len(loads), 1, sharex=True)
    for axis, load in zip(axes, loads.values(), strict=True):
        _curves(
            axis,
            phase,
            {
                "Subject": load.subject_normalised[3],
                "Reference": load.reference_normalised[3],
            },
        )
        axis.axvline(phase[sample], color=FOREGROUND, linewidth=2)
        _style(
            axis,
            list(wire["events"]),
            f"Net {load.quantity.title()} ({load.normalised_unit})",
            title_px=18,
        )
        axis.tick_params(axis="x", labelrotation=35)
    axes[0].legend(labelcolor=FOREGROUND, frameon=False, fontsize=16)
    figure.tight_layout()
    return _image(figure)
