"""Side-panel line plots with a shared time cursor."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import ArrayLike
from PIL import Image

from .layout import BACKGROUND, FOREGROUND, MIN_LABEL_PX, SIDE_WIDTH

PANEL_HEIGHT = 700
MAX_PLOTS = 3
_DPI = 100
_POINTS = MIN_LABEL_PX * 72 / _DPI


@dataclass(frozen=True)
class Series:
    """One axis: a y label and named traces sampled on the shared time base."""

    label: str
    traces: Mapping[str, ArrayLike]
    colours: Mapping[str, str] | None = None


def line_panel(
    time_s: ArrayLike,
    series: Sequence[Series],
    *,
    cursor_s: float,
    height: int = PANEL_HEIGHT,
) -> Image.Image:
    """Return an RGB panel of up to three time plots sharing one cursor."""
    time = np.asarray(time_s, dtype=float)
    if not 1 <= len(series) <= MAX_PLOTS:
        raise ValueError(f"between one and three plots required, got {len(series)}")
    figure = Figure(
        figsize=(SIDE_WIDTH / _DPI, height / _DPI), dpi=_DPI, facecolor=BACKGROUND
    )
    canvas = FigureCanvasAgg(figure)
    grid = figure.subplots(len(series), 1, sharex=True, squeeze=False)
    axes = np.asarray(grid, dtype=object)[:, 0]
    for axis, item in zip(axes, series, strict=True):
        axis.set_facecolor(BACKGROUND)
        for name, values in item.traces.items():
            data = np.asarray(values, dtype=float)
            if data.shape != time.shape:
                raise ValueError(f"trace {name!r} length does not match time")
            colour = (item.colours or {}).get(name)
            axis.plot(time, data, label=name, color=colour, linewidth=3)
        axis.axvline(cursor_s, color=FOREGROUND, linewidth=2)
        axis.set_title(item.label, color=FOREGROUND, fontsize=_POINTS)
        axis.tick_params(colors=FOREGROUND, labelsize=_POINTS)
        for spine in axis.spines.values():
            spine.set_color("#6b7280")
        if len(item.traces) > 1:
            axis.legend(
                fontsize=_POINTS, labelcolor=FOREGROUND, frameon=False, loc="best"
            )
    axes[-1].set_xlabel("Time (s)", color=FOREGROUND, fontsize=_POINTS)
    figure.tight_layout()
    canvas.draw()
    return Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")
