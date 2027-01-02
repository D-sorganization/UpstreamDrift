"""Momentum axis tilt as seen face-on and down the line (#18517).

Both cameras are level and orthographic, so the angle of an axis on screen is its
true tilt in that vertical plane.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray
from PIL import Image

from .context import Context, hex_colour
from .layout import BACKGROUND, FOREGROUND, MIN_LABEL_PX
from .stage import Point, fit_camera

VIEW_TITLES = {"face_on": "Face-On", "down_the_line": "Down the Line"}
LEAN = {"face_on": "+ toward target", "down_the_line": "+ toward ball"}
MODES = {"group_com": "Torus (Own Centre)", "system_com": "Stacks (Body Centre)"}
# Blank below this share of the ring reference, or when the axis points so nearly
# at the camera that its on-screen angle is unstable.
MIN_MOMENTUM_FRACTION = 0.03
MIN_IN_PLANE = 0.25
_DPI = 100


def view_directions(context: Context) -> dict[str, Point]:
    """Level camera directions (golfer to camera) from the address posture."""
    joints = context.joints
    hips = joints["left_hips"][0] + joints["right_hips"][0]
    hands = joints["left_wrists"][0] + joints["right_wrists"][0]
    ahead = (hands - hips) * (1.0, 1.0, 0.0)
    norm = float(np.linalg.norm(ahead))
    ahead = ahead / norm if norm > 1e-6 else np.array([1.0, 0.0, 0.0])
    target = np.cross((0.0, 0.0, 1.0), ahead)
    if target @ (joints["left_hips"][0] - joints["right_hips"][0]) < 0:
        target = -target

    def point(v: NDArray[np.float64]) -> Point:
        return (float(v[0]), float(v[1]), 0.0)

    return {"face_on": point(ahead), "down_the_line": point(-target)}


def screen_right(direction: Point) -> NDArray[np.float64]:
    """World direction that appears to the right in a view from ``direction``."""
    right = np.cross((0.0, 0.0, 1.0), direction)
    return right / np.linalg.norm(right)


def axis_tilt(
    axes: NDArray[np.float64], right: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Tilt from vertical of each axis line in the view plane, and its sense.

    Returns degrees in [-90, 90], positive leaning to screen right (``nan`` where
    the in-plane part is too short), and whether the momentum points downward.
    """
    vectors = np.asarray(axes, dtype=float)
    if vectors.ndim != 2 or vectors.shape[1] != 3:
        raise ValueError("axes must be (N, 3)")
    across, up = vectors @ right, vectors[:, 2]
    down = up < 0
    sign = np.where(down, -1.0, 1.0)
    degrees = np.degrees(np.arctan2(sign * across, sign * up))
    degrees[np.hypot(across, up) < MIN_IN_PLANE] = np.nan
    return degrees, down


def break_folds(degrees: NDArray[np.float64]) -> NDArray[np.float64]:
    """Blank the sample after a +/-90 wrap so a plot draws no false sweep."""
    out = np.array(degrees, dtype=float)
    out[1:][np.abs(np.diff(degrees)) > 90.0] = np.nan
    return out


def group_tilts(
    context: Context, right: NDArray[np.float64], mode: str
) -> dict[str, tuple[NDArray[np.float64], NDArray[np.bool_]]]:
    """Per group: tilt and downward flag over the swing for reference ``mode``."""
    floor = MIN_MOMENTUM_FRACTION * context.ring_ref(mode)
    result = {}
    for name in context.groups:
        angular = [f.groups[name].angular[mode] for f in context.payload.frames]
        degrees, down = axis_tilt(np.array([a.axis for a in angular]), right)
        weak = [np.linalg.norm(a.vector) < floor or a.axis_held for a in angular]
        degrees[np.array(weak)] = np.nan
        result[name] = (degrees, down)
    return result


def two_views(
    contexts: Sequence[Context], size: tuple[int, int]
) -> list[dict[str, Context]]:
    """Face-on and down-the-line copies of ``contexts`` at one camera scale.

    The first context sets the view directions for all of them.
    """
    directions = view_directions(contexts[0])
    half = max(
        fit_camera(c.framing, d, size, fill=0.72).half_height_m
        for c in contexts
        for d in directions.values()
    )
    return [
        {
            view: replace(
                context,
                camera=replace(context.camera, direction=direction),
                event_framing=False,
                fixed_half_height_m=half,
                view_label=VIEW_TITLES[view],
            )
            for view, direction in directions.items()
        }
        for context in contexts
    ]


def tilt_plot(
    x: Sequence[NDArray[np.float64]],
    contexts: Sequence[Context],
    *,
    events: Mapping[str, float],
    cursor: float | None = None,
    modes: Sequence[str] = tuple(MODES),
    size: tuple[int, int] = (1920, 1080),
    xlabel: str = "Time (s)",
) -> Image.Image:
    """Tilt time series: a column per view, a row per reference mode.

    ``contexts`` is the swing, optionally followed by a dashed reference swing;
    ``x`` holds one abscissa per context.
    """
    if len(x) != len(contexts) or not contexts:
        raise ValueError("one abscissa per context is required")
    points = MIN_LABEL_PX * 72 / _DPI
    figure = Figure(
        figsize=(size[0] / _DPI, size[1] / _DPI), dpi=_DPI, facecolor=BACKGROUND
    )
    canvas = FigureCanvasAgg(figure)
    grid = figure.subplots(len(modes), 2, sharex=True, sharey=True, squeeze=False)
    directions = view_directions(contexts[-1])
    for row, mode in enumerate(modes):
        for column, (view, direction) in enumerate(directions.items()):
            axis = grid[row][column]
            right = screen_right(direction)
            for number, (time, context) in enumerate(zip(x, contexts, strict=True)):
                traces = group_tilts(context, right, mode)
                for name, (degrees, down) in traces.items():
                    shown = break_folds(degrees)
                    style = "--" if number else "-"
                    colour = hex_colour(name)
                    axis.plot(
                        time,
                        shown,
                        style,
                        color=colour,
                        lw=1.5 if number else 3,
                        label=None if number else name.title(),
                    )
                    # Thick faint underlay: momentum points downward.
                    under = np.where(down, shown, np.nan)
                    if not number:
                        axis.plot(time, under, color=colour, lw=10, alpha=0.3)
            for label, at in events.items():
                axis.axvline(at, color="#9ca3af", ls=":", lw=1.5)
                axis.text(
                    at,
                    86,
                    label,
                    color=FOREGROUND,
                    fontsize=points * 0.8,
                    rotation=90,
                    va="top",
                    ha="right",
                )
            if cursor is not None:
                axis.axvline(cursor, color=FOREGROUND, lw=2)
            axis.set(ylim=(-90, 90), yticks=(-90, -45, 0, 45, 90))
            axis.set_title(
                f"{VIEW_TITLES[view]}: {MODES[mode]}",
                color=FOREGROUND,
                fontsize=points,
            )
            axis.set_ylabel(
                f"Tilt (deg), {LEAN[view]}", color=FOREGROUND, fontsize=points * 0.8
            )
            axis.yaxis.set_tick_params(labelleft=True)
            axis.set_facecolor(BACKGROUND)
            axis.tick_params(colors=FOREGROUND, labelsize=points * 0.8)
            for spine in axis.spines.values():
                spine.set_color("#6b7280")
    for axis in grid[-1]:
        axis.set_xlabel(xlabel, color=FOREGROUND, fontsize=points)
    handles, labels = grid[0][0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(labels),
        fontsize=points,
        labelcolor=FOREGROUND,
        frameon=False,
    )
    note = "Wide band: momentum points down. Blank: direction not stable."
    if len(contexts) > 1:
        note = f"Solid: subject. Dashed: reference. {note}"
    figure.text(0.5, 0.008, note, color="#ffd166", ha="center", fontsize=points)
    figure.tight_layout(rect=(0, 0.04, 1, 0.94))
    canvas.draw()
    return Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")
