"""Momentum axis tilt as seen face-on and down the line (#18517).

Both cameras are level and orthographic, so the angle of an axis on screen is its
true tilt in that vertical plane.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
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
# Follow-through shown after impact when the abscissa is time.
FOLLOW_THROUGH_S = 0.25
# Share of the frame height the golfer fills in stills and in clips.
STILL_FILL = 0.84
CLIP_FILL = 0.85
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


def unwrap_tilt(degrees: NDArray[np.float64]) -> NDArray[np.float64]:
    """Continuous tilt: an axis line repeats every 180 degrees.

    Each finite run is unwrapped and placed on the turn nearest the previous
    run; blank samples stay blank.
    """
    values = np.asarray(degrees, dtype=float)
    result = np.full(values.shape, np.nan)
    rows = np.flatnonzero(np.isfinite(values))
    if not rows.size:
        return result
    previous = 0.0
    for run in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
        turned = np.unwrap(values[run], period=180.0)
        turned -= 180.0 * np.round((turned[0] - previous) / 180.0)
        result[run] = turned
        previous = turned[-1]
    # Keep the bulk of the trace on the turn the frame readouts use.
    return result - 180.0 * np.round(np.median(result[rows]) / 180.0)


def tilt_phrase(degrees: float, down: bool, view: str) -> str:
    """One ring tilt in words, as seen in ``view``."""
    if not np.isfinite(degrees):
        return "not stable"
    target = LEAN[view].removeprefix("+ toward ")
    side = "toward" if round(degrees) >= 0 else "away from"
    note = " (points down)" if down else ""
    return f"{abs(degrees):.0f}° {side} {target}{note}"


def ring_angles(context: Context, row: int, mode: str) -> dict[str, str]:
    """Tilt from vertical of each group's ring axis at ``row``, in words.

    ``context`` must be one of the level views made by :func:`two_views`.
    """
    views = {title: view for view, title in VIEW_TITLES.items()}
    if context.view_label not in views:
        raise ValueError("ring angles need a face-on or down-the-line view")
    traces = group_tilts(context, screen_right(context.camera.direction), mode)
    view = views[context.view_label]
    return {
        name: tilt_phrase(float(degrees[row]), bool(down[row]), view)
        for name, (degrees, down) in traces.items()
    }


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
    contexts: Sequence[Context], size: tuple[int, int], *, still: bool = False
) -> list[dict[str, Context]]:
    """Face-on and down-the-line copies of ``contexts`` at one camera scale.

    The first context sets the view directions for all of them. Stills are
    centred on each event pose; clips keep one frame over the whole swing.
    """
    directions = view_directions(contexts[0])
    half = max(
        c.event_half_height(d, size, STILL_FILL)
        if still
        else fit_camera(c.framing, d, size, fill=CLIP_FILL).half_height_m
        for c in contexts
        for d in directions.values()
    )
    return [
        {
            view: replace(
                context,
                camera=replace(context.camera, direction=direction),
                event_framing=still,
                fixed_half_height_m=half,
                view_label=VIEW_TITLES[view],
            )
            for view, direction in directions.items()
        }
        for context in contexts
    ]


def _panel(
    axis: Axes,
    traces: Sequence[
        tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]
    ],
    name: str,
    window: tuple[float, float],
) -> None:
    """One group in one view: the subject, then any dashed reference."""
    margin = 0.08 * (window[1] - window[0])
    low, high = window[0] - margin, window[1] + margin
    axis.axvspan(*window, color="#ffffff", alpha=0.07, lw=0)
    drawn = []
    for number, (time, degrees, down) in enumerate(traces):
        inside = (time >= window[0]) & (time <= window[1])
        shown = unwrap_tilt(np.where(inside, degrees, np.nan))
        drawn.append(shown[np.isfinite(shown)])
        colour = FOREGROUND if number else hex_colour(name)
        axis.plot(
            time, shown, "--" if number else "-", color=colour, lw=2 if number else 3.5
        )
        if not number:  # thick faint underlay: momentum points downward
            under = np.where(down, shown, np.nan)
            axis.plot(time, under, color=colour, lw=11, alpha=0.3)
    values = np.concatenate(drawn)
    bottom, top = (values.min(), values.max()) if values.size else (0.0, 0.0)
    pad = max(8.0, (60.0 - (top - bottom)) / 2)
    axis.set(xlim=(low, high), ylim=(bottom - pad, top + pad))
    axis.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 1.5, 3, 4.5, 9, 10]))


def tilt_plot(
    x: Sequence[NDArray[np.float64]],
    contexts: Sequence[Context],
    *,
    events: Mapping[str, float],
    window: tuple[float, float],
    cursor: float | None = None,
    mode: str = "group_com",
    across: bool = False,
    size: tuple[int, int] = (1920, 1080),
    xlabel: str = "Time (s)",
) -> Image.Image:
    """Tilt over the swing ``window``, one panel per group and view.

    Rows are groups and columns views, or the reverse when ``across``.
    ``contexts`` is the swing, optionally followed by a dashed reference swing;
    ``x`` holds one abscissa per context.
    """
    if len(x) != len(contexts) or not contexts:
        raise ValueError("one abscissa per context is required")
    if not window[0] < window[1]:
        raise ValueError("window must have a positive width")
    points = MIN_LABEL_PX * 72 / _DPI
    figure = Figure(
        figsize=(size[0] / _DPI, size[1] / _DPI),
        dpi=_DPI,
        facecolor=BACKGROUND,
        layout="constrained",
    )
    canvas = FigureCanvasAgg(figure)
    directions = view_directions(contexts[-1])
    groups = contexts[0].groups
    shape = (len(directions), len(groups))
    grid = figure.subplots(
        *(shape if across else shape[::-1]), sharex=True, squeeze=False
    )
    for column, (view, direction) in enumerate(directions.items()):
        right = screen_right(direction)
        swings = [group_tilts(c, right, mode) for c in contexts]
        for row, name in enumerate(groups):
            axis = grid[column][row] if across else grid[row][column]
            traces = [(t, *s[name]) for t, s in zip(x, swings, strict=True)]
            _panel(axis, traces, name, window)
            for label, at in events.items():
                if window[0] <= at <= window[1]:
                    axis.axvline(at, color="#9ca3af", ls=":", lw=1.5)
                    axis.annotate(
                        label,
                        (at, 1.0),
                        xycoords=("data", "axes fraction"),
                        xytext=(-3 if label == "delivery" else 3, -3),
                        textcoords="offset points",
                        ha="right" if label == "delivery" else "left",
                        va="top",
                        color="#9ca3af",
                        fontsize=points * 0.7,
                    )
            if cursor is not None:
                axis.axvline(cursor, color=FOREGROUND, lw=2)
            axis.set_title(
                f"{name.title()}, {VIEW_TITLES[view]}",
                color=hex_colour(name),
                fontsize=points,
                pad=3,
            )
            axis.set_facecolor(BACKGROUND)
            axis.tick_params(colors=FOREGROUND, labelsize=points * 0.75)
            for spine in axis.spines.values():
                spine.set_color("#6b7280")
    leans = ", ".join(f"{VIEW_TITLES[v]} {LEAN[v]}" for v in directions)
    figure.supylabel("Tilt (deg)", color=FOREGROUND, fontsize=points)
    title = f"{MODES[mode]}. {leans}. Shaded: top to follow-through."
    figure.suptitle(title, color=FOREGROUND, fontsize=points, x=0.02, ha="left")
    note = "Wide band: points down. Blank: not stable."
    if len(contexts) > 1:
        note = f"Solid: subject. Dashed white: reference. {note}"
    footer = figure.supxlabel(f"{xlabel}.   {note}", fontsize=points * 0.75)
    footer.set_color("#ffd166")
    canvas.draw()
    return Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")
