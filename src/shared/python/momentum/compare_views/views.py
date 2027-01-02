"""Labelled 1080p comparison frames: 3D scene, difference traces and cues."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from ..overlays import shoulder_series
from ..render.context import Context, hex_colour
from ..render.layout import (
    BACKGROUND,
    FOREGROUND,
    VIEW_SIZE,
    PanelText,
    _font,
    compose_view,
)
from ..render.stage import render_dimmed, render_stage
from .data import Pair
from .scenes import SCENES, Scene, framed, overlay

LAYOUTS = ("side", "overlay")
# Wider plots than the single-swing views; the notes have their own footer.
SIDE_PX = 864
MAIN_PX = VIEW_SIZE[0] - SIDE_PX
FOOTER_PX = 132
_BODY_PX = VIEW_SIZE[1] - FOOTER_PX
STACK_PX = 280  # ring stack under the golfer in side-by-side stack views
# label, subject values, reference values, colour, all over phase
Line = tuple[str, NDArray[np.float64], NDArray[np.float64], str]
_ANGLES = {
    "shoulders": ("Shoulder", ("Turn", "Tilt")),
    "hips": ("Hip Line", ("Turn", "Tilt")),
    "wrists": ("Wrist Wheel", ("Steer", "Axis Tilt")),
}


def _angles(context: Context, panel: str) -> tuple[NDArray[np.float64], ...]:
    if panel == "shoulders":
        return context.turn_deg, context.tilt_deg
    if panel == "wrists":
        return context.steer_deg, context.axis_tilt_deg
    hips = shoulder_series(context.joints["left_hips"], context.joints["right_hips"])
    return hips.turn_deg, hips.tilt_deg


def wrapped(degrees: float) -> float:
    """Angle difference on (-180, 180]; ``nan`` stays ``nan``."""
    return float(180.0 - (180.0 - degrees) % 360.0)


def _angle_lines(pair: Pair, panel: str) -> list[Line]:
    sides = [
        [values[list(rows)] for values in _angles(context, panel)]
        for context, rows in (
            (pair.subject, pair.subject_rows),
            (pair.reference, pair.reference_rows),
        )
    ]
    name, labels = _ANGLES[panel]
    return [
        (f"{name} {label} (deg)", sides[0][i], sides[1][i], "#7cc4ff")
        for i, label in enumerate(labels)
    ]


def plot_height(entries: int) -> int:
    """Plot height left under a legend of ``entries`` rows and above the footer."""
    return _BODY_PX - 24 - 36 * entries - 12


def _plot(pair: Pair, panel: str, sample: int, height: int) -> Image.Image:
    """Traces (subject solid, reference dashed) above subject minus reference."""
    figure = Figure(
        figsize=(SIDE_PX / 100, height / 100), dpi=100, facecolor=BACKGROUND
    )
    canvas = FigureCanvasAgg(figure)
    top, bottom = figure.subplots(2, 1, sharex=True)
    if panel in _ANGLES:
        lines = _angle_lines(pair, panel)
        first, second = lines
        top.set_title(first[0], color=FOREGROUND, fontsize=17)
        bottom.set_title(second[0], color=FOREGROUND, fontsize=17)
        for axis, (_, subject, reference, colour) in zip(
            (top, bottom), lines, strict=True
        ):
            axis.plot(pair.phase, subject, color=colour, linewidth=3)
            axis.plot(pair.phase, reference, "--", color=FOREGROUND, linewidth=2)
    else:
        unit = "|H|" if panel == "angular_momentum" else "|p|"
        top.set_title(f"{unit}, Absolute", color=FOREGROUND, fontsize=17)
        bottom.set_title(
            f"{unit} Difference, Body-Size Normalised", color=FOREGROUND, fontsize=17
        )
        for group in pair.groups:
            key, colour = f"{group}.{panel}.magnitude", hex_colour(group)
            top.plot(pair.phase, pair.series(key, "subject"), color=colour, lw=3)
            top.plot(pair.phase, pair.series(key, "reference"), "--", color=colour)
            delta = pair.series(key, "difference_normalised")
            band = pair.series(key, "uncertainty_normalised")
            bottom.plot(pair.phase, delta, color=colour, linewidth=3)
            bottom.fill_between(pair.phase, -band, band, color=colour, alpha=0.18)
        bottom.axhline(0.0, color="#6b7280", linewidth=1)
    for axis in (top, bottom):
        axis.set_facecolor(BACKGROUND)
        axis.axvline(pair.phase[sample], color=FOREGROUND, linewidth=2)
        axis.tick_params(colors=FOREGROUND, labelsize=14)
        for spine in axis.spines.values():
            spine.set_color("#6b7280")
    bottom.set_xticks(range(len(pair.events)), pair.events, rotation=30)
    figure.tight_layout()
    canvas.draw()
    return Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")


def _legend(pair: Pair, panel: str, sample: int) -> list[tuple[str, str]]:
    """On-screen difference cues at this instant."""
    entries = []
    if panel in _ANGLES:
        for label, subject, reference, colour in _angle_lines(pair, panel):
            delta = wrapped(subject[sample] - reference[sample])
            text = f"{delta:+.0f} deg" if np.isfinite(delta) else "not determinable"
            entries.append((f"{label.split(' (')[0]}: {text}", colour))
        return entries
    for group in pair.groups:
        key = f"{group}.{panel}.magnitude"
        values = " vs ".join(
            "n/a" if v is None else f"{v:.1f}"
            for v in (pair.traces[key][s][sample] for s in ("subject", "reference"))
        )
        word = pair.group_cue(group, panel, sample)
        entries.append((f"{group.title()} {values}: {word}", hex_colour(group)))
    return entries


def _scene_image(pair: Pair, scene: Scene, layout: str, sample: int) -> Image.Image:
    if layout == "overlay":
        stage = overlay(pair, scene, sample)
        camera = framed(pair, pair.subject, scene, (MAIN_PX, _BODY_PX), merged=True)
        return render_stage(stage, camera=camera, size=(MAIN_PX, _BODY_PX))
    half = MAIN_PX // 2
    main = Image.new("RGB", (MAIN_PX, _BODY_PX), BACKGROUND)
    draw_on = (("Subject", pair.subject), ("Reference", pair.reference))
    parts = [(scene.golfer or scene.build, 0, _BODY_PX)]
    if scene.stack is not None:
        golfer_px = _BODY_PX - STACK_PX
        parts = [(parts[0][0], 0, golfer_px), (scene.stack, golfer_px, STACK_PX)]
    draw = render_dimmed if scene.dim else render_stage
    for column, (label, context) in enumerate(draw_on):
        for build, top, height in parts:
            stage = build(pair, context, pair.row(context, sample), sample)
            camera = framed(pair, context, scene, (half, height), build=build)
            image = draw(stage, camera=camera, size=(half, height))
            main.paste(image, (column * half, top))
        ImageDraw.Draw(main).text(
            (column * half + 32, 130), label, font=_font(32), fill=FOREGROUND
        )
    return main


def _notes(pair: Pair, layout: str, panel: str) -> Sequence[str]:
    synthetic = pair.subject.payload.synthetic or pair.subject.pose.synthetic
    key = (
        "Colour: subject. Grey: reference."
        if layout == "overlay"
        else "Same scales and camera. Plots: solid subject, dashed reference."
    )
    source = "Synthetic data" if synthetic else "Model-derived, estimated"
    cues = (
        ()
        if panel in _ANGLES
        else ("Yellow ring and cue words: body-size-normalised, beyond sensitivity",)
    )
    if panel == "angular_momentum":
        cues = (
            *cues,
            f"Ring scale 0.50 m: {pair.ring_ref('group_com'):.1f} N·m·s per part, "
            f"{pair.ring_ref('system_com'):.1f} in stacks (body rings drawn small)",
        )
    return (key, *cues, *pair.limits, source)


def render(pair: Pair, name: str, layout: str, sample: int) -> Image.Image:
    """One labelled 1920x1080 frame of view ``name`` at phase ``sample``."""
    if name not in SCENES or layout not in LAYOUTS:
        raise ValueError(f"unknown view or layout: {name!r}, {layout!r}")
    scene = SCENES[name]
    event = pair.events[int(round(float(pair.phase[sample])))]
    text = PanelText(
        f"{scene.title}: Subject and Reference",
        f"Nearest event: {event}",
        tuple(_legend(pair, scene.panel, sample)),
        tuple(_notes(pair, layout, scene.panel)),
    )
    main = _scene_image(pair, scene, layout, sample)
    plot = _plot(pair, scene.panel, sample, plot_height(len(text.legend)))
    return compose_view(main, plot, text, footer_px=FOOTER_PX)
