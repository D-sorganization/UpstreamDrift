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
    MAIN_WIDTH,
    SIDE_WIDTH,
    VIEW_SIZE,
    PanelText,
    _font,
    compose_view,
)
from ..render.stage import render_stage
from .data import Pair
from .scenes import CUE, SCENES, Scene, framed, overlay

LAYOUTS = ("side", "overlay")
_PANEL_HEIGHT = 760
# label, subject, reference and subject-minus-reference values, colour
Line = tuple[str, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], str]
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
    hips = shoulder_series(
        context.joints["left_hips"], context.joints["right_hips"], context.address
    )
    return hips.turn_deg, hips.tilt_deg


def _delta(
    label: str, subject: NDArray[np.float64], reference: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Subject minus reference; steer wraps to [-180, 180), ``nan`` is kept."""
    difference = subject - reference
    if label == "Steer":  # the only angle reported on a wrapped circle
        return (difference + 180.0) % 360.0 - 180.0
    return difference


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
        (
            f"{name} {label}",
            sides[0][i],
            sides[1][i],
            _delta(label, sides[0][i], sides[1][i]),
            "#7cc4ff",
        )
        for i, label in enumerate(labels)
    ]


def _figure(pair: Pair, panel: str, sample: int) -> Figure:
    """Traces (subject solid, reference dashed) above subject minus reference."""
    figure = Figure(
        figsize=(SIDE_WIDTH / 100, _PANEL_HEIGHT / 100), dpi=100, facecolor=BACKGROUND
    )
    axes = figure.subplots(4 if panel in _ANGLES else 2, 1, sharex=True)
    if panel in _ANGLES:
        pairs = zip(axes[::2], axes[1::2], _angle_lines(pair, panel), strict=True)
        for values, change, (label, subject, reference, delta, colour) in pairs:
            values.set_title(f"{label} (deg)", color=FOREGROUND)
            values.plot(pair.phase, subject, color=colour, linewidth=3)
            values.plot(pair.phase, reference, "--", color=FOREGROUND, linewidth=2)
            change.set_title(f"{label} Difference (deg)", color=FOREGROUND)
            change.plot(pair.phase, delta, color=CUE, linewidth=3)
            change.axhline(0.0, color="#6b7280", linewidth=1)
    else:
        top, bottom = axes
        unit = "|H|" if panel == "angular_momentum" else "|p|"
        top.set_title(f"{unit}, Absolute", color=FOREGROUND)
        bottom.set_title(f"{unit} Difference, Body-Size Normalised", color=FOREGROUND)
        for group in pair.groups:
            key, colour = f"{group}.{panel}.magnitude", hex_colour(group)
            top.plot(pair.phase, pair.series(key, "subject"), color=colour, lw=3)
            top.plot(pair.phase, pair.series(key, "reference"), "--", color=colour)
            delta = pair.series(key, "difference_normalised")
            band = pair.series(key, "uncertainty_normalised")
            bottom.plot(pair.phase, delta, color=colour, linewidth=3)
            bottom.fill_between(pair.phase, -band, band, color=colour, alpha=0.18)
        bottom.axhline(0.0, color="#6b7280", linewidth=1)
    for axis in axes:
        axis.set_facecolor(BACKGROUND)
        axis.axvline(pair.phase[sample], color=FOREGROUND, linewidth=2)
        axis.tick_params(colors=FOREGROUND)
        for spine in axis.spines.values():
            spine.set_color("#6b7280")
    axes[-1].set_xticks(range(len(pair.events)), pair.events, rotation=30)
    figure.tight_layout()
    return figure


def _plot(pair: Pair, panel: str, sample: int) -> Image.Image:
    canvas = FigureCanvasAgg(_figure(pair, panel, sample))
    canvas.draw()
    return Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")


def _legend(pair: Pair, panel: str, sample: int) -> list[tuple[str, str]]:
    """On-screen difference cues at this instant."""
    entries = []
    if panel in _ANGLES:
        for label, _, _, deltas, colour in _angle_lines(pair, panel):
            delta = deltas[sample]
            text = f"{delta:+.0f} deg" if np.isfinite(delta) else "not determinable"
            entries.append((f"{label}: {text}", colour))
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
        return render_stage(stage, camera=framed(pair, pair.subject, scene))
    half = MAIN_WIDTH // 2
    main = Image.new("RGB", (MAIN_WIDTH, VIEW_SIZE[1]), BACKGROUND)
    draw_on = (("Subject", pair.subject), ("Reference", pair.reference))
    for column, (label, context) in enumerate(draw_on):
        stage = scene.build(pair, context, pair.row(context, sample), sample)
        camera = framed(pair, context, scene)
        image = render_stage(stage, camera=camera, size=(half, VIEW_SIZE[1]))
        main.paste(image, (column * half, 0))
        ImageDraw.Draw(main).text(
            (column * half + 32, 130), label, font=_font(32), fill=FOREGROUND
        )
    return main


def _source(pair: Pair) -> str:
    """Provenance note naming each swing that is synthetic."""
    estimated = "model-derived, estimated"
    subject, reference = pair.subject.synthetic, pair.reference.synthetic
    if subject and reference:
        return "Synthetic data"
    if subject:
        return f"Synthetic data: subject. Reference: {estimated}"
    if reference:
        return f"Synthetic data: reference. Subject: {estimated}"
    return estimated.capitalize()


def _notes(pair: Pair, layout: str, panel: str) -> Sequence[str]:
    key = (
        "Colour: subject. Grey: reference."
        if layout == "overlay"
        else "Same scales and camera. Plots: solid subject, dashed reference."
    )
    cues = (
        ()
        if panel in _ANGLES
        else ("Yellow ring and cue words: body-size-normalised, beyond sensitivity",)
    )
    return (key, *cues, *pair.limits, _source(pair))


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
    return compose_view(main, _plot(pair, scene.panel, sample), text)
