"""Both avatars at one synchronized phase, arrows on one shared scale."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..geometry import linear, style
from ..render.context import Context, hex_colour
from ..render.layout import (
    BACKGROUND,
    FOREGROUND,
    MAIN_WIDTH,
    VIEW_SIZE,
    PanelText,
    compose_view,
)
from ..render.stage import Camera, Stage, render_stage
from ..render.views import _meshes
from .plots import side_panel
from .series import Wrench, load_status, shared_references

_HALF = MAIN_WIDTH // 2


def _rgb(colour: tuple[float, float, float]) -> str:
    return "#" + "".join(f"{round(255 * c):02x}" for c in colour)


@dataclass(frozen=True)
class Duel:
    """Comparison payload plus one render context per swing."""

    wire: Mapping[str, Any]
    loads: Mapping[str, Wrench]
    subject: Context
    reference: Context

    def _camera(self, context: Context) -> Camera:
        shared = self.reference.camera
        return replace(
            context.camera,
            direction=shared.direction,
            half_height_m=1.5,
        )

    def _half(self, side: str, sample: int) -> Image.Image:
        context: Context = getattr(self, side)
        row = self.wire[f"{side}_frame"][sample]
        interface = self.wire["upper_lower_interface"]
        frame = context.payload.frames[row]
        only = {k: v for k, v in frame.interfaces.items() if k == interface}
        force_ref, moment_ref = shared_references(self.loads)
        arrows = linear.interface_arrows(
            replace(frame, interfaces=only), force_ref, moment_ref
        )
        stage = Stage(context.limbs(row, opacity=0.4), tuple(_meshes(arrows)))
        image = render_stage(
            stage, camera=self._camera(context), size=(_HALF, VIEW_SIZE[1])
        )
        status = load_status(self.wire[side]["frames"][row], interface)
        lines = [side.title(), status]
        for load in self.loads.values():
            value = getattr(load, side)[3, sample]
            text = f"{value:.0f} {load.unit}" if np.isfinite(value) else "--"
            lines.append(f"{load.quantity.title()}: {text}")
        draw = ImageDraw.Draw(image)
        for number, line in enumerate(lines):
            draw.text((24, 128 + 34 * number), line, fill=FOREGROUND, font_size=24)
        return image

    def view(self, sample: int) -> Image.Image:
        """Render both swings and the load plots at one phase sample.

        Raises:
            ValueError: when ``sample`` is outside the phase axis.
        """
        if not 0 <= sample < len(self.wire["phase"]):
            raise ValueError("sample outside the phase axis")
        main = Image.new("RGB", (MAIN_WIDTH, VIEW_SIZE[1]), BACKGROUND)
        for column, side in enumerate(("subject", "reference")):
            main.paste(self._half(side, sample), (column * _HALF, 0))
        legend = (
            *((f"{n.title()}", hex_colour(n)) for n in self.subject.groups),
            ("Net Force", _rgb(style.FORCE_COLOR)),
            ("Net Moment", _rgb(style.MOMENT_COLOR)),
        )
        text = PanelText(
            "Lower Body Acting on Upper Body",
            "Same phase, camera and arrow scale",
            legend,
            tuple(self.wire["limits"]),
        )
        return compose_view(main, side_panel(self.wire, self.loads, sample), text)
