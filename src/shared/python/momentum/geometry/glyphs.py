"""Torus (#18491), tornado and gear stack (#18492) built from payload fields."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from . import style
from .mesh import Mesh, arrow, circle, cone, ring_mesh, tube, unit

STACK_ORDER = ("legs", "hips", "torso", "arms", "club")


@dataclass(frozen=True)
class RingLook:
    """How one ring is drawn; ``teeth > 0`` turns the torus into a gear."""

    estimated: bool = False
    determinable: bool = True
    teeth: int = 0
    theme: str = "default"


@dataclass(frozen=True)
class StackLayout:
    """Which rings a stack holds and how they are arranged."""

    kind: str = "tornado"
    mode: str = "system_com"
    order: Sequence[str] = STACK_ORDER
    spacing: float = 0.34

    def __post_init__(self) -> None:
        if self.kind not in ("tornado", "gears"):
            raise ValueError("kind must be 'tornado' or 'gears'")


def _chevrons(
    centre: ArrayLike,
    axis: ArrayLike,
    radius: float,
    thick: float,
    trend: int,
    phase: float,
) -> list[Mesh]:
    """Three arcs orbiting the ring; sweep and colour both say gaining/losing."""
    color, sweep = style.TREND_COLORS[trend], np.radians(style.SWEEP_DEG[trend])
    orbit = radius + 1.6 * thick
    size = max(0.3 * thick, 0.005)
    parts = []
    for k in range(3):
        angles = phase + k * 2 * np.pi / 3 + np.linspace(0, sweep, 14)
        path = circle(centre, axis, orbit, angles)
        tip = circle(centre, axis, orbit, [angles[-1] + 3.5 * size / orbit])[0]
        parts.append(tube(path, size, color, role="arrow", sides=8))
        parts.append(cone(path[-1], tip, 2.4 * size, color, role="arrow"))
        # Dark rails either side keep the arrow readable without hiding it.
        for offset in (-1.5 * size, 1.5 * size):
            rail = circle(centre, axis, orbit + offset, angles)
            parts.append(tube(rail, 0.35 * size, style.OUTLINE, role="outline"))
    return parts


def torus_glyph(
    angular: Any,
    h_ref: float,
    centre: ArrayLike,
    group: str,
    phase: float,
    *,
    look: RingLook = RingLook(),
) -> list[Mesh]:
    """Ring, direction arrows and axis arrow for one group's angular momentum.

    ``angular`` is the payload's ``Angular``; zero momentum draws nothing.
    """
    magnitude = float(np.linalg.norm(angular.vector))
    if magnitude <= 0:
        return []
    axis = unit(angular.axis)
    radius = style.ring_radius(magnitude, h_ref)
    thick = style.tube_radius(radius)
    fraction = magnitude / h_ref
    faded = fraction < style.FADE_FRACTION or angular.axis_held
    alpha = 0.3 if faded else 1.0
    color = style.shade(style.group_color(group, look.theme), fraction)
    middle = np.asarray(centre, float)
    parts = [
        ring_mesh(middle, axis, radius, color, phase, teeth=look.teeth, opacity=alpha)
    ]
    reach = axis * (0.8 * radius + 0.08)
    parts += arrow(
        middle - 0.3 * reach,
        middle + reach,
        max(0.25 * thick, 0.006),
        color,
        opacity=alpha,
        role="axis",
    )
    parts += _chevrons(middle, axis, radius, thick, angular.trend, phase)
    if look.estimated:
        for k in range(12):
            angles = k * np.pi / 6 + np.linspace(0, np.pi / 12, 5)
            path = circle(middle, axis, radius + 3.0 * thick, angles)
            parts.append(tube(path, 0.004, style.DASH_COLOR, role="dashed", sides=6))
    if not look.determinable:
        for angle in np.linspace(0, 2 * np.pi, 24, endpoint=False):
            ends = [
                circle(middle, axis, radius - thick, [angle])[0],
                circle(middle, axis, radius + thick, [angle + 0.2])[0],
            ]
            ends = [end + axis * 1.05 * thick for end in ends]
            parts.append(
                tube(ends, 0.004, style.GROUP_COLORS["whole"], role="hatch", sides=6)
            )
    return parts


def stack_glyphs(
    frame: Any,
    h_ref: float,
    base: ArrayLike,
    *,
    layout: StackLayout = StackLayout(),
    phase: float = 0.0,
    theme: str = "default",
) -> list[Mesh]:
    """Rings in body order from ``base`` upward, topped by the whole-body ring.

    Each ring tilts to its own momentum axis. A group with no momentum keeps its
    level empty. The top ring is the vector sum, so ring sizes do not add up.
    """
    levels = [(name, frame.groups[name]) for name in layout.order]
    levels.append(("whole", frame.whole))
    centres = [
        np.asarray(base, float) + (0.0, 0.0, layout.spacing * i)
        for i in range(len(levels))
    ]
    look = RingLook(teeth=16 if layout.kind == "gears" else 0, theme=theme)
    parts = [
        tube(
            centres,
            0.01,
            style.GROUP_COLORS["whole"],
            opacity=0.35,
            role="ribbon",
        )
    ]
    for centre, (name, group) in zip(centres, levels, strict=True):
        parts += torus_glyph(
            group.angular[layout.mode],
            h_ref,
            centre,
            name,
            phase,
            look=replace(look, estimated=group.estimated),
        )
    return parts


def connector(start: ArrayLike, end: ArrayLike, group: str) -> Mesh:
    """Thin group-coloured link from a body part to its offset stack level."""
    ends = np.array([start, end], dtype=float)
    return tube(ends, 0.004, style.group_color(group), opacity=0.5)
