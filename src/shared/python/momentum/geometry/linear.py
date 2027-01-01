"""Linear momentum arrows and interface force/moment glyphs (#18493)."""

from typing import Any

import numpy as np

from . import style
from .mesh import Mesh, arrow, circle, cone, tube, unit

MAX_ARROW = 0.9


def linear_refs(payload: Any) -> tuple[float, float]:
    """Swing-wide maxima of group momentum and of its magnitude rate."""
    groups = [g for frame in payload.frames for g in frame.groups.values()]
    return (
        max(float(np.linalg.norm(g.linear)) for g in groups),
        max(abs(float(g.linear_magnitude_rate)) for g in groups),
    )


def linear_arrow(
    group: Any,
    name: str,
    p_ref: float,
    rate_ref: float,
    *,
    theme: str = "default",
) -> list[Mesh]:
    """Arrow from the group COM: length |p|, direction p, head shade d|p|/dt.

    The shaft keeps the group colour; the head goes white to green or red.
    """
    if p_ref <= 0:
        raise ValueError("p_ref must be positive")
    momentum = np.asarray(group.linear, float)
    magnitude = float(np.linalg.norm(momentum))
    if magnitude < style.FADE_FRACTION * p_ref:
        return []
    rate = float(group.linear_magnitude_rate)
    weight = abs(rate) / rate_ref if rate_ref > 0 else 0.0
    head = style.blend(
        style.TREND_COLORS[0], style.TREND_COLORS[1 if rate >= 0 else -1], weight
    )
    start = np.asarray(group.com, float)
    end = start + momentum * (MAX_ARROW / p_ref)
    shaft, tip = arrow(start, end, 0.022, style.group_color(name, theme))
    return [shaft, Mesh(tip.vertices, tip.faces, head, role="arrow")]


def _moment_arc(point: Any, moment: Any, fraction: float) -> list[Mesh]:
    radius = 0.08 + 0.17 * fraction
    angles = np.linspace(0, 1.5 * np.pi, 40)
    path = circle(point, unit(moment), radius, angles)
    tip = circle(point, unit(moment), radius, [angles[-1] + 0.05 / radius])[0]
    color = style.MOMENT_COLOR
    return [
        tube(path, 0.012, color, role="moment"),
        cone(path[-1], tip, 0.03, color, role="moment"),
    ]


def interface_arrows(frame: Any, force_ref: float, moment_ref: float) -> list[Mesh]:
    """Proximal-on-distal force arrow and moment arc at each interface.

    A load that is not determinable is drawn once, as the combined resultant,
    with a hatched collar; it is never split.
    """
    if force_ref <= 0 or moment_ref <= 0:
        raise ValueError("force_ref and moment_ref must be positive")
    parts: list[Mesh] = []
    for load in frame.interfaces.values():
        point = np.asarray(load.point, float)
        force = np.asarray(load.force, float)
        if np.linalg.norm(force) > style.FADE_FRACTION * force_ref:
            end = point + force * (MAX_ARROW / force_ref)
            parts += arrow(point, end, 0.014, style.FORCE_COLOR, role="force")
        size = float(np.linalg.norm(load.moment)) / moment_ref
        if size > style.FADE_FRACTION:
            parts += _moment_arc(point, load.moment, min(size, 1.0))
        if not load.determinable:
            for height in (-0.02, 0.0, 0.02):
                ring = circle(
                    point + (0, 0, height),
                    (0, 0, 1),
                    0.05,
                    np.linspace(0, 2 * np.pi, 24, endpoint=False),
                )
                parts.append(
                    tube(
                        ring,
                        0.004,
                        style.GROUP_COLORS["whole"],
                        closed=True,
                        role="hatch",
                        sides=6,
                    )
                )
    return parts
