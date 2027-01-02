"""One 3D scene per view, drawn the same way for both swings."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import pyvista as pv

from ..geometry import glyphs, linear, style
from ..geometry.mesh import Mesh as Glyph
from ..geometry.mesh import circle, tube
from ..overlays import SegmentVisibility, joint_connectors, shoulder_board
from ..render.context import Context, hex_colour
from ..render.golfer import Surface
from ..render.stage import Camera, Limb, Mesh, Stage, fit_camera, stage_points
from ..render.views import _meshes, _tube
from .data import Pair

GHOST = "#8fe3ff"
CUE = "#ffd166"
_GHOST_ALPHA = 0.45
_SEE_THROUGH = 0.6  # golfer opacity where graphics run inside the body
_DIMMED = 0.22
_LIT = frozenset({"arms", "club"})
RING_SCALE = 0.45  # column rings: full scale is 0.5 m x this
_COLUMN_GAP_M = 0.62
_ANGULAR = "angular_momentum"
Build = Callable[[Pair, Context, int, int], Stage]


@dataclass(frozen=True)
class Scene:
    """A view: its title, 3D builder and the series its side panel plots."""

    title: str
    build: Build
    panel: str  # trace quantity, or a pose-angle panel name
    dim: bool = False  # draw dimmed limbs at exactly their opacity
    see_through: bool = False  # internal graphics: draw the golfer translucent
    rings: str = ""  # "torus", "tornado" or "gears": column beside the golfer


def _halos(pair: Pair, context: Context, row: int, sample: int, q: str) -> list[Glyph]:
    """Yellow ring round each subject group that differs beyond uncertainty."""
    if context is not pair.subject:
        return []
    rings = []
    for name, group in context.payload.frames[row].groups.items():
        if pair.group_cue(name, q, sample) in ("higher", "lower"):
            path = circle(group.com, (0, 0, 1), 0.2, np.linspace(0, 2 * np.pi, 48))
            rings.append(tube(path, 0.008, (1.0, 0.82, 0.4), role="cue"))
    return rings


def _side_axis(camera: Camera) -> np.ndarray:
    right = np.cross((0.0, 0.0, 1.0), camera.direction)
    return right / np.linalg.norm(right)


def _shrunk(items: list[Glyph], centre: np.ndarray) -> list[Glyph]:
    return [
        replace(g, vertices=centre + RING_SCALE * (np.asarray(g.vertices) - centre))
        for g in items
    ]


def _column(
    pair: Pair, context: Context, row: int, sample: int, kind: str, side: float = 1.0
) -> list[Glyph]:
    """One ring per group, bottom to top, in a column clear of the golfer."""
    mode = "group_com" if kind == "torus" else "system_com"
    frame = context.payload.frames[row]
    camera = pair.camera(context)
    base = np.array([*camera.focus[:2], 0.0])
    base = base + side * _COLUMN_GAP_M * _side_axis(camera)
    levels = [(name, frame.groups[name]) for name in context.groups]
    if kind != "torus":
        levels.append(("whole", frame.whole))
    heights = np.linspace(0.45, 1.65, len(levels))
    items: list[Glyph] = []
    for (name, group), height in zip(levels, heights, strict=True):
        centre = base + (0.0, 0.0, float(height))
        ref = pair.whole_ref(mode) if name == "whole" else pair.ring_ref(mode)
        ring = glyphs.torus_glyph(
            group.angular[mode],
            ref,
            centre,
            name,
            2.0 * np.pi * float(pair.phase[sample]),
            estimated=group.estimated,
            teeth=16 if kind == "gears" else 0,
            min_radius=style.MIN_VISIBLE_RADIUS_M,
        )
        items += _shrunk(ring, centre)
        if name != "whole":
            items.append(glyphs.connector(group.com, centre, name))
            if context is pair.subject and pair.group_cue(name, _ANGULAR, sample) in (
                "higher",
                "lower",
            ):
                angles = np.linspace(0, 2 * np.pi, 48)
                path = circle(centre, camera.direction, 0.19, angles)
                items.append(tube(path, 0.008, (1.0, 0.82, 0.4), role="cue"))
    return items


def _rings(kind: str) -> Build:
    def build(pair: Pair, context: Context, row: int, sample: int) -> Stage:
        items = _column(pair, context, row, sample, kind)
        return Stage(context.limbs(row), tuple(_meshes(items)))

    return build


def _ringed(title: str, kind: str) -> Scene:
    return Scene(title, _rings(kind), _ANGULAR, rings=kind)


def _linear(pair: Pair, context: Context, row: int, sample: int) -> Stage:
    refs = [linear.linear_refs(c.payload) for c in (pair.subject, pair.reference)]
    p_ref, rate_ref = (max(values) for values in zip(*refs, strict=True))
    items: list[Glyph] = []
    if p_ref > 0:
        for name, group in context.payload.frames[row].groups.items():
            items += linear.linear_arrow(group, name, p_ref, rate_ref)
    return Stage(context.limbs(row, opacity=0.5), tuple(_meshes(items)))


def _joints(context: Context, row: int) -> dict[str, np.ndarray]:
    return {name: track[row] for name, track in context.joints.items()}


def _links(context: Context, row: int) -> list[Mesh]:
    links = joint_connectors(_joints(context, row))
    return [Mesh(_tube(np.array([k.start, k.end]), 0.012), "#ffffff") for k in links]


def _shoulders(pair: Pair, context: Context, row: int, sample: int) -> Stage:
    joints = _joints(context, row)
    board = shoulder_board(
        joints["left_shoulders"],
        joints["right_shoulders"],
        (joints["left_hips"] + joints["right_hips"]) / 2,
        overhang=1.6,
        aspect=0.55,
    )
    cells = np.column_stack([np.full(len(board.faces), 3), board.faces]).ravel()
    meshes = (
        Mesh(pv.PolyData(board.vertices, cells), CUE, 0.3),
        Mesh(_tube(board.outline, 0.014, closed=True), CUE),
    )
    return Stage(context.limbs(row, opacity=0.6), meshes)


def _wheel(pair: Pair, context: Context, row: int, sample: int) -> Stage:
    mid = (context.joints["left_wrists"][row] + context.joints["right_wrists"][row]) / 2
    pose = context.wheel.pose(mid, context.rotations[row])
    meshes = [Mesh(_tube(pose.rim, 0.014, closed=True), "#e8e8e8")]
    for number, spoke in enumerate(pose.spokes):
        colour = "#ff4d4d" if number == 0 else "#e8e8e8"
        meshes.append(Mesh(_tube(np.asarray(spoke), 0.008), colour))
    return Stage(context.limbs(row), tuple(meshes))


def _connectors(pair: Pair, context: Context, row: int, sample: int) -> Stage:
    return Stage(context.limbs(row, opacity=0.5), tuple(_links(context, row)))


def _highlight(pair: Pair, context: Context, row: int, sample: int) -> Stage:
    return Stage(context.limbs(row, SegmentVisibility().highlight("arms", "club")))


SCENES: dict[str, Scene] = {
    "torus": _ringed("Angular Momentum Torus", "torus"),
    "tornado": _ringed("Momentum Ring Stack", "tornado"),
    "gears": _ringed("Stack of Gears", "gears"),
    "linear": Scene("Linear Momentum", _linear, "linear_momentum", see_through=True),
    "shoulder_plane": Scene(
        "Shoulder Plane", _shoulders, "shoulders", see_through=True
    ),
    "wrist_wheel": Scene("Wrist Steering Wheel", _wheel, "wrists"),
    "connectors": Scene(
        "Left to Right Connectors", _connectors, "hips", see_through=True
    ),
    "highlight": Scene("Arms and Club Highlighted", _highlight, _ANGULAR, True),
}


def dressed(
    pair: Pair, context: Context, scene: Scene, stage: Stage, row: int
) -> Stage:
    """``stage`` with the capsule limbs replaced by the skinned golfer."""
    golfer = pair.golfer(context)
    if golfer is None:
        return stage
    if scene.dim:
        _, rest = golfer.split(row, context.pose, _LIT)
        lit = tuple(
            Mesh(piece.data, hex_colour(group))
            for group in sorted(_LIT)
            for piece in golfer.split(row, context.pose, frozenset({group}))[0]
        )
        layers = ((_DIMMED, _skin(rest)),)
        return replace(stage, limbs=(), meshes=stage.meshes + lit, veils=layers)
    body = _skin(golfer.surfaces(row))
    if scene.see_through:
        return replace(stage, limbs=(), veils=((_SEE_THROUGH, body),))
    return replace(stage, limbs=(), meshes=stage.meshes + body)


def _skin(surfaces: list[Surface]) -> tuple[Mesh, ...]:
    return tuple(Mesh(piece.data, piece.colour) for piece in surfaces)


def posed(
    pair: Pair,
    context: Context,
    scene: Scene,
    sample: int,
    build: Build | None = None,
) -> Stage:
    """One swing's stage at ``sample``, golfer included."""
    row = pair.row(context, sample)
    stage = (build or scene.build)(pair, context, row, sample)
    return dressed(pair, context, scene, stage, row)


def _ghost(mesh: Mesh, offset: np.ndarray, opacity: float = 1.0) -> Mesh:
    data = mesh.data.translate(offset, inplace=False)
    return Mesh(data, GHOST, opacity, mesh.outline)


def overlay(pair: Pair, scene: Scene, sample: int) -> Stage:
    """Subject in colour under a reference ghost, hips aligned at address."""
    first = posed(pair, pair.subject, scene, sample)
    context = pair.reference
    row = pair.row(context, sample)
    offset = np.array(pair.camera(pair.subject).focus) - np.array(
        pair.camera(context).focus
    )
    golfer = pair.golfer(context)
    if scene.rings:
        # The reference column goes on the other side, so neither hides the other.
        column = _column(pair, context, row, sample, scene.rings, side=-1.0)
        glyph_meshes = _meshes(column)
    else:
        glyph_meshes = list(scene.build(pair, context, row, sample).meshes)
    ghosts = tuple(
        _ghost(mesh, offset, 0.8) for mesh in glyph_meshes if not mesh.outline
    )
    limbs: tuple[Limb, ...] = ()
    body: tuple[Mesh, ...] = ()
    if golfer is None:
        limbs = tuple(
            replace(
                limb,
                start=tuple(np.asarray(limb.start) + offset),
                end=tuple(np.asarray(limb.end) + offset),
                colour=GHOST,
                opacity=limb.opacity * _GHOST_ALPHA,
            )
            for limb in context.limbs(row)
        )
    else:
        pieces = golfer.surfaces(row)
        if scene.dim:
            pieces = golfer.split(row, context.pose, _LIT)[0]
        body = tuple(_ghost(mesh, offset) for mesh in _skin(pieces))
    veils = first.veils + (((_GHOST_ALPHA, body),) if body else ())
    return replace(
        first, limbs=first.limbs + limbs, meshes=first.meshes + ghosts, veils=veils
    )


def framed(
    pair: Pair,
    context: Context,
    scene: Scene,
    size: tuple[int, int],
    *,
    merged: bool = False,
    build: Build | None = None,
) -> Camera:
    """One steady camera for ``scene``, the same scale for both swings.

    It holds everything drawn at address, top, delivery and impact; ``merged``
    frames the overlay of both swings. ``build`` frames one part of the scene.
    """
    named = [e for e in ("address", "top", "delivery", "impact") if e in pair.events]
    samples = [pair.event_sample(e) for e in named] or [0]
    draw = build or scene.build
    key = (scene.title, size, merged, draw)
    fits = pair.cameras.get(key, {})
    swings = (("subject", pair.subject), ("reference", pair.reference))
    for label, one in () if fits else swings:
        stages = [
            overlay(pair, scene, s) if merged else posed(pair, one, scene, s, draw)
            for s in samples
        ]
        fits[label] = fit_camera(
            stage_points(*stages), pair.camera(one).direction, size, fill=0.8
        )
    pair.cameras[key] = fits
    camera = fits["subject" if context is pair.subject else "reference"]
    half = max(c.half_height_m for c in fits.values())
    return replace(camera, half_height_m=half)


__all__ = ["CUE", "GHOST", "SCENES", "Scene", "framed", "overlay", "posed"]
