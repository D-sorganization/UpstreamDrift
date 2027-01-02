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
from ..render.context import Context
from ..render.stage import Camera, Mesh, Stage, fit_camera, stage_points
from ..render.views import _meshes, _tube, body_rings
from .data import Pair

GHOST = "#c9ced6"
CUE = "#ffd166"
_GHOST_ALPHA = 0.3
_ANGULAR = "angular_momentum"
Build = Callable[[Pair, Context, int, int], Stage]


@dataclass(frozen=True)
class Scene:
    """A view: its title, 3D builder and the series its side panel plots."""

    title: str
    build: Build
    panel: str  # trace quantity, or a pose-angle panel name
    dim: bool = False  # draw dimmed limbs at exactly their opacity
    golfer: Build | None = None  # side layout: the golfer alone ...
    stack: Build | None = None  # ... with the ring stack drawn below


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


def _tori(pair: Pair, context: Context, row: int, sample: int, mode: str) -> list:
    items: list[Glyph] = []
    for name, group in context.payload.frames[row].groups.items():
        items += glyphs.torus_glyph(
            group.angular[mode],
            pair.ring_ref(mode),
            group.com,
            name,
            2.0 * np.pi * float(pair.phase[sample]),
            estimated=group.estimated,
            min_radius=style.MIN_VISIBLE_RADIUS_M,
        )
    return items


def _torus(pair: Pair, context: Context, row: int, sample: int) -> Stage:
    items = _tori(pair, context, row, sample, "group_com")
    items += _halos(pair, context, row, sample, _ANGULAR)
    return Stage(context.limbs(row, opacity=0.5), tuple(_meshes(items)))


def _side_axis(camera: Camera) -> np.ndarray:
    right = np.cross((0.0, 0.0, 1.0), camera.direction)
    return right / np.linalg.norm(right)


def _stack_golfer(pair: Pair, context: Context, row: int, sample: int) -> Stage:
    mode = "system_com"
    phase = 2.0 * np.pi * float(pair.phase[sample])
    groups = context.payload.frames[row].groups
    items = body_rings(groups, pair.ring_ref(mode), mode, phase)
    items += _halos(pair, context, row, sample, _ANGULAR)
    return Stage(context.limbs(row, opacity=0.4), tuple(_meshes(items)))


def _column(kind: str) -> Build:
    def build(pair: Pair, context: Context, row: int, sample: int) -> Stage:
        mode = "system_com"
        frame = context.payload.frames[row]
        camera = pair.camera(context)
        base = np.array([*camera.focus[:2], 0.25]) + 1.0 * _side_axis(camera)
        items = glyphs.stack_glyphs(
            frame,
            pair.ring_ref(mode),
            base,
            kind=kind,
            mode=mode,
            order=context.groups,
            spacing=min(0.7, 1.8 / len(frame.groups)),
            phase=2.0 * np.pi * float(pair.phase[sample]),
            min_radius=style.MIN_VISIBLE_RADIUS_M,
            whole_h_ref=pair.whole_ref(mode),
        )
        return Stage(meshes=tuple(_meshes(items)), floor=False)

    return build


def _stacked(title: str, kind: str) -> Scene:
    column = _column(kind)

    def build(pair: Pair, context: Context, row: int, sample: int) -> Stage:
        golfer = _stack_golfer(pair, context, row, sample)
        rings = column(pair, context, row, sample)
        return Stage(golfer.limbs, rings.meshes + golfer.meshes)

    return Scene(title, build, _ANGULAR, golfer=_stack_golfer, stack=column)


def _linear(pair: Pair, context: Context, row: int, sample: int) -> Stage:
    refs = [linear.linear_refs(c.payload) for c in (pair.subject, pair.reference)]
    p_ref, rate_ref = (max(values) for values in zip(*refs, strict=True))
    items = _halos(pair, context, row, sample, "linear_momentum")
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
        Mesh(pv.PolyData(board.vertices, cells), CUE, 0.55),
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
    "torus": Scene("Angular Momentum Torus", _torus, _ANGULAR),
    "tornado": _stacked("Momentum Ring Stack", "tornado"),
    "gears": _stacked("Stack of Gears", "gears"),
    "linear": Scene("Linear Momentum", _linear, "linear_momentum"),
    "shoulder_plane": Scene("Shoulder Plane", _shoulders, "shoulders"),
    "wrist_wheel": Scene("Wrist Steering Wheel", _wheel, "wrists"),
    "connectors": Scene("Left to Right Connectors", _connectors, "hips"),
    "highlight": Scene("Arms and Club Highlighted", _highlight, _ANGULAR, True),
}


def overlay(pair: Pair, scene: Scene, sample: int) -> Stage:
    """Subject in colour over a grey reference, hips aligned at address."""
    first, second = (
        scene.build(pair, c, pair.row(c, sample), sample)
        for c in (pair.subject, pair.reference)
    )
    offset = np.array(pair.camera(pair.subject).focus) - np.array(
        pair.camera(pair.reference).focus
    )
    limbs = tuple(
        replace(
            limb,
            start=tuple(np.asarray(limb.start) + offset),
            end=tuple(np.asarray(limb.end) + offset),
            colour=GHOST,
            opacity=limb.opacity * _GHOST_ALPHA,
        )
        for limb in second.limbs
    )
    meshes = tuple(
        Mesh(
            mesh.data.translate(offset, inplace=False),
            GHOST,
            mesh.opacity * _GHOST_ALPHA,
            mesh.outline,
        )
        for mesh in second.meshes
        if not mesh.outline
    )
    return Stage(first.limbs + limbs, first.meshes + meshes)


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
            overlay(pair, scene, s) if merged else draw(pair, one, pair.row(one, s), s)
            for s in samples
        ]
        fits[label] = fit_camera(
            stage_points(*stages), pair.camera(one).direction, size, fill=0.8
        )
    pair.cameras[key] = fits
    camera = fits["subject" if context is pair.subject else "reference"]
    half = max(c.half_height_m for c in fits.values())
    return replace(camera, half_height_m=half)


__all__ = ["CUE", "GHOST", "SCENES", "Scene", "framed", "overlay"]
