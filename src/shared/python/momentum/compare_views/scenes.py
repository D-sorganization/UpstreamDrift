"""One 3D scene per view, drawn the same way for both swings."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import pyvista as pv

from ..geometry import glyphs, linear
from ..geometry.mesh import Mesh as Glyph
from ..geometry.mesh import circle, tube
from ..overlays import SegmentVisibility, joint_connectors, shoulder_board
from ..render.context import Context
from ..render.stage import Camera, Mesh, Stage
from ..render.views import _meshes, _tube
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
    wide: float = 0.0  # extra sideways room, metres, for a stack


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
            pair.h_ref(mode),
            group.com,
            name,
            2.0 * np.pi * float(pair.phase[sample]),
            look=glyphs.RingLook(estimated=group.estimated),
        )
    return items


def _torus(pair: Pair, context: Context, row: int, sample: int) -> Stage:
    items = _tori(pair, context, row, sample, "group_com")
    items += _halos(pair, context, row, sample, _ANGULAR)
    return Stage(context.limbs(row, opacity=0.5), tuple(_meshes(items)))


def _side_axis(camera: Camera) -> np.ndarray:
    right = np.cross((0.0, 0.0, 1.0), camera.direction)
    return right / np.linalg.norm(right)


def _stack(kind: str) -> Build:
    def build(pair: Pair, context: Context, row: int, sample: int) -> Stage:
        mode = "system_com"
        frame = context.payload.frames[row]
        camera = pair.camera(context)
        base = np.array([*camera.focus[:2], 0.25]) + 1.0 * _side_axis(camera)
        spacing = min(0.7, 1.8 / len(frame.groups))
        items = glyphs.stack_glyphs(
            frame,
            pair.h_ref(mode),
            base,
            layout=glyphs.StackLayout(
                kind=kind, mode=mode, order=context.groups, spacing=spacing
            ),
            phase=2.0 * np.pi * float(pair.phase[sample]),
        )
        for level, (name, group) in enumerate(frame.groups.items()):
            top = base + (0.0, 0.0, spacing * level)
            items.append(glyphs.connector(group.com, top, name))
        items += _tori(pair, context, row, sample, mode)
        items += _halos(pair, context, row, sample, _ANGULAR)
        return Stage(context.limbs(row, opacity=0.4), tuple(_meshes(items)))

    return build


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
    "tornado": Scene("Momentum Ring Stack", _stack("tornado"), _ANGULAR, 0.5),
    "gears": Scene("Stack of Gears", _stack("gears"), _ANGULAR, 0.5),
    "linear": Scene("Linear Momentum", _linear, "linear_momentum"),
    "shoulder_plane": Scene("Shoulder Plane", _shoulders, "shoulders"),
    "wrist_wheel": Scene("Wrist Steering Wheel", _wheel, "wrists"),
    "connectors": Scene("Left to Right Connectors", _connectors, "hips"),
    "highlight": Scene("Arms and Club Highlighted", _highlight, _ANGULAR),
}


def framed(pair: Pair, context: Context, scene: Scene) -> Camera:
    """Camera for ``scene``, widened and shifted toward its stack."""
    camera = pair.camera(context)
    # Without a stack, lean toward the club side so the shaft stays in frame.
    shift = scene.wide or -0.25
    focus = np.asarray(camera.focus) + shift * _side_axis(camera)
    x, y, z = (float(v) for v in focus)
    return replace(camera, focus=(x, y, z), half_height_m=1.7 + scene.wide)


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


__all__ = ["CUE", "GHOST", "SCENES", "Scene", "framed", "overlay"]
