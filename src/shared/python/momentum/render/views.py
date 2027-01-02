"""Every review view: ``VIEWS[name](context, row)`` returns a 1080p image."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

import numpy as np
import pyvista as pv
from numpy.typing import NDArray
from PIL import Image

from ..core import Group
from ..geometry import glyphs, linear, style
from ..geometry.mesh import Mesh as Glyph
from ..overlays import (
    SegmentVisibility,
    joint_connectors,
    moment_arc,
    shoulder_board,
)
from . import tilt
from .context import STEER_LIMIT_TILT_DEG, Context, hex_colour
from .layout import (
    BACKGROUND,
    MAIN_WIDTH,
    SIDE_WIDTH,
    VIEW_SIZE,
    PanelText,
    compose_view,
)
from .plots import PANEL_HEIGHT, Series, line_panel
from .stage import (
    Mesh,
    Stage,
    fit_camera,
    render_dimmed,
    render_stage,
    stage_points,
)

Builder = Callable[[Context, int], Image.Image]
_HIGHLIGHT = "#ffd166"
_TREND_NOTE = "Arrows: green gaining, white steady, red losing"
_LOAD_KEY = "White: force, cyan: moment (proximal on distal); hatched: combined"
# The ring stack fills the side panel below the legend.
_STACK_HEIGHT = 870
# Rings drawn on the golfer next to the side stack are small, so they do not
# bury the body.
BODY_RING_SHRINK = 0.45
_BODY_MIN_RADIUS_M = 0.08


def _tube(points: NDArray[np.float64], radius: float, closed: bool = False) -> object:
    path = np.vstack([points, points[:1]]) if closed else points
    return pv.lines_from_points(path).tube(radius=radius)


def _outward(
    vertices: NDArray[np.float64], faces: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Wind faces outward (positive volume) so front culling leaves a silhouette."""
    a, b, c = (vertices - vertices.mean(axis=0))[faces.T]
    volume = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum())
    return faces if volume >= 0 else faces[:, ::-1]


def _meshes(items: Sequence[Glyph]) -> list[Mesh]:
    """Adapt lane B's numpy meshes to the stage."""
    result = []
    for item in items:
        vertices = np.asarray(item.vertices, dtype=np.float64)
        outline = item.role == "outline"
        faces = _outward(vertices, item.faces) if outline else item.faces
        cells = np.column_stack([np.full(len(faces), 3), faces]).ravel()
        data = pv.PolyData(vertices, cells)
        result.append(Mesh(data, item.color, item.opacity, outline))
    return result


def _notes(context: Context, extra: Sequence[str]) -> tuple[str, ...]:
    synthetic = context.pose.synthetic or context.payload.synthetic
    notes = ["Synthetic data" if synthetic else "Model-derived, estimated"]
    return (*extra, *notes)


def _frame(
    context: Context,
    main: Stage | Image.Image,
    side: Image.Image | None,
    title: str,
    mode: str,
    *,
    values: dict[str, str] | None = None,
    notes: Sequence[str] = (),
    row: int = 0,
) -> Image.Image:
    legend = tuple(
        (f"{name.title()}  {(values or {}).get(name, '')}".strip(), hex_colour(name))
        for name in context.groups
    )
    if context.view_label:
        mode = f"{context.view_label} view. {mode}"
    text = PanelText(title, mode, legend, _notes(context, notes))
    if isinstance(main, Stage):
        camera = context.camera_for(row)
        main = render_stage(main, camera=camera)
    return compose_view(main, side, text, side_notes=bool(context.view_label))


def _cursor(context: Context, row: int) -> float:
    return float(context.pose.time_s[row])


def _shoulder_panel(context: Context, row: int) -> Image.Image:
    return line_panel(
        context.pose.time_s,
        [
            Series("Shoulder Turn (deg)", {"turn": context.turn_deg}),
            Series("Shoulder Tilt (deg)", {"tilt": context.tilt_deg}),
        ],
        cursor_s=_cursor(context, row),
    )


def _wrist_panel(context: Context, row: int) -> Image.Image:
    return line_panel(
        context.pose.time_s,
        [
            Series("Wheel Steer (deg)", {"steer": context.steer_deg}),
            Series("Wheel Axis Tilt (deg)", {"tilt": context.axis_tilt_deg}),
        ],
        cursor_s=_cursor(context, row),
    )


def _group_panel(
    context: Context,
    row: int,
    label: str,
    value: Callable[[Group], float],
    height: int = PANEL_HEIGHT,
) -> Image.Image:
    traces = {
        name: np.array([value(f.groups[name]) for f in context.payload.frames])
        for name in context.groups
    }
    colours = {name: hex_colour(name) for name in context.groups}
    return line_panel(
        context.pose.time_s,
        [Series(label, traces, colours)],
        cursor_s=_cursor(context, row),
        height=height,
    )


def _size(vector: Sequence[float]) -> float:
    return float(np.linalg.norm(vector))


def _h_panel(
    context: Context, row: int, mode: str, height: int = PANEL_HEIGHT
) -> Image.Image:
    return _group_panel(
        context,
        row,
        "|H| (N·m·s)",
        lambda g: _size(g.angular[mode].vector),
        height,
    )


def _phase(context: Context, row: int) -> float:
    return 2.0 * np.pi * _cursor(context, row)


def _tori(context: Context, row: int, mode: str) -> list[Mesh]:
    frame = context.payload.frames[row]
    scale = context.ring_ref(mode)
    items: list[Glyph] = []
    for name, group in frame.groups.items():
        items += glyphs.torus_glyph(
            group.angular[mode],
            scale,
            group.com,
            name,
            _phase(context, row),
            estimated=group.estimated,
            min_radius=style.MIN_VISIBLE_RADIUS_M,
        )
    return _meshes(items)


def body_rings(
    groups: Mapping[str, Group], h_ref: float, mode: str, phase: float
) -> list[Glyph]:
    """Small rings at the group centres, lifted where the floor would cut them.

    ``h_ref`` is the momentum of a full-size ring; these are drawn at
    ``BODY_RING_SHRINK`` of that size.
    """
    scale = h_ref / BODY_RING_SHRINK
    items: list[Glyph] = []
    for name, group in groups.items():
        radius = max(
            style.ring_radius(_size(group.angular[mode].vector), scale),
            _BODY_MIN_RADIUS_M,
        )
        x, y, z = group.com
        clear = max(1.5 * radius, 0.8 * radius + 0.08) + 0.02
        lifted = replace(group, com=(x, y, max(z, clear)))
        items += glyphs.torus_glyph(
            lifted.angular[mode],
            scale,
            lifted.com,
            name,
            phase,
            estimated=group.estimated,
            min_radius=_BODY_MIN_RADIUS_M,
        )
    return items


def _live(context: Context, row: int, mode: str) -> dict[str, str]:
    groups = context.payload.frames[row].groups
    live = {n: f"{_size(g.angular[mode].vector):.1f}" for n, g in groups.items()}
    if context.view_label:  # level views also state each ring's tilt
        angles = tilt.ring_angles(context, row, mode)
        live = {n: f"{live[n]}   tilt {angles[n]}" for n in live}
    return live


def _ring_note(context: Context, mode: str) -> str:
    return (
        f"Ring scale: 0.50 m radius = {context.ring_ref(mode):.1f} N·m·s "
        f"(minimum drawn {style.MIN_VISIBLE_RADIUS_M:.2f} m)"
    )


def _torus(context: Context, row: int) -> Image.Image:
    mode = "group_com"
    stage = Stage(context.limbs(row, opacity=0.55), tuple(_tori(context, row, mode)))
    return _frame(
        context,
        stage,
        _h_panel(context, row, mode),
        "Angular Momentum Torus",
        style.MODE_TITLES[mode],
        values=_live(context, row, mode),
        notes=(_ring_note(context, mode), _TREND_NOTE),
        row=row,
    )


def _whole_ref(context: Context, mode: str) -> float:
    """Scale of the combined ring, so that it too is at most 0.5 m in radius."""
    whole = max(_size(f.whole.angular[mode].vector) for f in context.payload.frames)
    return max(whole, context.ring_ref(mode))


def _stack_image(context: Context, row: int, kind: str, mode: str) -> Image.Image:
    """The tornado or gear stack on its own stage, framed for the whole swing."""
    frame = context.payload.frames[row]
    scale = context.ring_ref(mode)
    spacing = min(0.8, 2.5 / len(frame.groups))
    # Level views keep room under the legend for the notes.
    size = (SIDE_WIDTH, _STACK_HEIGHT - (150 if context.view_label else 0))
    whole = _whole_ref(context, mode)
    # Arrows orbit outside a ring of at most 0.5 m radius, hence the margin.
    widest = 1.3 * style.MAX_RADIUS_M
    top = spacing * len(frame.groups)
    right = np.cross((0.0, 0.0, 1.0), context.camera.direction)
    right /= np.linalg.norm(right)
    corners = [
        side * widest * right + (0.0, 0.0, height)
        for side in (-1.0, 1.0)
        for height in (-widest, top + widest)
    ]
    items = glyphs.stack_glyphs(
        frame,
        scale,
        (0.0, 0.0, 0.0),
        kind=kind,
        mode=mode,
        order=context.groups,
        spacing=spacing,
        phase=_phase(context, row),
        min_radius=style.MIN_VISIBLE_RADIUS_M,
        whole_h_ref=whole,
    )
    camera = fit_camera(corners, context.camera.direction, size, fill=0.97)
    stage = Stage(meshes=tuple(_meshes(items)), floor=False)
    return render_stage(stage, camera=camera, size=size)


def _stack(kind: str, title: str) -> Builder:
    def build(context: Context, row: int) -> Image.Image:
        mode = "system_com"
        side = _stack_image(context, row, kind, mode)
        groups = context.payload.frames[row].groups
        rings = body_rings(groups, context.ring_ref(mode), mode, _phase(context, row))
        stage = Stage(context.limbs(row, opacity=0.4), tuple(_meshes(rings)))
        return _frame(
            context,
            stage,
            side,
            title,
            style.MODE_TITLES[mode],
            values=_live(context, row, mode),
            notes=(
                f"Grey top ring ({style.WHOLE_CAPTION}): "
                f"0.50 m = {_whole_ref(context, mode):.1f} N·m·s",
                f"Side stack: 0.50 m = {context.ring_ref(mode):.1f} N·m·s; "
                f"body rings {style.MAX_RADIUS_M * BODY_RING_SHRINK:.2f} m",
                _TREND_NOTE,
            ),
            row=row,
        )

    return build


def _linear_stage(context: Context, row: int) -> Stage:
    p_ref, rate_ref = linear.linear_refs(context.payload)
    items: list[Glyph] = []
    if p_ref > 0:
        for name, group in context.payload.frames[row].groups.items():
            items += linear.linear_arrow(group, name, p_ref, rate_ref)
    return Stage(context.limbs(row, opacity=0.55), tuple(_meshes(items)))


def _load_stage(context: Context, row: int) -> Stage:
    loads = [i for f in context.payload.frames for i in f.interfaces.values()]
    force = max((_size(i.force) for i in loads), default=0.0)
    moment = max((_size(i.moment) for i in loads), default=0.0)
    items: list[Glyph] = []
    if force > 0 and moment > 0:
        frame = context.payload.frames[row]
        items = linear.interface_arrows(frame, force, moment)
    return Stage(context.limbs(row, opacity=0.35), tuple(_meshes(items)))


def _load_note(context: Context, row: int) -> str:
    """State where the drawn loads come from when ``row`` has none of its own."""
    source = context.load_row(row)
    if not context.payload.frames[source].interfaces:
        return "No loads available in this swing"
    if source == row:
        return "Loads at this instant"
    gap = _cursor(context, context.pose.events["impact"]) - _cursor(context, source)
    side = "before" if gap >= 0 else "after"
    return f"Shown at last trusted frame, {abs(gap):.3f} s {side} impact"


def _linear(context: Context, row: int) -> Image.Image:
    return _frame(
        context,
        _linear_stage(context, row),
        _group_panel(context, row, "|p| (kg·m/s)", lambda g: _size(g.linear)),
        "Linear Momentum",
        "Arrow from each group's centre of mass",
        notes=("Head shade: gaining green, losing red",),
        row=row,
    )


def _force_torque(context: Context, row: int) -> Image.Image:
    shown = context.load_row(row)
    return _frame(
        context,
        _load_stage(context, shown),
        _h_panel(context, shown, "system_com"),
        "Force and Torque Between Segments",
        "Net load, proximal on distal",
        notes=(_load_note(context, row), _LOAD_KEY),
        row=row,
    )


def _side_by_side(context: Context, row: int) -> Image.Image:
    shown = context.load_row(row)
    half = (MAIN_WIDTH // 2, VIEW_SIZE[1])
    stages = (_linear_stage(context, shown), _load_stage(context, shown))
    camera = context.camera_for(row, half)
    main = Image.new("RGB", (MAIN_WIDTH, VIEW_SIZE[1]))
    for column, stage in enumerate(stages):
        image = render_stage(stage, camera=camera, size=half)
        main.paste(image, (column * half[0], 0))
    return _frame(
        context,
        main,
        _h_panel(context, shown, "system_com"),
        "Momentum and Loads Side by Side",
        "Left: linear momentum. Right: force and torque",
        notes=(_load_note(context, row), _LOAD_KEY),
    )


def _surfboard(context: Context, row: int) -> Image.Image:
    joints = {name: track[row] for name, track in context.joints.items()}
    base = (joints["left_hips"] + joints["right_hips"]) / 2
    board = shoulder_board(
        joints["left_shoulders"],
        joints["right_shoulders"],
        base,
        overhang=1.6,
        aspect=0.55,
    )
    cells = np.column_stack([np.full(len(board.faces), 3), board.faces]).ravel()
    meshes = [
        Mesh(pv.PolyData(board.vertices, cells), _HIGHLIGHT, 0.55),
        Mesh(_tube(board.outline, 0.014, closed=True), _HIGHLIGHT),
    ]
    for link in joint_connectors(joints):
        meshes.append(Mesh(_tube(np.array([link.start, link.end]), 0.01), "#ffffff"))
    for side in ("left_shoulders", "right_shoulders"):
        meshes.append(Mesh(pv.Sphere(radius=0.095, center=joints[side]), _HIGHLIGHT))
    return _frame(
        context,
        Stage(context.limbs(row, opacity=0.6), tuple(meshes)),
        _shoulder_panel(context, row),
        "Surfing the Shoulders",
        "Shoulder plane and left-right connectors",
        row=row,
    )


def _add_hands_moment(
    context: Context, row: int, mid: NDArray[np.float64], meshes: list[Mesh]
) -> tuple[str, ...]:
    """Draw the combined two-hand moment arc; return its label for the notes."""
    loads = [f.interfaces.get("hands") for f in context.payload.frames]
    reference = max((_size(i.moment) for i in loads if i), default=0.0)
    load = loads[row]
    if load is None or reference <= 0:
        return ()
    arc = moment_arc(mid, load.moment, reference=reference)
    if arc is None:
        return ()
    colour = style.MOMENT_COLOR
    meshes.append(Mesh(_tube(arc.points, 0.012), colour))
    head = arc.points[-1] - arc.points[-2]
    cone = pv.Cone(center=arc.points[-1], direction=head, height=0.07, radius=0.03)
    meshes.append(Mesh(cone, colour))
    return (f"Cyan arc: {arc.label}",)


def _wrist_wheel(context: Context, row: int) -> Image.Image:
    mid = (context.joints["left_wrists"][row] + context.joints["right_wrists"][row]) / 2
    pose = context.wheel.pose(mid, context.rotations[row])
    meshes = [Mesh(_tube(pose.rim, 0.014, closed=True), "#e8e8e8")]
    for number, spoke in enumerate(pose.spokes):
        colour = "#ff4d4d" if number == 0 else "#e8e8e8"
        meshes.append(Mesh(_tube(np.asarray(spoke), 0.008), colour))
    notes = (
        f"Steer blank where axis tilt exceeds {STEER_LIMIT_TILT_DEG:.0f} deg",
        *_add_hands_moment(context, row, mid, meshes),
    )
    return _frame(
        context,
        Stage(context.limbs(row), tuple(meshes)),
        _wrist_panel(context, row),
        "Wrist Steering Wheel",
        "Fixed to the wrists at address",
        notes=notes,
        row=row,
    )


def _visibility_view(visibility: SegmentVisibility, title: str, mode: str) -> Builder:
    def build(context: Context, row: int) -> Image.Image:
        stage = Stage(context.limbs(row, visibility))
        main = render_dimmed(stage, camera=context.camera_for(row))
        return _frame(context, main, _shoulder_panel(context, row), title, mode)

    return build


def _plot_view(panel: Builder, title: str) -> Builder:
    def build(context: Context, row: int) -> Image.Image:
        stage = Stage(context.limbs(row))
        side = panel(context, row)
        return _frame(context, stage, side, title, "Time series", row=row)

    return build


VIEWS: dict[str, Builder] = {
    "torus": _torus,
    "tornado": _stack("tornado", "Momentum Tornado"),
    "gears": _stack("gears", "Stack of Gears"),
    "linear": _linear,
    "force_torque": _force_torque,
    "side_by_side": _side_by_side,
    "surfboard": _surfboard,
    "wrist_wheel": _wrist_wheel,
    "highlight": _visibility_view(
        SegmentVisibility().highlight("arms", "club"),
        "Highlight",
        "Arms and club highlighted",
    ),
    "hide": _visibility_view(
        SegmentVisibility().hide("legs", "hips"), "Hide", "Legs and hips hidden"
    ),
    "shoulder_plot": _plot_view(_shoulder_panel, "Shoulder Turn and Tilt"),
    "wrist_plot": _plot_view(_wrist_panel, "Wrist Wheel Angles"),
}
