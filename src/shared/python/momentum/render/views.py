"""Every review view: ``VIEWS[name](context, row)`` returns a 1080p image."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np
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
from ..overlays.wrist_wheel import WheelPose
from .context import STEER_LIMIT_TILT_DEG, Context, hex_colour
from .layout import MAIN_WIDTH, VIEW_SIZE, PanelText, compose_view
from .plots import Series, line_panel
from .stage import Mesh, Stage, render_stage

Builder = Callable[[Context, int], Image.Image]
_HIGHLIGHT = "#ffd166"
_TREND_NOTE = "Arrows: green gaining, white steady, red losing"


def _tube(points: NDArray[np.float64], radius: float, closed: bool = False) -> object:
    import pyvista as pv  # viz3d extra: drawing only

    path = np.vstack([points, points[:1]]) if closed else points
    return pv.lines_from_points(path).tube(radius=radius)


def wheel_meshes(pose: WheelPose) -> list[Mesh]:
    """Wrist wheel rim, then its spokes with spoke 0 (top of wheel) in red."""
    meshes = [Mesh(_tube(pose.rim, 0.014, closed=True), "#e8e8e8")]
    for number, spoke in enumerate(pose.spokes):
        colour = "#ff4d4d" if number == 0 else "#e8e8e8"
        meshes.append(Mesh(_tube(np.asarray(spoke), 0.008), colour))
    return meshes


def _outward(
    vertices: NDArray[np.float64], faces: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Wind faces outward (positive volume) so front culling leaves a silhouette."""
    a, b, c = (vertices - vertices.mean(axis=0))[faces.T]
    volume = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum())
    return faces if volume >= 0 else faces[:, ::-1]


def _meshes(items: Sequence[Glyph]) -> list[Mesh]:
    """Adapt lane B's numpy meshes to the stage."""
    import pyvista as pv  # viz3d extra: drawing only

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
) -> Image.Image:
    legend = tuple(
        (f"{name.title()}  {(values or {}).get(name, '')}".strip(), hex_colour(name))
        for name in context.groups
    )
    text = PanelText(title, mode, legend, _notes(context, notes))
    if isinstance(main, Stage):
        main = render_stage(main, camera=context.camera)
    return compose_view(main, side, text)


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
    context: Context, row: int, label: str, value: Callable[[Group], float]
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
    )


def _size(vector: Sequence[float]) -> float:
    return float(np.linalg.norm(vector))


def _h_panel(context: Context, row: int, mode: str) -> Image.Image:
    return _group_panel(
        context, row, "|H| (N·m·s)", lambda g: _size(g.angular[mode].vector)
    )


def _phase(context: Context, row: int) -> float:
    return 2.0 * np.pi * _cursor(context, row)


def _tori(context: Context, row: int, mode: str) -> list[Mesh]:
    frame = context.payload.frames[row]
    items: list[Glyph] = []
    for name, group in frame.groups.items():
        items += glyphs.torus_glyph(
            group.angular[mode],
            context.payload.h_ref[mode],
            group.com,
            name,
            _phase(context, row),
            look=glyphs.RingLook(estimated=group.estimated),
        )
    return _meshes(items)


def _live(context: Context, row: int, mode: str) -> dict[str, str]:
    groups = context.payload.frames[row].groups
    return {n: f"{_size(g.angular[mode].vector):.1f}" for n, g in groups.items()}


def _ring_note(context: Context, mode: str) -> str:
    h_ref = context.payload.h_ref[mode]
    return f"Ring radius 0.125 / 0.25 / 0.50 m = 25 / 50 / 100 % of {h_ref:.1f} N·m·s"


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
    )


def _stack(kind: str, title: str) -> Builder:
    def build(context: Context, row: int) -> Image.Image:
        mode = "system_com"
        frame = context.payload.frames[row]
        camera = context.camera
        right = np.cross((0.0, 0.0, 1.0), camera.direction)
        right /= np.linalg.norm(right)
        base = np.array([camera.focus[0], camera.focus[1], 0.25]) + 1.45 * right
        spacing = min(0.7, 2.2 / len(frame.groups))
        wide = replace(
            camera,
            focus=tuple(np.array([*camera.focus[:2], 1.35]) + 0.72 * right),
            half_height_m=1.75,
        )
        items = glyphs.stack_glyphs(
            frame,
            context.payload.h_ref[mode],
            base,
            layout=glyphs.StackLayout(
                kind=kind, mode=mode, order=context.groups, spacing=spacing
            ),
            phase=_phase(context, row),
        )
        for level, (name, group) in enumerate(frame.groups.items()):
            top = base + (0.0, 0.0, spacing * level)
            items.append(glyphs.connector(group.com, top, name))
        meshes = _meshes(items) + _tori(context, row, mode)
        stage = Stage(context.limbs(row, opacity=0.4), tuple(meshes))
        return _frame(
            context,
            render_stage(stage, camera=wide),
            _h_panel(context, row, mode),
            title,
            style.MODE_TITLES[mode],
            values=_live(context, row, mode),
            notes=(f"Grey top ring: {style.WHOLE_CAPTION}", _TREND_NOTE),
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
    if not context.payload.frames[row].interfaces:
        return "No loads available at this instant"
    return "White: force, cyan: moment (proximal on distal); hatched: combined"


def _linear(context: Context, row: int) -> Image.Image:
    return _frame(
        context,
        _linear_stage(context, row),
        _group_panel(context, row, "|p| (kg·m/s)", lambda g: _size(g.linear)),
        "Linear Momentum",
        "Arrow from each group's centre of mass",
        notes=("Head shade: gaining green, losing red",),
    )


def _force_torque(context: Context, row: int) -> Image.Image:
    return _frame(
        context,
        _load_stage(context, row),
        _h_panel(context, row, "system_com"),
        "Force and Torque Between Segments",
        "Net load, proximal on distal",
        notes=(_load_note(context, row),),
    )


def _side_by_side(context: Context, row: int) -> Image.Image:
    half = MAIN_WIDTH // 2
    main = Image.new("RGB", (MAIN_WIDTH, VIEW_SIZE[1]))
    stages = (_linear_stage(context, row), _load_stage(context, row))
    for column, stage in enumerate(stages):
        image = render_stage(stage, camera=context.camera, size=(half, VIEW_SIZE[1]))
        main.paste(image, (column * half, 0))
    return _frame(
        context,
        main,
        _h_panel(context, row, "system_com"),
        "Momentum and Loads Side by Side",
        "Left: linear momentum. Right: force and torque",
        notes=(_load_note(context, row),),
    )


def _surfboard(context: Context, row: int) -> Image.Image:
    import pyvista as pv  # viz3d extra: drawing only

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
    )


def _add_hands_moment(
    context: Context, row: int, mid: NDArray[np.float64], meshes: list[Mesh]
) -> tuple[str, ...]:
    """Draw the combined two-hand moment arc; return its label for the notes."""
    import pyvista as pv  # viz3d extra: drawing only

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
    meshes = wheel_meshes(pose)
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
    )


def _visibility_view(visibility: SegmentVisibility, title: str, mode: str) -> Builder:
    def build(context: Context, row: int) -> Image.Image:
        stage = Stage(context.limbs(row, visibility))
        return _frame(context, stage, _shoulder_panel(context, row), title, mode)

    return build


def _plot_view(panel: Builder, title: str) -> Builder:
    def build(context: Context, row: int) -> Image.Image:
        stage = Stage(context.limbs(row))
        return _frame(context, stage, panel(context, row), title, "Time series")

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
