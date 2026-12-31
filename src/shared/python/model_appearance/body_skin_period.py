"""Period attire trims for the skinned golfer: tie and socks (#16432).

Pure visual ``Layer`` solids lifted ``gap_m`` along garment/skin normals and
bound to underlying weights (zero mass, inertia, or contact). Headless.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from src.shared.python.model_appearance.body_skin_dress import DressSettings, Layer
from src.shared.python.model_appearance.body_skin_mesh import (
    Faces,
    Loop,
    clip_mesh,
    open_loops,
    vertex_normals,
)
from src.shared.python.model_appearance.body_skin_placket import (
    bound_to_shirt,
    closed_slab,
    front_neck_height,
    shirt_front,
)
from src.shared.python.model_appearance.body_skin_trim import (
    Array,
    Trim,
    check_sizes,
)

TIE, SOCKS = ("tie", "tie_knot"), ("socks", "sock_cuff")
_STEP, _COLS, _ROWS, _KNOT_ROWS = 0.001, 7, 28, 8
_SOCK_TUCK = 0.008  # metres a sock runs on under the trousers, over the hem


@dataclass(frozen=True)
class TieSettings:
    """Necktie blade and knot sizes (metres) and opaque RGBA colours."""

    tie_rgba: tuple[float, ...]
    knot_rgba: tuple[float, ...]
    width_m: float
    knot_width_m: float
    knot_height_m: float
    start_m: float
    length_m: float
    gap_m: float
    thickness_m: float

    def __post_init__(self) -> None:
        if self.tie_rgba is None or self.knot_rgba is None:
            raise ValueError("tie and knot each need a colour")
        check_sizes(self, "tie")
        if self.thickness_m >= 2.0 * self.gap_m or self.knot_height_m >= self.length_m:
            raise ValueError("tie needs thickness_m < 2 gap_m, knot < length_m")

    def rgba(self, name: str) -> tuple[float, ...]:
        """Return the configured colour for the tie blade or knot."""
        if name not in TIE:
            raise ValueError(f"unknown tie piece {name!r}; known: {TIE}")
        return self.tie_rgba if name == "tie" else self.knot_rgba


@dataclass(frozen=True)
class SockSettings:
    """Knee-high sock tube and contrasting cuff band (metres, RGBA).

    ``start_fraction`` is the share of the leg between hem and sock end that is
    left between the trouser hem and the top of the cuff.
    """

    sock_rgba: tuple[float, ...]
    cuff_rgba: tuple[float, ...]
    start_fraction: float
    cuff_height_m: float
    gap_m: float
    thickness_m: float

    def __post_init__(self) -> None:
        if self.sock_rgba is None or self.cuff_rgba is None:
            raise ValueError("socks and cuff each need a colour")
        check_sizes(self, "socks")
        if not 0.0 < self.start_fraction < 1.0 or self.thickness_m >= 2.0 * self.gap_m:
            raise ValueError("socks need 0 < start_fraction < 1, thickness_m < 2 gap_m")

    def rgba(self, name: str) -> tuple[float, ...]:
        """Return the configured colour for the sock tube or cuff."""
        if name not in SOCKS:
            raise ValueError(f"unknown sock piece {name!r}; known: {SOCKS}")
        return self.sock_rgba if name == "socks" else self.cuff_rgba


def _tie_heights(shirt: Layer, distances: Array) -> Array:
    """Z heights at arc-length ``distances`` down the shirt front centreline."""
    below = np.arange(0.0, float(distances[-1]) + _STEP, _STEP)
    heights = front_neck_height(shirt) - below - 1e-6
    line = np.column_stack([np.zeros_like(heights), heights])
    depth = shirt_front(shirt, line, "tie")
    along = np.cumsum(np.hypot(np.diff(depth, prepend=depth[0]), _STEP))
    return np.asarray(np.interp(distances, along - _STEP, heights))


def _grid_faces(rows: int) -> Faces:
    """Faces of ``rows`` downward rows of ``_COLS`` points, turned forward.

    The rows differ in width, so a Delaunay mesh of the points would bridge the
    notches of the outline; the grid's own cells keep it.
    """
    at = np.arange(rows * _COLS, dtype=np.int64).reshape(rows, _COLS)
    a, b, c, d = (
        corner.ravel()
        for corner in (at[:-1, :-1], at[:-1, 1:], at[1:, :-1], at[1:, 1:])
    )
    return np.vstack([np.column_stack([a, c, b]), np.column_stack([b, c, d])])


def _tie_panel(
    shirt: Layer, rows_z: Array, widths: Array, gap: float, thick: float
) -> Trim:
    across = (widths[:, None] * np.linspace(-0.5, 0.5, _COLS)[None, :]).ravel()
    flat = np.column_stack([across, np.repeat(rows_z, _COLS)])
    foot = np.column_stack([shirt_front(shirt, flat, "tie"), flat])
    faces = _grid_faces(len(rows_z))
    normal = vertex_normals(foot, faces)
    slab = closed_slab(foot + gap * normal, faces, normal, thick)
    return Trim(*bound_to_shirt(shirt, slab, np.vstack([foot, foot])))


def tie_widths(settings: TieSettings) -> dict[str, Array]:
    """Width of each row of the ``TIE`` pieces, top down, by name.

    The blade widens from under the knot over 86 % of its length and then runs
    to its tip; the knot narrows downwards to half its width.
    """
    t = np.linspace(0.0, 1.0, _ROWS, dtype=np.float64)
    width, neck = settings.width_m, 0.42 * settings.knot_width_m
    blade = np.where(
        t <= 0.86,
        neck + (width - neck) * (t / 0.86),
        width * (1.0 - 0.94 * (t - 0.86) / 0.14),
    )
    down = np.linspace(0.0, 1.0, _KNOT_ROWS, dtype=np.float64)
    return {"tie": blade, "tie_knot": settings.knot_width_m * (1.0 - 0.5 * down)}


def shirt_tie(shirt: Layer, settings: TieSettings) -> dict[str, Trim]:
    """Return ``tie`` and ``tie_knot`` trims bound to ``shirt`` front sternum."""
    s, h, widths = settings.start_m, settings.knot_height_m, tie_widths(settings)
    knot_d = np.linspace(s, s + h, _KNOT_ROWS, dtype=np.float64)
    blade_d = np.linspace(s + 0.85 * h, s + settings.length_m, _ROWS, dtype=np.float64)
    g, th = settings.gap_m, settings.thickness_m
    return {
        "tie": _tie_panel(shirt, _tie_heights(shirt, blade_d), widths["tie"], g, th),
        "tie_knot": _tie_panel(
            shirt,
            _tie_heights(shirt, knot_d),
            widths["tie_knot"],
            g + 0.6 * th,
            1.35 * th,
        ),
    }


def _over_hem(trousers: Layer, hem: Loop, points: Array) -> Array:
    """Height of ``points`` over the plane of a trouser leg's ``hem``, along it."""
    rim = trousers.vertices[hem.vertices]
    centre = rim.mean(axis=0)
    up = np.linalg.svd(rim - centre, full_matrices=False)[2][-1]
    return np.asarray((points - centre) @ (up if up[2] > 0.0 else -up))


def _sock_band(
    leg: tuple[Array, Faces], span: tuple[float, float], lift: float, thick: float
) -> tuple[Layer, Array]:
    """The part of ``leg`` within ``span``, ``lift`` off the skin, and its feet.

    The columns of ``leg``'s points are position, height over the hem, weights.
    """
    points, faces = leg
    low, high = span
    points, faces = clip_mesh(points, faces, high - points[:, 3])
    if np.isfinite(low):
        points, faces = clip_mesh(points, faces, points[:, 3] - low)
    if len(faces) == 0:
        raise ValueError("sock band clipped empty on the bare leg mesh")
    sheet, weights = points[:, :3], points[:, 4:]
    normal = vertex_normals(sheet, faces)
    solid = closed_slab(sheet + lift * normal, faces, normal, thick)
    return (
        Layer(solid.vertices, np.vstack([weights, weights]), solid.faces),
        np.vstack([sheet, sheet]),
    )


def leg_socks(body: Layer, trousers: Layer, settings: SockSettings) -> dict[str, Trim]:
    """Return ``socks`` and ``sock_cuff`` trims below ``trousers`` knicker hems.

    ``body`` is the undressed body with level leg ends (``body_skin_dress.
    bare_body``). Postconditions: a sock runs from ``_SOCK_TUCK`` over the hem,
    under the trousers' cloth, to the level end of the leg inside the shoe; the
    whole cuff is below the hem. Raises ``ValueError`` for trousers without two
    leg hems or a leg that is too short for the cuff.
    """
    loops = sorted(
        open_loops(trousers.vertices, trousers.faces),
        key=lambda lp: float(trousers.vertices[lp.vertices, 2].mean()),
    )
    if len(loops) != 3:
        raise ValueError("trousers must have a waist opening and two leg hems")
    lift, thick = settings.gap_m, settings.thickness_m
    parts: dict[str, list[tuple[Layer, Array]]] = {"socks": [], "sock_cuff": []}
    for hem in loops[:2]:
        side = float(np.sign(trousers.vertices[hem.vertices, 1].mean()))
        over = _over_hem(trousers, hem, body.vertices)
        mine = side * body.vertices[:, 1] > 0.0
        faces = body.faces[mine[body.faces].all(axis=1)]
        faces = faces[(over[faces] < _SOCK_TUCK).any(axis=1)]
        if len(faces) == 0:
            raise ValueError("no bare leg below the trousers hem for socks")
        leg = np.column_stack([body.vertices, over, body.weights]), faces
        length = -float(over[np.unique(faces)].min())
        top = -settings.start_fraction * length
        low = top - settings.cuff_height_m
        if low <= -length:
            raise ValueError("the sock cuff is longer than the leg below the hem")
        parts["socks"].append(_sock_band(leg, (-np.inf, _SOCK_TUCK), lift, thick))
        parts["sock_cuff"].append(_sock_band(leg, (low, top), lift + thick, thick))
    tree = cKDTree(body.vertices)
    out: dict[str, Trim] = {}
    for name, ((l0, p0), (l1, p1)) in parts.items():
        merged = Layer(
            np.vstack([l0.vertices, l1.vertices]),
            np.vstack([l0.weights, l1.weights]),
            np.vstack([l0.faces, l1.faces + len(l0.vertices)]),
        )
        idx = np.asarray(tree.query(np.vstack([p0, p1]))[1], dtype=np.int64)
        out[name] = Trim(merged, idx)
    return out


def dress_for(spec: Mapping[str, Any]) -> DressSettings:
    """``DressSettings`` with optional attire sleeve/trouser length overrides."""
    from src.shared.python.model_appearance import (
        body_skin_attire as attire,
        body_skin_dress as dress,
    )

    base = dress.load_dress_settings()
    worn = spec.get("subject", {}).get("body_attire")
    ov = attire.load_attire_settings().worn_dress_overrides(worn)
    return replace(
        base,
        sleeve_fraction=ov.get("sleeve_fraction", base.sleeve_fraction),
        trouser_end_fraction=ov.get("trouser_end_fraction", base.trouser_end_fraction),
    )


def attach_period_trims(
    root: Any,
    spec: Mapping[str, Any],
    layers: Mapping[str, Layer],
    materials: Mapping[str, str],
    cloth_fn: Callable[..., str],
    body: Layer,
) -> dict[str, tuple[Trim, str]]:
    """Attach a tie and knee-high socks as plain skins.

    ``body`` is the undressed body the socks are cut from (:func:`leg_socks`).
    """
    from src.shared.python.model_appearance import body_skin_attire as attire

    worn, loaded = (
        spec.get("subject", {}).get("body_attire"),
        attire.load_attire_settings(),
    )
    shirt_mat, trouser_mat = materials["shirt"], materials["trousers"]
    out: dict[str, tuple[Trim, str]] = {}
    if (ts := loaded.worn_tie(worn)) is not None:
        out |= {
            n: (r, cloth_fn(root, shirt_mat, n, ts.rgba(n)))
            for n, r in shirt_tie(layers["shirt"], ts).items()
        }
    if (ss := loaded.worn_socks(worn)) is not None:
        out |= {
            n: (r, cloth_fn(root, trouser_mat, n, ss.rgba(n)))
            for n, r in leg_socks(body, layers["trousers"], ss).items()
        }
    return out
