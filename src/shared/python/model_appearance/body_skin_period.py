"""Period attire trims for the skinned golfer: tie, placket hook, socks (#16432).

Pure visual ``Layer`` solids lifted ``gap_m`` along garment/skin normals and
bound to underlying weights (zero mass, inertia, or contact). Headless.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.spatial import Delaunay, cKDTree

from src.shared.python.model_appearance.body_skin_dress import DressSettings, Layer
from src.shared.python.model_appearance.body_skin_mesh import (
    Faces,
    clip_mesh,
    open_loops,
    vertex_normals,
)
from src.shared.python.model_appearance.body_skin_placket import (
    _front,
    _slab,
    _worn,
    shirt_placket,
)
from src.shared.python.model_appearance.body_skin_trim import (
    Array,
    Trim,
    check_sizes,
    shirt_openings,
)

TIE, SOCKS = ("tie", "tie_knot"), ("socks", "sock_cuff")
_STEP, _COLS, _ROWS, _KNOT_ROWS = 0.001, 7, 28, 8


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
    """Knee-high sock tube and contrasting cuff band (metres, RGBA)."""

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
    neck = shirt.vertices[shirt_openings(shirt.vertices, shirt.faces)["neck"]]
    below = np.arange(0.0, float(distances[-1]) + _STEP, _STEP)
    heights = neck[neck[:, 0].argmax(), 2] - below - 1e-6
    depth = _front(shirt, np.column_stack([np.zeros_like(heights), heights]))
    along = np.cumsum(np.hypot(np.diff(depth, prepend=depth[0]), _STEP))
    return np.asarray(np.interp(distances, along - _STEP, heights))


def _tie_panel(
    shirt: Layer, rows_z: Array, widths: Array, gap: float, thick: float
) -> Trim:
    across = (widths[:, None] * np.linspace(-0.5, 0.5, _COLS)[None, :]).ravel()
    flat = np.column_stack([across, np.repeat(rows_z, _COLS)])
    foot = np.column_stack([_front(shirt, flat), flat])
    faces: Faces = Delaunay(flat).simplices.astype(np.int64)
    normal = vertex_normals(foot, faces)
    if float(normal[:, 0].mean()) < 0.0:
        faces, normal = faces[:, ::-1], -normal
    slab = _slab(foot + gap * normal, faces, normal, thick)
    return Trim(*_worn(shirt, slab, np.vstack([foot, foot])))


def shirt_tie(shirt: Layer, settings: TieSettings) -> dict[str, Trim]:
    """Return ``tie`` and ``tie_knot`` trims bound to ``shirt`` front sternum."""
    s, h, kw = settings.start_m, settings.knot_height_m, settings.knot_width_m
    knot_d = np.linspace(s, s + h, _KNOT_ROWS, dtype=np.float64)
    blade_d = np.linspace(s + 0.85 * h, s + settings.length_m, _ROWS, dtype=np.float64)
    knot_w = kw * (1.0 - 0.5 * np.linspace(0.0, 1.0, _KNOT_ROWS, dtype=np.float64))
    t, w = np.linspace(0.0, 1.0, _ROWS, dtype=np.float64), settings.width_m
    blade_w = np.where(
        t <= 0.86,
        0.42 * kw + (w - 0.42 * kw) * (t / 0.86),
        w * (1.0 - 0.94 * (t - 0.86) / 0.14),
    )
    g, th = settings.gap_m, settings.thickness_m
    return {
        "tie": _tie_panel(shirt, _tie_heights(shirt, blade_d), blade_w, g, th),
        "tie_knot": _tie_panel(
            shirt, _tie_heights(shirt, knot_d), knot_w, g + 0.6 * th, 1.35 * th
        ),
    }


def _sock_band(
    packed: Array, faces: Faces, top: float, bot: float, gap: float, thick: float
) -> tuple[Layer, Array]:
    pts, tri = clip_mesh(packed, faces, top - packed[:, 2])
    pts, tri = clip_mesh(pts, tri, pts[:, 2] - bot)
    if len(tri) == 0:
        raise ValueError("sock band clipped empty on the bare leg mesh")
    sheet, weights = pts[:, :3], pts[:, 3:]
    normal = vertex_normals(sheet, tri)
    solid = _slab(sheet + gap * normal, tri, normal, thick)
    return (
        Layer(solid.vertices, np.vstack([weights, weights]), solid.faces),
        np.vstack([sheet, sheet]),
    )


def leg_socks(
    skin: Layer,
    trousers: Layer,
    settings: SockSettings,
    *,
    ankle_z_m: float | None = None,
) -> dict[str, Trim]:
    """Return ``socks`` and ``sock_cuff`` trims below ``trousers`` knicker hems."""
    loops = sorted(
        open_loops(trousers.vertices, trousers.faces),
        key=lambda lp: float(trousers.vertices[lp.vertices, 2].mean()),
    )
    if len(loops) != 3:
        raise ValueError("trousers must have a waist opening and two leg hems")
    tree = cKDTree(skin.vertices)
    packed = np.column_stack([skin.vertices, skin.weights])
    parts: dict[str, list[tuple[Layer, Array]]] = {"socks": [], "sock_cuff": []}
    for loop in loops[:2]:
        v = trousers.vertices[loop.vertices]
        cy, hem_z = float(v[:, 1].mean()), float(v[:, 2].mean())
        sign = 1.0 if cy >= 0.0 else -1.0
        keep = (
            (sign * skin.vertices[:, 1] > 0.0)
            & (skin.vertices[:, 2] <= hem_z + 0.06)
            & (np.abs(skin.vertices[:, 1] - cy) < 0.16)
        )
        tri = skin.faces[keep[skin.faces].all(axis=1)]
        if len(tri) == 0:
            raise ValueError("no exposed bare leg below the trousers hem for socks")
        lz = skin.vertices[np.unique(tri), 2]
        top_max = float(lz.max())
        ankle = (
            float(lz.min()) if ankle_z_m is None else max(float(lz.min()), ankle_z_m)
        )
        top = top_max - settings.start_fraction * (top_max - ankle)
        g, th = settings.gap_m, settings.thickness_m
        bot = max(ankle, top - settings.cuff_height_m)
        parts["socks"].append(_sock_band(packed, tri, top, ankle, g, th))
        parts["sock_cuff"].append(_sock_band(packed, tri, top, bot, g + th, th))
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
    full_skin: Layer | None = None,
) -> dict[str, tuple[Trim, str]]:
    """Attach placket (non-default attires), tie, and knee-high socks as plain skins."""
    from src.shared.python.model_appearance import body_skin_attire as attire

    worn, loaded = (
        spec.get("subject", {}).get("body_attire"),
        attire.load_attire_settings(),
    )
    shirt_mat, trouser_mat = materials["shirt"], materials["trousers"]
    shirt_rgba = tuple(
        float(v)
        for v in next(m for m in root.iter("material") if m.get("name") == shirt_mat)
        .get("rgba", "")
        .split()
    )
    out: dict[str, tuple[Trim, str]] = {}
    if worn and worn not in (attire.NO_ATTIRE, loaded.default):
        if (ps := loaded.worn_placket(worn)) is not None:
            out |= {
                n: (r, cloth_fn(root, shirt_mat, n, ps.rgba(n, shirt_rgba)))
                for n, r in shirt_placket(layers["shirt"], ps).items()
            }
    if (ts := loaded.worn_tie(worn)) is not None:
        out |= {
            n: (r, cloth_fn(root, shirt_mat, n, ts.rgba(n)))
            for n, r in shirt_tie(layers["shirt"], ts).items()
        }
    if (ss := loaded.worn_socks(worn)) is not None:
        src = full_skin if full_skin is not None else layers["skin"]
        out |= {
            n: (r, cloth_fn(root, trouser_mat, n, ss.rgba(n)))
            for n, r in leg_socks(src, layers["trousers"], ss).items()
        }
    return out
