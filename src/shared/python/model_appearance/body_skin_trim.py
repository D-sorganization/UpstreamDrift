"""Trim of the skinned CC0 golfer: collar, sleeve cuffs, belt, buckle (#17211).

Each trim is a tube along one opening of the shirt skin: a closed ring, except
the collar, which is an arc split at the front placket with capped ends. A
station of the tube stands on one vertex of the opening's edge loop. A cuff
station carries that vertex's skin weights. A collar station follows the neck
and thorax, interpolating from the stand to the crown. In the station's
plane (the opening's axis and the direction away from its centre) a centre
line is laid step by step: a step takes the direction asked for, turned
outward only as far as it must be to stay clear of the shirt and the body
(``_lay``). The collar is a stand up the neck and a leaf folded down over the
shirt, shorter at the ends of the arc and longest at the collar points. A
positive ``tip_m`` makes its last ``tip_m`` a trim of its own, so the tipping
stripe lies on no other surface.

The shirt is tucked: its hem hangs inside the trousers, whose waist edge is the
junction that shows. The belt is a band over that edge, row by row as near the
cloth as its gap allows; it carries the weights of the trouser vertices nearest
to its centre line, evened along the ring. The buckle is a flat frame laid on the
belt's front with one trouser vertex's weights, so it moves as one piece.

Openings are told apart by place, in the fitted rest space (x forward, y to
the subject's left, z up): one that does not straddle the midplane is a sleeve
end, and the higher of the two that do is the neck.
Values are in ``attire_settings.json``. Appearance only; headless.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from src.shared.python.model_appearance.body_skin_dress import Layer
from src.shared.python.model_appearance.body_skin_mesh import (
    Faces,
    clip_mesh,
    boundary_edges,
    open_loops,
)
from src.shared.python.model_appearance.geometry import Mesh
from src.shared.python.model_appearance.mesh_penetration import signed_mesh_distances

Array = NDArray[np.float64]
Ints = NDArray[np.int64]
TRIMS = ("collar", "collar_tip", "cuff_l", "cuff_r")
# the only skin groups a collar may follow
_COLLAR_GROUPS = ("thorax", "neck_lower", "neck_middle", "neck_upper")
_TURNS = np.radians(np.arange(0.0, 181.0, 10.0))  # outward turns a step may take
# metres a belt row may stand out
_REACHES: Array = np.arange(0.0, 0.061, 0.001, dtype=np.float64)
_EVEN_PASSES = 12  # smoothing passes round a ring
_FOLD_STEPS = 4  # chords in the semicircular roll
_LEAF_STEPS = 3  # centre-line steps of the leaf above its tipping stripe
_BELT_STEPS = 4  # rows of the belt below the trousers' waist edge
_BUCKLE_STATIONS = 48


def check_sizes(settings: Any, label: str, zero: Sequence[str] = ()) -> None:
    """Raise ``ValueError`` for a value of ``settings`` that is not positive.

    The values named in ``zero`` may also be zero.
    """
    for name in (f.name for f in fields(settings) if not f.name.endswith("_rgba")):
        value = getattr(settings, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{label} {name} must be a number, got {value!r}")
        if not (
            math.isfinite(value) and (value > 0.0 or value == 0.0 and name in zero)
        ):
            raise ValueError(f"{label} {name} must be positive, got {value}")


@dataclass(frozen=True)
class TrimSettings:
    """Sizes in metres (``lean`` a slope) and colours; sources live in ``attire_settings.json``."""

    collar_rgba: tuple[float, ...] | None
    tip_rgba: tuple[float, ...]
    cuff_rgba: tuple[float, ...]
    foot_m: float
    lean: float
    stand_m: float
    fold_m: float
    leaf_m: float
    front_leaf_m: float
    point_m: float
    opening_deg: float
    tip_m: float
    cuff_m: float
    cuff_foot_m: float
    cuff_gap_m: float
    clearance_m: float
    thickness_m: float

    def __post_init__(self) -> None:
        """Raises ``ValueError`` for a size that is not positive or cannot fit."""
        if self.tip_rgba is None or self.cuff_rgba is None:
            raise ValueError("only collar_rgba may be null (the shirt's colour)")
        check_sizes(self, "trim", zero=("tip_m",))
        if not self.tip_m < self.front_leaf_m <= self.leaf_m:
            raise ValueError("trim needs tip_m < front_leaf_m <= leaf_m")
        if self.opening_deg >= 60.0:  # the points fade out over three openings
            raise ValueError("trim opening_deg must be under 60")
        if self.thickness_m >= min(self.clearance_m, self.cuff_gap_m, self.fold_m):
            raise ValueError("trim thickness_m must be under the gaps and fold_m")

    def rgba(self, name: str, shirt_rgba: Sequence[float]) -> tuple[float, ...]:
        """Colour of trim ``name`` on a shirt of ``shirt_rgba``."""
        if name not in TRIMS:
            raise ValueError(f"unknown trim {name!r}; known: {TRIMS}")
        if name == "collar":
            return tuple(self.collar_rgba or shirt_rgba)
        return self.tip_rgba if name == "collar_tip" else self.cuff_rgba


@dataclass(frozen=True)
class BeltSettings:
    """Belt and buckle: sizes in metres, MuJoCo shading shares and colours."""

    belt_rgba: tuple[float, ...]
    buckle_rgba: tuple[float, ...]
    above_m: float
    height_m: float
    gap_m: float
    thickness_m: float
    buckle_width_m: float
    buckle_height_m: float
    buckle_rim_m: float
    buckle_specular: float
    buckle_shininess: float

    def __post_init__(self) -> None:
        """Raises ``ValueError`` for a size that is not positive or cannot fit."""
        if self.belt_rgba is None or self.buckle_rgba is None:
            raise ValueError("the belt and its buckle need a colour each")
        check_sizes(self, "belt")
        if self.above_m >= self.height_m or self.thickness_m >= 2.0 * self.gap_m:
            raise ValueError("belt needs above_m < height_m, thickness_m < 2 gap_m")
        if 2.0 * self.buckle_rim_m >= min(self.buckle_width_m, self.buckle_height_m):
            raise ValueError("belt buckle_rim_m leaves no opening in the buckle")
        if max(self.buckle_specular, self.buckle_shininess) > 1.0:
            raise ValueError("belt buckle shading shares must not pass 1")


@dataclass(frozen=True)
class Trim:
    """One trim solid and, per vertex, the vertex its weights are from.

    A collar's indices run over the shirt's vertices and then the bare skin's.
    """

    layer: Layer
    source: Ints


@dataclass(frozen=True)
class _Stations:
    """Plane of each station of a ring: its foot, the opening's axis, outward."""

    foot: Array
    up: Array
    out: Array


def shirt_openings(vertices: Array, faces: Faces) -> dict[str, Ints]:
    """Vertex loops of the ``neck``, ``cuff_l`` and ``cuff_r`` openings, in order.

    Raises ``ValueError`` unless the mesh has closed loops only: two across the
    midplane (neck and waist) and one on each side of it.
    """
    loops = open_loops(vertices, faces)
    if not all(loop.closed for loop in loops):
        raise ValueError("a shirt opening is not a closed loop")
    found: dict[str, list[Ints]] = {"middle": [], "cuff_l": [], "cuff_r": []}
    for loop in loops:
        across = vertices[loop.vertices, 1]
        side = "cuff_l" if across.min() > 0.0 else "cuff_r"
        middle = across.min() < 0.0 < across.max()
        found["middle" if middle else side].append(loop.vertices)
    if [len(rings) for rings in found.values()] != [2, 1, 1]:
        raise ValueError("a shirt has a neck, a waist and two sleeve openings")
    neck = max(found["middle"], key=lambda ring: float(vertices[ring, 2].mean()))
    return {"neck": neck, "cuff_l": found["cuff_l"][0], "cuff_r": found["cuff_r"][0]}


def _unit(vectors: Array) -> Array:
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.asarray(vectors / np.maximum(length, 1e-12))


def _even(ring: Array) -> Array:
    """One smoothing pass of per-station values round a closed ring."""
    around = np.roll(ring, 1, axis=0) + np.roll(ring, -1, axis=0)
    return np.asarray(0.5 * ring + 0.25 * around)


def _stations(vertices: Array, loop: Ints) -> _Stations:
    """Station planes of ``loop``; the axis points out of the garment.

    The feet are the loop's vertices with the jags of its cut edge evened out,
    at the loop's own size.
    """
    foot = vertices[loop]
    centre = foot.mean(axis=0)
    size = np.linalg.norm(foot - centre)
    for _ in range(_EVEN_PASSES):
        foot = _even(foot)
    foot = centre + (foot - centre) * size / np.linalg.norm(foot - centre)
    axis = np.linalg.svd(foot - centre, full_matrices=False)[2][-1]
    if axis @ (centre - vertices.mean(axis=0)) < 0.0:
        axis = -axis
    spoke = foot - centre
    out = _unit(spoke - np.outer(spoke @ axis, axis))
    return _Stations(foot, np.broadcast_to(axis, foot.shape), out)


def closed_solid(layer: Layer) -> Mesh:
    """``layer`` with each open loop capped by a fan to its centre.

    The solid a trim must stay out of. Raises ``ValueError`` for an open chain
    that is not a closed loop.
    """
    vertices, faces = [layer.vertices], [layer.faces]
    hub = len(layer.vertices)
    for loop in open_loops(layer.vertices, layer.faces):
        if not loop.closed:
            raise ValueError("the layer has an open edge that is not a closed loop")
        vertices.append(layer.vertices[loop.vertices].mean(axis=0, keepdims=True))
        centre = np.full(len(loop.edges), hub)
        faces.append(np.column_stack([loop.edges[:, ::-1], centre]))
        hub += 1
    return Mesh(np.vstack(vertices), np.vstack(faces))


def _solids(layers: Sequence[Layer], ring: _Stations, reach: float) -> list[Mesh]:
    """The parts of ``layers`` within ``reach`` of ``ring``, as closed solids.

    Cutting them first keeps the distance queries short; a layer whose cut
    leaves an open chain is kept whole.
    """
    centre = ring.foot.mean(axis=0)
    radius = np.linalg.norm(ring.foot - centre, axis=1).max() + reach
    solids = []
    for layer in layers:
        level = radius - np.linalg.norm(layer.vertices - centre, axis=1)
        points, faces = clip_mesh(layer.vertices, layer.faces, level)
        near = Layer(points, np.empty((len(points), 0)), faces)
        whole = not all(loop.closed for loop in open_loops(points, faces))
        solids.append(closed_solid(layer if whole else near))
    return solids


def _lay(
    start: Array,
    ahead: Array,
    out: Array,
    length: Array | float,
    solids: Sequence[Mesh],
    gap: float,
) -> Array:
    """End of a step of ``length`` from ``start``, ``gap`` clear of ``solids``.

    Each station's step goes ``ahead``, turned towards ``out`` by the least
    turn that is clear; turns are evened along the ring, never below that.
    Raises ``ValueError`` when no turn of a station is clear.
    """
    side = _unit(out - np.einsum("ij,ij->i", out, ahead)[:, None] * ahead)
    reach = np.broadcast_to(np.asarray(length, float), len(start))[:, None]

    def end(turn: Array) -> Array:
        cos, sin = np.cos(turn)[:, None], np.sin(turn)[:, None]
        return np.asarray(start + reach * (cos * ahead + sin * side))

    return end(_least(_TURNS, end, solids, gap))


def _least(
    tries: Array, place: Callable[[Array], Array], solids: Sequence[Mesh], gap: float
) -> Array:
    """Per station the first of ``tries`` whose ``place`` is ``gap`` clear.

    ``place`` maps one value per station to points. The values are evened along
    the ring, never below the least. Raises ``ValueError`` when a station has none.
    """
    least = np.zeros(len(place(tries[:1])))
    left = np.arange(len(least))
    for value in tries:  # only the stations no smaller value has cleared
        least[left] = value
        points = place(least)[left]
        blocked = np.zeros(len(left), dtype=bool)
        for solid in solids:
            free = np.flatnonzero(~blocked)
            blocked[free] = signed_mesh_distances(points[free], solid) < gap
        left = left[blocked]
        if not len(left):
            break
    else:
        raise ValueError(f"no trim step clears the garments and body by {gap} m")
    even: Array = least
    for _ in range(_EVEN_PASSES):
        even = np.maximum(least, _even(even))
    return even


def _tube(
    line: Sequence[Array],
    ring: _Stations,
    thickness: float,
    closed: bool = True,
    *,
    knit: bool = False,
) -> tuple[Any, Any]:
    """Closed solid of ``thickness`` about the centre lines ``line``.

    ``line`` holds the ring's points step by step. A ``closed`` tube joins its
    last station to its first; otherwise both ends are capped, without a new
    vertex. Returns vertices, station by station, and outward faces.
    """
    centre = np.stack(line, axis=1)
    along = _unit(np.gradient(centre, axis=1))
    across = np.cross(np.cross(ring.up, ring.out)[:, None, :], along)
    half = 0.5 * thickness * _unit(across)
    if knit:
        # Shallow flutes in the mesh give the untextured skin a ribbed normal
        # field. Fit whole repeats around each cuff to avoid a seam.
        count = len(centre)
        phase = 2 * np.pi * round(count / 3) * np.arange(count) / count
        half *= (0.95 + 0.05 * np.cos(phase))[:, None, None]
    outline = np.concatenate([centre + half, (centre - half)[:, ::-1]], axis=1)
    stations, sides = outline.shape[:2]
    ids = np.arange(stations * sides).reshape(stations, sides)
    right, below = np.roll(ids, -1, axis=0), np.roll(ids, -1, axis=1)
    corner = np.roll(right, -1, axis=1)
    quads = np.stack([ids, right, corner, below], -1)
    if not closed:  # a ladder across the cloth closes each end
        # Span the narrow foot with the opposite diagonal so the rim normal
        # follows the outside of the stand as the shoulders rotate.
        quads[:, -1] = np.roll(quads[:, -1], 1, axis=1)
        near = np.arange(sides // 2 - 1)
        far = sides - 1 - near
        rungs = np.stack([near, near + 1, far - 1, far], -1)
        ends = [ids[0][rungs], ids[-1][rungs[:, ::-1]]]
        quads = np.concatenate([quads[:-1].reshape(-1, 4), *ends])
    faces: Ints = quads.reshape(-1, 4)[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
    vertices = outline.reshape(-1, 3)
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0.0:
        faces = faces[:, ::-1]
    return vertices, faces


def _off_front(ring: _Stations) -> Array:
    """Degrees of each station from dead ahead."""
    return np.degrees(np.arctan2(np.abs(ring.out[:, 1]), ring.out[:, 0]))


def _arc(ring: _Stations, settings: TrimSettings) -> Ints:
    """Stations of the open collar in order, from one side of the placket round.

    Raises ``ValueError`` unless the opening leaves one gap in the ring.
    """
    keep = _off_front(ring) >= 0.5 * settings.opening_deg
    starts = np.flatnonzero(keep & ~np.roll(keep, 1))
    if len(starts) != 1:
        raise ValueError("the collar's opening must leave one gap at the front")
    around = np.roll(np.arange(len(keep)), -starts[0])
    return np.asarray(around[: keep.sum()], dtype=np.int64)


def _collar_weights(weights: Array, groups: Sequence[str]) -> Array:
    """``weights`` moved onto the neck and thorax groups.

    The head's share goes to the upper neck, which takes most of its turn, and
    every other share (clavicle, shoulder, spine) to the thorax. Raises
    ``ValueError`` unless ``groups`` names one column each, among them the
    thorax and the neck groups.
    """
    names = list(groups)
    if len(names) != weights.shape[1] or not set(_COLLAR_GROUPS) <= set(names):
        raise ValueError("groups must name each weight column, thorax and neck too")
    held = np.where(np.isin(names, _COLLAR_GROUPS), weights, 0.0)
    if "head" in names:
        held[:, names.index("neck_upper")] += weights[:, names.index("head")]
    held[:, names.index("thorax")] += weights.sum(axis=1) - held.sum(axis=1)
    return np.asarray(held)


def _even_arc(rows: Array) -> Array:
    """``_EVEN_PASSES`` smoothing passes along an open arc's stations (axis 0)."""
    for _ in range(_EVEN_PASSES):
        held = np.concatenate([rows[:1], rows, rows[-1:]])  # the ends do not wrap
        rows = np.asarray(0.5 * rows + 0.25 * (held[:-2] + held[2:]))
    return rows


def _leaf_length(ring: _Stations, settings: TrimSettings) -> Array:
    """Leaf length per station: short at the ends, longest at the points.

    The ends stand half of ``opening_deg`` from dead ahead, the points at it.
    """
    forward = _off_front(ring)
    opened = np.clip(2.0 * forward / settings.opening_deg - 1.0, 0.0, 1.0)
    faded = np.clip((forward / settings.opening_deg - 1.0) / 2.0, 0.0, 1.0)
    point = settings.leaf_m + settings.point_m * (1.0 - faded)
    return np.asarray(
        settings.front_leaf_m + (point - settings.front_leaf_m) * opened**2
    )


def _collar(
    ring: _Stations, solids: Sequence[Mesh], settings: TrimSettings
) -> dict[str, list[Array]]:
    """Centre lines all round of the collar (stand, fold, leaf) and any tipping."""
    gap = settings.clearance_m
    inward = _unit(ring.up - settings.lean * ring.out)
    foot = _lay(ring.foot, inward, ring.out, settings.foot_m, solids, gap)
    top = _lay(foot, inward, ring.out, settings.stand_m, solids, gap)
    rise = _unit(top - foot)
    away = _unit(ring.out - np.einsum("ij,ij->i", ring.out, rise)[:, None] * rise)
    fold = 0.5 * settings.fold_m
    line = [foot, top]
    for angle in np.linspace(0, np.pi, _FOLD_STEPS + 1)[1:]:
        line.append(top + fold * (np.sin(angle) * rise + (1 - np.cos(angle)) * away))
    length = _leaf_length(ring, settings) - settings.tip_m
    # Allow the shoulder to lift the shirt under the free edge of the leaf.
    gap += settings.thickness_m
    for _ in range(_LEAF_STEPS):
        line.append(_lay(line[-1], -rise, away, length / _LEAF_STEPS, solids, gap))
    if settings.tip_m == 0.0:
        return {"collar": line}
    edge = _lay(line[-1], -rise, away, settings.tip_m, solids, gap)
    return {"collar": line, "collar_tip": [line[-1], edge]}


def _cuff(
    ring: _Stations, solids: Sequence[Mesh], settings: TrimSettings
) -> list[Array]:
    """Centre line of a sleeve cuff: from over the sleeve's hem down the arm."""
    gap, half = settings.cuff_gap_m, 0.5 * settings.cuff_m
    onto = _unit(ring.out - ring.up)  # outward and up the sleeve
    line = [_lay(ring.foot, onto, ring.up, settings.cuff_foot_m, solids, gap)]
    for _ in range(2):
        line.append(_lay(line[-1], ring.up, ring.out, half, solids, gap))
    return line


def _open_collar(
    line: Sequence[Array],
    ring: _Stations,
    under: Layer,
    settings: TrimSettings,
    groups: Sequence[str],
) -> Trim:
    """The arc of the all-round ``line`` that leaves the placket open, capped.

    The two faces of a fold share a blend through its thickness. The stand
    and leaf follow the same anchors at equal heights to avoid crossing.
    """
    arc = _arc(ring, settings)
    open_ring = _Stations(ring.foot[arc], ring.up[arc], ring.out[arc])
    steps = [step[arc] for step in line]
    vertices, faces = _tube(
        steps, open_ring, settings.thickness_m, closed=False, knit=True
    )
    source = np.asarray(cKDTree(under.vertices).query(vertices)[1], dtype=np.int64)
    moved = _collar_weights(under.weights[source], groups)
    # Share a blend through both faces of the fabric. Independent blends
    # can push one side of a thin fold through the other in the backswing.
    section = moved.reshape(len(arc), 2 * len(line), -1)
    paired = _even_arc(0.5 * (section + section[:, ::-1]))
    if len(steps) == 2:  # separate tipping stripe
        return Trim(Layer(vertices, paired.reshape(moved.shape), faces), source)
    # The front of the neckband turns with the neck above the clavicles.
    # Ease that extra share to zero at the sides and across the nape.
    follow = np.clip(open_ring.out[:, :1], 0, 0.5)
    base = paired[:, 0] * (1 - follow)
    base[:, list(groups).index("neck_upper")] += follow[:, 0]
    crown = paired[:, 1 : 2 + _FOLD_STEPS].mean(axis=1)
    rise = steps[1] - steps[0]
    depth = np.einsum("ij,ikj->ik", rise, steps[1][:, None] - np.stack(steps, axis=1))
    depth /= np.sum(rise**2, axis=1)[:, None]
    t = np.clip(depth, 0, 1)[:, :, None]
    blend = crown[:, None] + t * (base - crown)[:, None]
    weights = np.concatenate([blend, blend[:, ::-1]], axis=1)
    return Trim(Layer(vertices, weights.reshape(moved.shape), faces), source)


def shirt_trims(
    shirt: Layer, skin: Layer, settings: TrimSettings, groups: Sequence[str]
) -> dict[str, Trim]:
    """The ``TRIMS`` of ``shirt``, worn over the bare ``skin``, by name.

    Both layers are in the fitted rest pose; ``groups`` names their weight
    columns. Postconditions: each trim is one closed solid with outward faces,
    one station per vertex of its opening (the collar's leave out the front
    placket, and ``collar_tip`` is absent without ``tip_m``); its centre line
    clears shirt and skin by the settings' gap; a cuff vertex has its source
    vertex's weights, a collar follows neck and thorax anchors. Raises
    ``ValueError`` for a mesh without a shirt's openings or thorax weights, or a
    trim that cannot be laid clear.
    """
    openings = shirt_openings(shirt.vertices, shirt.faces)
    rings = {name: _stations(shirt.vertices, loop) for name, loop in openings.items()}
    reach = settings.foot_m + settings.leaf_m + settings.point_m
    solids = {k: _solids((shirt, skin), ring, reach) for k, ring in rings.items()}
    lines: Mapping[str, list[Array]] = {
        **_collar(rings["neck"], solids["neck"], settings),
        **{side: _cuff(rings[side], solids[side], settings) for side in TRIMS[2:]},
    }
    under = Layer(
        np.vstack([shirt.vertices, skin.vertices]),
        np.vstack([shirt.weights, skin.weights]),
        shirt.faces,
    )
    trims = {}
    for name, line in lines.items():
        if name not in openings:  # the collar and any tipping
            trims[name] = _open_collar(line, rings["neck"], under, settings, groups)
            continue
        vertices, faces = _tube(line, rings[name], settings.thickness_m, knit=True)
        source = np.repeat(openings[name], 2 * len(line))
        trims[name] = Trim(Layer(vertices, shirt.weights[source], faces), source)
    return trims


def neckband_facing(shirt: Layer, collar: Layer, settings: TrimSettings) -> Layer:
    """Extend the shirt's open neckline up to the underside of the stand.

    Preserve the original shirt indices and the open front. The upper rim
    follows the base of the collar, leaving half a cloth thickness between
    them. Raise ValueError for a collar with a different station layout.
    """
    neck = shirt_openings(shirt.vertices, shirt.faces)["neck"]
    ring = _stations(shirt.vertices, neck)
    lower = neck[_arc(ring, settings)]
    width = 2 * (2 + _FOLD_STEPS + _LEAF_STEPS)
    if len(collar.vertices) != len(lower) * width:
        raise ValueError("collar does not match the shirt neckline")
    rows = collar.vertices.reshape(len(lower), width, 3)
    foot = 0.5 * (rows[:, 0] + rows[:, -1])
    top = 0.5 * (rows[:, 1] + rows[:, -2])
    rim = foot - 0.5 * settings.thickness_m * _unit(top - foot)
    # Divide the tall facing at the seam so its large triangles do not
    # reverse the area-weighted normals of the fine neckline triangles.
    middle = len(shirt.vertices) + np.arange(len(lower))
    upper = middle + len(lower)
    bottom = np.concatenate([lower[:-1], middle[:-1]])
    top_row = np.concatenate([middle[:-1], upper[:-1]])
    next_bottom = np.concatenate([lower[1:], middle[1:]])
    quads = np.column_stack([bottom, next_bottom, top_row + 1, top_row])
    faces: Ints = quads[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
    # A loop can be walked in either direction. The new edge must oppose
    # the shirt's existing edge, so their common seam is manifold.
    edges = boundary_edges(shirt.faces)
    if np.any(np.all(edges == lower[:2], axis=1)):
        faces = faces[:, ::-1]
    rim_weights = collar.weights[::width]
    return Layer(
        np.vstack([shirt.vertices, 0.6 * shirt.vertices[lower] + 0.4 * rim, rim]),
        np.vstack(
            [shirt.weights, 0.6 * shirt.weights[lower] + 0.4 * rim_weights, rim_weights]
        ),
        np.vstack([shirt.faces, faces]),
    )


def _band(ring: _Stations, cloth: Mesh, settings: BeltSettings) -> list[Array]:
    """Rows of the belt's centre line, top first, each as near as ``gap_m`` allows.

    The top row stands straight above the row on the waist edge, which hangs
    outside the tucked shirt, so the flat face between the two clears that edge.
    """

    def row(height: float) -> Array:
        foot = ring.foot + height * ring.up

        def place(reach: Array) -> Array:
            return np.asarray(foot + reach[:, None] * ring.out)

        return place(_least(_REACHES, place, [cloth], settings.gap_m))

    drop = settings.height_m - settings.above_m
    rows = [row(height) for height in np.linspace(0.0, -drop, _BELT_STEPS + 1)]
    return [rows[0] + settings.above_m * ring.up, *rows]


def _buckle(belt: Array, settings: BeltSettings) -> tuple[Any, Any]:
    """A flat rounded frame that stands clear of the belt's front centre."""
    half = 0.5 * np.array([settings.buckle_width_m, settings.buckle_height_m])
    front = belt[(belt[:, 0] > 0.0) & (np.abs(belt[:, 1]) < half[0])]
    centre = 0.5 * (front.min(axis=0) + front.max(axis=0))
    normal = np.linalg.svd(front - front.mean(axis=0), full_matrices=False)[2][-1]
    normal = normal * np.sign(normal[0])  # forward
    centre = centre + (((front - centre) @ normal).max() + settings.gap_m) * normal
    side = _unit(np.cross([0.0, 0.0, 1.0], normal))
    turn = np.linspace(0.0, 2.0 * np.pi, _BUCKLE_STATIONS, endpoint=False)
    round_ = np.column_stack([np.cos(turn), np.sin(turn)])
    round_ = np.sign(round_) * np.sqrt(np.abs(round_))  # a squared-off ellipse
    axes = np.stack([side, np.cross(normal, side)])
    sizes = (half - settings.buckle_rim_m, half)
    line = [centre + round_ * size @ axes for size in sizes]
    up = np.broadcast_to(normal, line[1].shape)
    frame = _Stations(line[1], up, _unit(line[1] - centre))
    return _tube(line, frame, settings.thickness_m)


def waist_belt(trousers: Layer, settings: BeltSettings) -> dict[str, Trim]:
    """The ``belt`` round the waist of ``trousers`` and its ``buckle``, by name.

    The layer is in the fitted rest pose. Postconditions: belt and buckle are
    one closed tube each with outward faces; the belt's centre line clears the
    trousers by ``gap_m``; the buckle has its source vertex's weights and the belt
    its sources', evened along the ring so that no step shows when posed. Raises
    ``ValueError`` for a mesh without a waist and two leg ends.
    """
    loops = open_loops(trousers.vertices, trousers.faces)
    if len(loops) != 3 or not all(loop.closed for loop in loops):
        raise ValueError("trousers have a waist opening and two leg ends")
    ring = _stations(trousers.vertices, loops[0].vertices)
    cloth = _solids([trousers], ring, settings.height_m + float(_REACHES[-1]))[0]
    line = _band(ring, cloth, settings)
    nearest = cKDTree(trousers.vertices).query
    near = np.asarray(nearest(np.stack(line, axis=1))[1], dtype=np.int64)
    belt, faces = _tube(line, ring, settings.thickness_m)
    weights = trousers.weights[near]
    for _ in range(_EVEN_PASSES):  # no step where the nearest vertex changes
        weights = _even(weights)
    weights = np.concatenate([weights, weights[:, ::-1]], axis=1)
    source = np.concatenate([near, near[:, ::-1]], axis=1).ravel()
    frame, sides = _buckle(belt, settings)
    held = np.full(len(frame), nearest(frame.mean(axis=0))[1], dtype=np.int64)
    return {
        "belt": Trim(Layer(belt, weights.reshape(len(belt), -1), faces), source),
        "buckle": Trim(Layer(frame, trousers.weights[held], sides), held),
    }
