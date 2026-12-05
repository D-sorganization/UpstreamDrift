"""Triangle-mesh steps shared by the CC0 body skin layers (#15299).

Normals, open edges, depth under the surface, height over a surface, one
Laplacian pass, an exact cut on a level set and a split along one, on
plain ``(N, 3)`` and ``(F, 3)`` arrays. Appearance only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

Array = NDArray[np.float64]
Faces = NDArray[np.int64]


def vertex_normals(vertices: Array, faces: Faces) -> Array:
    """Area-weighted unit vertex normals."""
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    normals = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(normals, faces[:, k], np.cross(b - a, c - a))
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(length, 1e-12)


def vertex_areas(vertices: Array, faces: Faces) -> Array:
    """Surface area per vertex: a third of each face it belongs to."""
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    share = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 6.0
    areas = np.zeros(len(vertices))
    for k in range(3):
        np.add.at(areas, faces[:, k], share)
    return areas


def _face_cross(vertices: Array, faces: Faces) -> Array:
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    return np.asarray(np.cross(b - a, c - a), dtype=float)


def folded_faces(vertices: Array, faces: Faces) -> NDArray[np.bool_]:
    """Faces turned against the surface around them: inverted by a pose.

    A face is folded when its normal points against the sum of the
    area-weighted normals of its three vertices.
    """
    around = vertex_normals(vertices, faces)[faces].sum(axis=1)
    facing = np.einsum("ij,ij->i", _face_cross(vertices, faces), around)
    return np.asarray(facing <= 0.0)


def area_ratio(rest: Array, posed: Array, faces: Faces) -> Array:
    """Area of each face of ``posed`` over its area in ``rest``.

    Precondition: both surfaces hold the same vertices in the same order.
    """
    if rest.shape != posed.shape:
        raise ValueError("rest and posed must hold the same vertices")
    before = np.linalg.norm(_face_cross(rest, faces), axis=1)
    after = np.linalg.norm(_face_cross(posed, faces), axis=1)
    return np.asarray(after / np.maximum(before, 1e-18))


def inward_thickness(vertices: Array, faces: Faces, ids: NDArray[np.int64]) -> Array:
    """Depth of the body under each vertex of ``ids``: how far it is along the
    inward vertex normal to the surface on the other side.

    A limb wrung or folded by a pose is thinner there than at rest. Infinite
    where the normal meets no face. Raises ``ValueError`` for an unknown vertex.
    """
    if len(ids) and not 0 <= int(np.min(ids)) <= int(np.max(ids)) < len(vertices):
        raise ValueError("ids must index vertices")
    inward = -vertex_normals(vertices, faces)[ids]
    corner = vertices[faces[:, 0]]
    first, second = (vertices[faces[:, k]] - corner for k in (1, 2))
    depth = np.full(len(ids), np.inf)
    for row, (start, ray) in enumerate(zip(vertices[ids], inward, strict=True)):
        across = np.cross(ray, second)
        scale = np.einsum("ij,ij->i", first, across)
        scale = np.where(np.abs(scale) > 1e-18, scale, np.inf)
        offset = start - corner
        u = np.einsum("ij,ij->i", offset, across) / scale
        around = np.cross(offset, first)
        v = around @ ray / scale
        reach = np.einsum("ij,ij->i", second, around) / scale
        hit = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (reach > 1e-6)
        if hit.any():
            depth[row] = reach[hit].min()
    return depth


def surface_height(points: Array, vertices: Array, faces: Faces) -> Array:
    """Signed height of ``points`` over a surface, at its nearest sample.

    The surface is sampled at its vertices, edge midpoints and face centres;
    the height is measured along the sample's normal, positive outside. Raises
    ``ValueError`` for points that are not ``(N, 3)``.
    """
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must be (N, 3)")
    normals = vertex_normals(vertices, faces)
    picks = [faces[:, [k]] for k in range(3)] + [faces[:, [0, 1]], faces[:, [1, 2]]]
    picks += [faces[:, [2, 0]], faces]
    where = np.vstack([vertices[pick].mean(axis=1) for pick in picks])
    facing = np.vstack([normals[pick].mean(axis=1) for pick in picks])
    facing /= np.maximum(np.linalg.norm(facing, axis=1, keepdims=True), 1e-12)
    nearest = cKDTree(where).query(points)[1]
    return np.asarray(np.einsum("ij,ij->i", points - where[nearest], facing[nearest]))


def boundary_edges(faces: Faces) -> Faces:
    """Directed edges ``(E, 2)`` that belong to one face only."""
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, inverse, count = np.unique(
        np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    return edges[count[inverse.ravel()] == 1]


@dataclass(frozen=True)
class Loop:
    """One chain of a mesh's open edges, walked from one end to the other.

    ``vertices`` holds the walk and ``edges`` the steps between them, so a closed
    chain has one edge per vertex. Each edge keeps the winding the mesh gave it,
    which need not be the direction walked. ``closed`` says the chain is a ring
    one can weld along: it comes back to where it started with exactly two open
    edges at every vertex of it. ``branching`` says some vertex carries more than
    two, which no ring can be walked through; ``height_m``, ``length_m`` and
    ``shortest_m`` then describe that same walk.
    """

    vertices: NDArray[np.int64]
    edges: Faces
    closed: bool
    branching: bool
    height_m: float
    length_m: float
    shortest_m: float


def _walk(
    points: Array,
    ends: dict[int, list[int]],
    winding: dict[frozenset[int], tuple[int, int]],
    pool: set[int],
) -> Loop:
    """One chain of ``pool``'s open edges, started at a free end if it has one."""
    degree = {where: len(ends[where]) for where in pool}
    free = sorted(where for where, links in degree.items() if links == 1)
    branch = [where for where, links in degree.items() if links > 2]
    ahead = back = free[0] if free else min(pool)
    chain: list[int] = [ahead]
    steps: list[tuple[int, int]] = []
    seen = {ahead}
    turned_back = False
    while True:
        onward = [
            where
            for where in sorted(ends[ahead])
            if where != back and (where not in seen or where == chain[0])
        ]
        if not onward:
            break
        steps.append(winding[frozenset((ahead, onward[0]))])
        back, ahead = ahead, onward[0]
        if ahead == chain[0]:
            turned_back = True
            break
        seen.add(ahead)
        chain.append(ahead)
    edges = np.asarray(steps, np.int64).reshape(-1, 2)
    span = (
        np.linalg.norm(points[edges[:, 1]] - points[edges[:, 0]], axis=1)
        if len(edges)
        else np.zeros(0)
    )
    return Loop(
        vertices=np.asarray(chain, np.int64),
        edges=edges,
        closed=turned_back and not branch,
        branching=bool(branch),
        height_m=float(points[sorted(pool), 2].max()),
        length_m=float(span.sum()),
        shortest_m=float(span.min()) if len(span) else 0.0,
    )


def open_loops(points: Array, faces: Faces) -> tuple[Loop, ...]:
    """Every chain of the mesh's open edges, split by edge connectivity, tall first.

    The walk follows shared edges rather than any surface parameter, so a cut
    ring and the ring it must meet can be matched step for step instead of by
    angle; each chain keeps the mesh's own winding, so a face built along it
    turns the same way as the surface it closes. Free ends and branchings are
    reported, not silently closed along, so a plane that crosses an arm or lands
    on a shared edge cannot pass for one neck. Raises ``ValueError`` for points
    that are not ``(N, 3)``.
    """
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must be (N, 3)")
    ends: dict[int, list[int]] = {}
    winding: dict[frozenset[int], tuple[int, int]] = {}
    for first, second in boundary_edges(faces).tolist():
        first, second = int(first), int(second)
        ends.setdefault(first, []).append(second)
        ends.setdefault(second, []).append(first)
        winding[frozenset((first, second))] = (first, second)
    left, rings = set(ends), []
    while left:
        pool, stack = set(), [min(left)]
        while stack:
            where = stack.pop()
            if where in pool:
                continue
            pool.add(where)
            stack.extend(ends[where])
        left -= pool
        rings.append(_walk(points, ends, winding, pool))
    return tuple(sorted(rings, key=lambda ring: -ring.height_m))


def relax(points: Array, faces: Faces, fixed: NDArray[np.bool_], step: float) -> Array:
    """One Laplacian pass: free vertices move ``step`` of the way to their ring mean."""
    edges = np.unique(
        np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1),
        axis=0,
    )
    total, count = np.zeros_like(points), np.zeros(len(points))
    for near, far in ((0, 1), (1, 0)):
        np.add.at(total, edges[:, near], points[edges[:, far]])
        np.add.at(count, edges[:, near], 1.0)
    free = (count > 0) & ~fixed
    out = points.copy()
    out[free] += step * (total[free] / count[free, None] - points[free])
    return out


@dataclass(frozen=True)
class Clip:
    """The kept part of a cut mesh, and the input edge each new row came from.

    ``rows`` and ``faces`` are what :func:`clip_mesh` returns. ``edge`` and
    ``share`` label its created rows: ``row`` is the row of the ``k``-th created
    vertex, lying on input edge ``edge[k]`` at ``share[k]`` of its far end, so
    that row's weights or texture can be read off *that* edge instead of being
    guessed from nearby vertices. ``kept`` gives the row of every input vertex
    that survived, ``-1`` for one the cut removed.
    """

    rows: Array
    faces: Faces
    edge: Faces
    share: Array
    row: NDArray[np.int64]
    kept: NDArray[np.int64]


def cut_mesh(columns: Array, faces: Faces, level: Array) -> Clip:
    """The part of a mesh where ``level > 0``, cut on ``level == 0``, with labels.

    ``columns`` holds per-vertex rows (positions, weights, fields); rows of the
    new vertices on the cut are interpolated, and :class:`Clip` says which input
    edge each came from. Raises ``ValueError`` when the sizes disagree or nothing
    is kept.
    """
    if len(columns) != len(level) or columns.ndim != 2:
        raise ValueError("columns must be (vertices, k) and match level")
    inside = level > 0.0
    count = inside[faces].sum(axis=1)
    made: dict[tuple[int, int], int] = {}
    from_edge: list[tuple[int, int]] = []
    at_share: list[float] = []
    rows: list[Array] = []

    def cut(i: int, j: int) -> int:
        key = i, j = (min(i, j), max(i, j))  # one order: the same row from either side
        if key not in made:
            share = level[i] / (level[i] - level[j])
            made[key] = len(columns) + len(made)
            from_edge.append(key)
            at_share.append(float(share))
            rows.append((1.0 - share) * columns[i] + share * columns[j])
        return made[key]

    extra: list[list[int]] = []
    for face in faces[(count == 1) | (count == 2)]:
        lone = inside[face].sum() == 1
        turn = int(np.argmax(inside[face] if lone else ~inside[face]))
        a, b, c = (int(v) for v in np.roll(face, -turn))
        if lone:
            extra.append([a, cut(a, b), cut(a, c)])
        else:
            extra += [[cut(b, a), b, c], [cut(b, a), c, cut(c, a)]]
    kept = np.vstack([faces[count == 3], np.asarray(extra, np.int64).reshape(-1, 3)])
    if not len(kept):
        raise ValueError("the level set keeps no face")
    ids, inverse = np.unique(kept, return_inverse=True)
    here = np.flatnonzero(ids < len(columns))
    survivors = np.full(len(columns), -1, dtype=np.int64)
    survivors[ids[here]] = here  # ids ascend, so the position is the row
    return Clip(
        rows=np.vstack([columns, *rows])[ids],
        faces=inverse.reshape(-1, 3),
        edge=np.asarray(from_edge, np.int64).reshape(-1, 2),
        share=np.asarray(at_share, dtype=float),
        # created ids are the largest, so they keep their creation order
        row=np.flatnonzero(ids >= len(columns)),
        kept=survivors,
    )


def clip_mesh(columns: Array, faces: Faces, level: Array) -> tuple[Array, Faces]:
    """The part of a mesh where ``level > 0``, cut exactly on ``level == 0``.

    ``columns`` holds per-vertex rows (positions, weights, fields); rows of the
    new vertices on the cut are interpolated. Raises ``ValueError`` when the
    sizes disagree or nothing is kept. :func:`cut_mesh` is this cut keeping
    where each new row came from.
    """
    clip = cut_mesh(columns, faces, level)
    return clip.rows, clip.faces


def split_mesh(columns: Array, faces: Faces, level: Array) -> tuple[Array, Faces]:
    """The whole mesh with the line ``level == 0`` made edges of its own.

    Both sides of :func:`clip_mesh` on that line, joined in the vertices they
    share on it, so the surface is unchanged and stays one sheet. The rows on
    the line are those ``clip_mesh`` makes for the same ``level``: a layer cut
    there meets this mesh in common vertices and edges, at any pose. Raises
    ``ValueError`` when the sizes disagree or the line leaves one side empty.
    """
    above, upper = clip_mesh(columns, faces, level)
    below, lower = clip_mesh(columns, faces, -np.asarray(level, dtype=float))
    apart, twin = cKDTree(above).query(below)
    ids = np.where(np.asarray(apart) == 0.0, twin, len(above) + np.arange(len(below)))
    joined = np.vstack([upper, ids[lower]])
    kept, inverse = np.unique(joined, return_inverse=True)
    return np.vstack([above, below])[kept], inverse.reshape(-1, 3)
