"""Draw the shirt taut over the posed chest (#18408).

Blend skinning pulls the chest of the shirt into pointed mounds when the arms
come forward or up. This is a drawing pass on posed frames: the chest front is
relaxed toward its neighbours, and what lies under or on the shirt follows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

Array = NDArray[np.float64]

# Chest region of the shirt in its rest pose: fractions of its height, metres.
HEIGHT_BAND = (0.30, 0.92)
HALF_WIDTH_M = 0.155  # inside the armpits, which must not be pulled in
EDGE = 0.10


def chest_weight(rest: Array) -> Array:
    """1 on the chest front of the rest-pose shirt (x ahead, y lateral, z up), 0 off it."""
    points = np.asarray(rest, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1:] != (3,)
        or not len(points)
        or not np.isfinite(points).all()
    ):
        raise ValueError("rest must be a finite non-empty (n, 3) array")
    low, high = points[:, 2].min(), points[:, 2].max()
    if not high > low:
        raise ValueError("rest shirt has no height")
    height = (points[:, 2] - low) / (high - low)
    weight = np.clip((height - HEIGHT_BAND[0]) / EDGE, 0.0, 1.0)
    weight *= np.clip((HEIGHT_BAND[1] - height) / EDGE, 0.0, 1.0)
    weight *= np.clip((HALF_WIDTH_M - np.abs(points[:, 1])) / 0.04, 0.0, 1.0)
    ahead = points[:, 0] - 0.5 * (points[:, 0].min() + points[:, 0].max())
    return weight * np.clip(ahead / 0.03 + 0.5, 0.0, 1.0)


def drape(vertices: Array, faces: Array, weight: Array, passes: int = 400) -> Array:
    """Relax weighted vertices toward their neighbours; weight 0 never moves.

    Coincident seam vertices are welded so a seam cannot open.
    """
    points = np.asarray(vertices, dtype=float)
    triangles = np.asarray(faces, dtype=int)
    if weight.shape != (len(points),) or passes < 0:
        raise ValueError("need one weight per vertex and passes >= 0")
    _, first, weld = np.unique(
        np.round(points, 5), axis=0, return_index=True, return_inverse=True
    )
    weld = weld.ravel()
    welded = weld[triangles]
    edges = np.concatenate([welded[:, [0, 1]], welded[:, [1, 2]], welded[:, [2, 0]]])
    edges = np.concatenate([edges, edges[:, ::-1]])
    n = len(first)
    graph = coo_matrix(
        (np.ones(len(edges)), (edges[:, 0], edges[:, 1])), (n, n)
    ).tocsr()
    graph.data[:] = 1.0
    degree = np.maximum(np.asarray(graph.sum(axis=1)).ravel(), 1.0)[:, None]
    share = 0.8 * weight[first][:, None]
    out = points[first].copy()
    for _ in range(passes):
        out += share * (graph @ out / degree - out)
    result = points.copy()
    moved = weight > 0.0
    result[moved] = out[weld][moved]
    return result


def carry(points: Array, before: Array, after: Array, reach: float = 0.03) -> Array:
    """Move ``points`` with the nearest cloth vertex, fading out over ``reach``."""
    if before.shape != after.shape or not reach > 0.0:
        raise ValueError("before and after must match and reach be positive")
    distance, nearest = cKDTree(before).query(points)
    share = np.clip(2.0 - 2.0 * distance / reach, 0.0, 1.0)[:, None]
    return points + share * (after - before)[nearest]


def _frame(cloth: Array, triangles: NDArray[np.int_]) -> tuple[Array, Array]:
    corners = cloth[triangles]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.maximum(np.linalg.norm(normal, axis=1), 1e-12)[:, None]
    unit = np.asarray(normal / length, dtype=float)
    return corners, unit


def ride(points: Array, faces: Array, before: Array, after: Array) -> Array:
    """Keep trim sewn on: same place in its nearest cloth triangle, same height above."""
    triangles = np.asarray(faces, dtype=int)
    if before.shape != after.shape or not len(triangles):
        raise ValueError("before and after must match and faces must not be empty")
    _, nearest = cKDTree(before[triangles].mean(axis=1)).query(points)
    corners, normal = _frame(before, triangles[nearest])
    u, v = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    w = points - corners[:, 0]
    uu, uv, vv = (u * u).sum(1), (u * v).sum(1), (v * v).sum(1)
    wu, wv = (w * u).sum(1), (w * v).sum(1)
    det = np.maximum(uu * vv - uv * uv, 1e-18)
    b = np.clip((vv * wu - uv * wv) / det, -0.5, 1.5)
    c = np.clip((uu * wv - uv * wu) / det, -0.5, 1.5)
    weights = np.stack([1.0 - b - c, b, c], axis=1)[:, :, None]
    offset = points - (weights * corners).sum(1)
    height = (offset * normal).sum(1)
    turned, up = _frame(after, triangles[nearest])
    return (weights * turned).sum(1) + offset + height[:, None] * (up - normal)


TRIM = ("placket", "buttons", "crest", "crest_mark")


def drape_frames(
    skins: Sequence[Mapping[str, Any]],
    frames: Array,
    rest_shirt: Array,
    *,
    rest_skin: Array | None = None,
) -> float:
    """Drape every posed frame in place and return the largest move, metres.

    ``skins`` are the render export records (name, va, vn, faces); ``frames`` is
    (frames, vertices, 3). Rest arrays share the model bind frame and vertex
    ordering. Skin requires ``rest_skin``: only vertices within 30 mm of the
    bind chest may follow cloth. A posed forearm near the chest must not follow.
    """
    by_name = {s["name"]: s for s in skins}
    shirt = by_name["body_skin_shirt"]
    start, end = shirt["va"], shirt["va"] + shirt["vn"]
    weight = chest_weight(rest_shirt)
    if len(weight) != shirt["vn"]:
        raise ValueError("rest shirt does not match the exported shirt")
    faces = np.asarray(shirt["faces"])
    skin = by_name.get("body_skin_skin")
    eligible = None
    if skin is not None:
        if (
            rest_skin is None
            or rest_skin.shape != (skin["vn"], 3)
            or not np.isfinite(rest_skin).all()
        ):
            raise ValueError("rest_skin must match the exported skin and be finite")
        distance, nearest = cKDTree(rest_shirt).query(rest_skin)
        eligible = (distance < 0.03) & (weight[nearest] > 0)
    largest = 0.0
    for frame in frames:
        before = np.array(frame[start:end], dtype=float)
        after = drape(before, faces, weight)
        frame[start:end] = after
        for name in ("skin", *TRIM):
            record = by_name.get(f"body_skin_{name}")
            if record is None:
                continue
            part = slice(record["va"], record["va"] + record["vn"])
            points = np.array(frame[part], dtype=float)
            if name == "skin":
                points[eligible] = carry(points[eligible], before, after)
                frame[part] = points
            else:
                frame[part] = ride(points, faces, before, after)
        largest = max(largest, float(np.linalg.norm(after - before, axis=1).max()))
    return largest
