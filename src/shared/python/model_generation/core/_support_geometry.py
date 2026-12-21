"""Input contracts and 2D support geometry for :mod:`physics_validation`.

Pure, stateless helpers extracted from ``PhysicsValidator`` (PR #16945) so the
validator stays under the monolith threshold. ``PhysicsValidator`` re-exposes
each one under its historical private name, so behaviour and call sites are
unchanged:

- finite-number / finite-vector / support-point input contracts (fail closed
  with ``ValueError`` on bool, non-numeric or non-finite input);
- convex-hull support polygons, ray-cast containment and overflow-safe
  point-to-edge distance;
- stability against a degenerate (point/segment) support set (FC-020).
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

# Slack for "COM lies on a degenerate support": relative part scales with
# the support extent / COM distance (translation-invariant — never the COM
# norm, i.e. distance from the world origin); the atol floor (metres) covers
# the zero-extent single-point case where no relative scale exists.
_DEGENERATE_SUPPORT_RTOL = 1e-12
_DEGENERATE_SUPPORT_ATOL_M = 1e-9


def require_finite_number(value: object, name: str) -> float:
    """Return *value* as a float, rejecting bool/non-numeric/non-finite."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be a finite number") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return 0.0 if number == 0.0 else number


def require_finite_vector(
    values: object, name: str, size: int | None = None
) -> np.ndarray:
    """Return *values* as a 1-D float array of finite numbers only."""
    if isinstance(values, np.ndarray):
        if values.dtype.kind not in "fiu":
            raise ValueError(f"{name} must be a finite number vector")
        items: list[object] = list(values.ravel())
    elif isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise ValueError(f"{name} must be a finite number vector")
    else:
        items = list(values)
    if size is not None and len(items) != size:
        raise ValueError(f"{name} must have {size} finite components")
    return np.array([require_finite_number(item, name) for item in items], dtype=float)


def require_support_points(support_points: object) -> np.ndarray:
    """Return support points as an (n, 2) float array, or empty (0, 2)."""
    if support_points is None:
        return np.empty((0, 2))
    if isinstance(support_points, np.ndarray):
        if support_points.dtype.kind not in "fiu":
            raise ValueError("support points must be finite")
        rows: list[object] = list(support_points)
    elif isinstance(support_points, (str, bytes)) or not isinstance(
        support_points, Iterable
    ):
        raise ValueError("support points must be finite")
    else:
        rows = list(support_points)
    if not rows:
        return np.empty((0, 2))
    return np.array(
        [require_finite_vector(row, "support point", size=2) for row in rows],
        dtype=float,
    )


def _require_polygon_vertices(polygon: object) -> list[tuple[float, float]]:
    """Return polygon vertices as finite (x, y) pairs, failing closed."""
    if (
        polygon is None
        or isinstance(polygon, (str, bytes))
        or not isinstance(polygon, Iterable)
    ):
        raise ValueError("polygon must be a finite number vector")
    vertices: list[tuple[float, float]] = []
    for vertex in polygon:
        arr = require_finite_vector(vertex, "polygon vertex", size=2)
        vertices.append((float(arr[0]), float(arr[1])))
    return vertices


def hull_polygon(
    points: np.ndarray,
) -> list[tuple[float, float]] | None:
    """Convex hull of *points*, or None when they span no area.

    Fewer than three distinct points, collinear points, and a missing
    SciPy all return None so the caller degrades to segment/point
    geometry instead of guessing stability.
    """
    distinct = np.unique(points, axis=0)
    if len(distinct) < 3:
        return None
    centered = distinct - distinct[0]
    singular = np.linalg.svd(centered, compute_uv=False)
    if singular[0] == 0 or singular[1] <= 1e-12 * singular[0]:
        return None
    try:
        from scipy.spatial import ConvexHull, QhullError
    except ImportError:
        return None
    try:
        hull = ConvexHull(distinct)
    except QhullError:
        return None
    return [tuple(distinct[i].tolist()) for i in hull.vertices]


def degenerate_stability(com_xy: np.ndarray, points: np.ndarray) -> tuple[bool, float]:
    """Stability against a point/segment support set (FC-020).

    The support set is one point, or the segment between the two
    farthest-apart support points (the whole set when collinear).
    Stable only when the COM projection lies on it; the margin is
    zero there and the negative distance to it elsewhere.
    """
    com_xy_arr = require_finite_vector(com_xy, "com_xy", size=2)
    validated_points = require_support_points(points)
    if len(validated_points) == 0:
        return False, float("-inf")
    distinct = np.unique(validated_points, axis=0)
    # Scale coordinates by their largest magnitude so dot/norm on
    # 1e200-scale supports cannot overflow; the decision is made in
    # scaled units and only the reported margin is rescaled. Inputs are
    # finite by now, so Python max() cannot absorb a NaN into the scale.
    coord_scale = float(np.max(np.abs(distinct))) if distinct.size else 0.0
    coord_scale = max(coord_scale, float(np.max(np.abs(com_xy_arr))))
    if coord_scale == 0.0:
        return True, 0.0
    if not math.isfinite(coord_scale):
        return False, float("-inf")
    scaled_points = distinct / coord_scale
    scaled_com = com_xy_arr / coord_scale
    if len(scaled_points) == 1:
        segment = [tuple(scaled_points[0].tolist())]
    else:
        pairs = [
            (math.hypot(float(a[0] - b[0]), float(a[1] - b[1])), a, b)
            for i, a in enumerate(scaled_points)
            for b in scaled_points[i + 1 :]
        ]
        _, first, second = max(pairs, key=lambda pair: pair[0])
        segment = [tuple(first.tolist()), tuple(second.tolist())]
    scaled_distance = float(distance_to_polygon_edge(scaled_com, segment))
    if not math.isfinite(scaled_distance):
        return False, float("-inf")
    scaled_segment_length = (
        math.hypot(segment[0][0] - segment[1][0], segment[0][1] - segment[1][1])
        if len(segment) == 2
        else 0.0
    )
    scaled_scale = max(scaled_segment_length, scaled_distance)
    scaled_slack = (
        _DEGENERATE_SUPPORT_ATOL_M / coord_scale
        + _DEGENERATE_SUPPORT_RTOL * scaled_scale
    )
    if scaled_distance <= scaled_slack:
        return True, 0.0
    return False, -(scaled_distance * coord_scale)


def point_in_polygon(
    point: np.ndarray,
    polygon: list[tuple[float, float]],
) -> bool:
    """Check if a 2D point is inside a polygon using ray casting."""
    if point is None:
        raise ValueError("point must be provided")
    point_arr = require_finite_vector(point, "point", size=2)
    vertices = _require_polygon_vertices(polygon)
    if len(vertices) < 3:
        return False
    # Scale by the largest magnitude first so the ray-cast products
    # cannot overflow on 1e200-scale coordinates (scale-invariant).
    # Validated finite inputs keep Python max() from absorbing a NaN.
    raw = [(float(point_arr[0]), float(point_arr[1]))] + vertices
    scale = max(max(abs(v) for v in pair) for pair in raw)
    if scale == 0.0 or not math.isfinite(scale):
        return False
    x, y = float(point_arr[0]) / scale, float(point_arr[1]) / scale
    scaled = [(px / scale, py / scale) for px, py in vertices]
    n = len(scaled)
    inside = False

    j = n - 1
    for i in range(n):
        xi, yi = scaled[i]
        xj, yj = scaled[j]

        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i

    return inside


def distance_to_polygon_edge(
    point: np.ndarray,
    polygon: list[tuple[float, float]],
) -> float:
    """Compute minimum distance from point to polygon edge."""
    if point is None:
        raise ValueError("point must be provided")
    point_arr = require_finite_vector(point, "point", size=2)
    poly = _require_polygon_vertices(polygon)
    if not poly:
        return float("inf")
    # Scale by the largest magnitude first so dot products cannot
    # overflow on 1e200-scale coordinates; rescale only the result.
    # Validated finite inputs keep Python max()/min() from absorbing a NaN.
    pt = (float(point_arr[0]), float(point_arr[1]))
    scale = max(max(abs(v) for v in pt), *(max(abs(v) for v in pair) for pair in poly))
    if scale == 0.0:
        return 0.0
    if not math.isfinite(scale):
        return float("inf")
    pt = (pt[0] / scale, pt[1] / scale)
    poly = [(px / scale, py / scale) for px, py in poly]
    min_dist = float("inf")
    n = len(poly)

    for i in range(n):
        p1 = poly[i]
        p2 = poly[(i + 1) % n]

        # Distance to line segment (scaled units, overflow-safe)
        vx, vy = p2[0] - p1[0], p2[1] - p1[1]
        wx, wy = pt[0] - p1[0], pt[1] - p1[1]
        c1 = wx * vx + wy * vy
        c2 = vx * vx + vy * vy

        if c2 == 0 or c1 <= 0:
            dist = math.hypot(pt[0] - p1[0], pt[1] - p1[1])
        elif c2 <= c1:
            dist = math.hypot(pt[0] - p2[0], pt[1] - p2[1])
        else:
            b = c1 / c2
            pb = (p1[0] + b * vx, p1[1] + b * vy)
            dist = math.hypot(pt[0] - pb[0], pt[1] - pb[1])

        min_dist = float(min(min_dist, float(dist)))

    return float(min_dist * scale)


__all__ = [
    "degenerate_stability",
    "distance_to_polygon_edge",
    "hull_polygon",
    "point_in_polygon",
    "require_finite_number",
    "require_finite_vector",
    "require_support_points",
]
