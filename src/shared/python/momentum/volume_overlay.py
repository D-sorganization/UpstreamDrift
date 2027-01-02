"""Geometry for segment volume overlays (UD #18524).

Shapes are returned as surface point clouds in world metres (z up, target -y).
All the shapes are convex, so a projected outline is its 2D convex hull.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull

# (screen right, screen up, towards the camera) in world axes.
_VIEWS = {
    "face_on": ((0, -1, 0), (0, 0, 1), (-1, 0, 0)),
    "down_the_line": ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
}


def equivalent_ellipsoid(mass: float, inertia) -> tuple[np.ndarray, np.ndarray]:
    """Return the uniform solid ellipsoid with this mass and central tensor.

    Args:
        mass: Segment mass in kg, positive.
        inertia: Symmetric 3x3 tensor about the centre of mass, kg m^2.

    Returns:
        Semi-axes in metres and a 3x3 matrix whose columns are their directions.

    Raises:
        ValueError: If no physical body has this mass and tensor.
    """
    tensor = np.asarray(inertia, dtype=float)
    if tensor.shape != (3, 3) or not mass > 0:
        raise ValueError("need a positive mass and a 3x3 inertia tensor")
    if not np.allclose(tensor, tensor.T, rtol=1e-6, atol=1e-12):
        raise ValueError("inertia tensor must be symmetric")
    moments, axes = np.linalg.eigh(tensor)
    squared = 5.0 / (2.0 * mass) * (moments.sum() - 2.0 * moments)
    if moments.min() <= 0 or squared.min() <= 0:
        raise ValueError("moments must be positive and obey triangle inequalities")
    return np.sqrt(squared), axes


def ellipsoid_points(centre, axes, semi, n: int = 48) -> np.ndarray:
    """Sample the surface of an ellipsoid (``axes`` columns are its directions).

    Raises:
        ValueError: If a semi-axis is not positive.
    """
    semi = np.asarray(semi, dtype=float)
    if semi.shape != (3,) or semi.min() <= 0:
        raise ValueError("semi-axes must be three positive lengths")
    lat = np.linspace(-np.pi / 2, np.pi / 2, n // 2 + 1)
    lon = np.linspace(0, 2 * np.pi, n, endpoint=False)
    lat, lon = np.meshgrid(lat, lon)
    unit = np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1
    ).reshape(-1, 3)
    return np.asarray(centre, float) + (unit * semi) @ np.asarray(axes, float).T


def tapered_solid_points(
    start, end, lateral, start_section, end_section, n: int = 48, rings: int = 9
) -> np.ndarray:
    """Sample a solid with elliptic sections between two end centres.

    A diameter pair that changes together interpolates in squared diameters;
    when one diameter is fixed the other varies linearly.

    Args:
        start: Proximal section centre, metres.
        end: Distal section centre, metres.
        lateral: Direction of the section width; not parallel to the long axis.
        start_section: Proximal (full width, full depth), metres, positive.
        end_section: Distal (full width, full depth), metres, positive.
        n: Points per section.
        rings: Number of sections sampled along the axis.

    Returns:
        Surface points, shape (rings * n, 3).

    Raises:
        ValueError: If the length, lateral direction or a section is invalid.
    """
    start, end = np.asarray(start, float), np.asarray(end, float)
    long_axis = end - start
    length = np.linalg.norm(long_axis)
    if length <= 0:
        raise ValueError("solid needs a positive length")
    long_axis = long_axis / length
    width_axis = np.asarray(lateral, float)
    width_axis = width_axis - long_axis * (width_axis @ long_axis)
    norm = np.linalg.norm(width_axis)
    if norm < 1e-9:
        raise ValueError("lateral direction must not be parallel to the long axis")
    width_axis = width_axis / norm
    depth_axis = np.cross(long_axis, width_axis)
    first, last = np.asarray(start_section, float), np.asarray(end_section, float)
    if first.shape != (2,) or last.shape != (2,) or min(first.min(), last.min()) <= 0:
        raise ValueError("sections need a positive full width and depth")
    t = np.linspace(0, 1, rings)[:, None]
    if np.isclose(first, last).any():
        diameters = first + t * (last - first)
    else:
        diameters = np.sqrt(first**2 + t * (last**2 - first**2))
    angle = np.linspace(0, 2 * np.pi, n, endpoint=False)
    centres = start + t * (end - start)
    return np.vstack(
        [
            centre
            + np.outer(np.cos(angle) * width / 2, width_axis)
            + np.outer(np.sin(angle) * depth / 2, depth_axis)
            for centre, (width, depth) in zip(centres, diameters, strict=True)
        ]
    )


def place_segments(
    segments, joints, hand_centres, head_centre, ankle_station: float
) -> list[dict]:
    """Pose a corrected segment set on the model's joint centres.

    Args:
        segments: Name to ``{"volume": {"mass_kg", "dimensions_m"}}``, where the
            dimensions are length, proximal width and depth, distal width and depth.
        joints: Joint name to world position, metres.
        hand_centres: ``"l"``/``"r"`` to a point giving each hand's direction.
        head_centre: Point giving the head's direction from the neck.
        ankle_station: Distance of the ankle from the heel along the foot, metres.

    Returns:
        One ``{"name", "mass", "points", "size_mm"}`` per segment.

    Raises:
        ValueError: If a required segment is missing or a dimension is invalid.
    """
    sides = ("upper_arm", "forearm", "hand", "thigh", "shank", "foot")
    required = ["pelvis", "lumbar", "thorax", "head"]
    required += [f"{side}_{name}" for side in "lr" for name in sides]
    missing = sorted(set(required) - set(segments))
    if missing:
        raise ValueError(f"segment set is missing {missing}")

    def point(name):
        return np.asarray(joints[name], float)

    def unit(vector):
        return vector / np.linalg.norm(vector)

    def length(name):
        return segments[name]["volume"]["dimensions_m"][0]

    def solid(name, start, direction, lateral, reverse=False):
        volume = segments[name]["volume"]
        size, w0, d0, w1, d1 = volume["dimensions_m"]
        near, far = start, start + size * unit(direction)
        if reverse:  # the segment's own origin is its far (upper) end
            near, far = far, near
        return {
            "name": name,
            "mass": float(volume["mass_kg"]),
            "points": tapered_solid_points(near, far, lateral, (w0, d0), (w1, d1)),
            "size_mm": [round(1000 * v) for v in (size, max(w0, w1), max(d0, d1))],
        }

    hips = (point("l_hip") + point("r_hip")) / 2
    across = point("r_hip") - point("l_hip")
    shoulders = point("r_shoulder") - point("l_shoulder")
    placed, base = [], hips
    for name, direction, lateral in (
        ("pelvis", point("lumbar") - hips, across),
        ("lumbar", point("thoracic") - point("lumbar"), across),
        ("thorax", point("neck") - point("thoracic"), shoulders),
        ("head", np.asarray(head_centre, float) - point("neck"), shoulders),
    ):
        placed.append(solid(name, base, direction, lateral, reverse=True))
        base = base + length(name) * unit(direction)
    for s in "lr":
        for name, first, second in (
            ("upper_arm", "shoulder", "elbow"),
            ("forearm", "elbow", "wrist"),
            ("thigh", "hip", "knee"),
            ("shank", "knee", "ankle"),
        ):
            start = point(f"{s}_{first}")
            axis = point(f"{s}_{second}") - start
            placed.append(solid(f"{s}_{name}", start, axis, across))
        wrist = point(f"{s}_wrist")
        hand_axis = np.asarray(hand_centres[s], float) - wrist
        placed.append(solid(f"{s}_hand", wrist, hand_axis, across))
        toe = point(f"{s}_mtp")
        forward = unit((toe - point(f"{s}_subtalar")) * (1, 1, 0))
        ankle = point(f"{s}_ankle")
        heel = np.array([ankle[0], ankle[1], toe[2]]) - ankle_station * forward
        placed.append(solid(f"{s}_foot", heel, forward, np.cross((0, 0, 1), forward)))
    return placed


def project(points, view: str) -> tuple[np.ndarray, np.ndarray]:
    """Orthographic projection to (screen xy, depth towards the camera).

    Raises:
        ValueError: If ``view`` is not ``face_on`` or ``down_the_line``.
    """
    if view not in _VIEWS:
        raise ValueError(f"unknown view {view!r}; expected one of {sorted(_VIEWS)}")
    right, up, depth = (np.asarray(v, float) for v in _VIEWS[view])
    pts = np.asarray(points, float)
    return np.stack([pts @ right, pts @ up], axis=-1), pts @ depth


def outline(points, view: str) -> tuple[np.ndarray, float]:
    """Return the projected convex outline of a shape and its mean depth."""
    screen, depth = project(points, view)
    return screen[ConvexHull(screen).vertices], float(depth.mean())
