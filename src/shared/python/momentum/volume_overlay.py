"""Geometry for segment volume overlays (UD #18524).

Shapes are returned as surface point clouds in world metres (z up, target -y).
All the shapes are convex, so a projected outline is its 2D convex hull.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import numpy.typing as npt
from scipy.spatial import ConvexHull

from src.shared.python.core.contracts import check_finite, check_positive

# (screen right, screen up, towards the camera) in world axes.
_VIEWS = {
    "face_on": ((0, -1, 0), (0, 0, 1), (-1, 0, 0)),
    "down_the_line": ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
}


def _array(
    value: npt.ArrayLike, shape: tuple[int, ...], name: str, *, positive: bool = False
) -> np.ndarray:
    """Validate shape and finiteness before geometry arithmetic."""
    array = np.asarray(value, dtype=float)
    if (
        array.shape != shape
        or not check_finite(array)
        or (positive and not check_positive(array))
    ):
        constraint = "finite and positive" if positive else "finite"
        raise ValueError(f"{name} must be {constraint} with shape {shape}")
    return array


def _unit(vector: npt.ArrayLike) -> np.ndarray:
    """Return a finite unit direction; reject zero or non-finite vectors."""
    vector = _array(vector, (3,), "direction")
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("direction must be finite and nonzero")
    return vector / norm


def equivalent_ellipsoid(
    mass: float, inertia: npt.ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    """Return the uniform solid ellipsoid with this mass and central tensor.

    Args:
        mass: Segment mass in kg, positive.
        inertia: Symmetric 3x3 tensor about the centre of mass, kg m^2.

    Returns:
        Semi-axes in metres and a 3x3 matrix whose columns are their directions.

    Raises:
        ValueError: If no physical body has this mass and tensor.
    """
    tensor = _array(inertia, (3, 3), "inertia tensor")
    _array(mass, (), "mass", positive=True)
    if not np.allclose(tensor, tensor.T, rtol=1e-6, atol=1e-12):
        raise ValueError("inertia tensor must be symmetric")
    moments, axes = np.linalg.eigh(tensor)
    squared = 5.0 / (2.0 * mass) * (moments.sum() - 2.0 * moments)
    if moments.min() <= 0 or squared.min() <= 0:
        raise ValueError("moments must be positive and obey triangle inequalities")
    return np.sqrt(squared), axes


def ellipsoid_points(
    centre: npt.ArrayLike, axes: npt.ArrayLike, semi: npt.ArrayLike, n: int = 48
) -> np.ndarray:
    """Sample the surface of an ellipsoid (``axes`` columns are its directions).

    Raises:
        ValueError: If coordinates are non-finite or semi-axes are not positive.
    """
    semi = _array(semi, (3,), "semi-axes", positive=True)
    centre = _array(centre, (3,), "centre")
    axes = _array(axes, (3, 3), "axes")
    lat = np.linspace(-np.pi / 2, np.pi / 2, n // 2 + 1)
    lon = np.linspace(0, 2 * np.pi, n, endpoint=False)
    latitude, longitude = np.meshgrid(lat, lon)
    unit = np.stack(
        [
            np.cos(latitude) * np.cos(longitude),
            np.cos(latitude) * np.sin(longitude),
            np.sin(latitude),
        ],
        axis=-1,
    ).reshape(-1, 3)
    return centre + (unit * semi) @ axes.T


def tapered_solid_points(
    start: npt.ArrayLike,
    end: npt.ArrayLike,
    lateral: npt.ArrayLike,
    start_section: npt.ArrayLike,
    end_section: npt.ArrayLike,
    n: int = 48,
    rings: int = 9,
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
    start = _array(start, (3,), "start")
    end = _array(end, (3,), "end")
    long_axis = end - start
    length = np.linalg.norm(long_axis)
    if not np.isfinite(length) or length <= 0:
        raise ValueError("solid needs a finite positive length")
    long_axis = long_axis / length
    width_axis = _unit(lateral)
    width_axis = width_axis - long_axis * (width_axis @ long_axis)
    norm = np.linalg.norm(width_axis)
    if norm < 1e-9:
        raise ValueError("lateral direction must not be parallel to the long axis")
    width_axis = width_axis / norm
    depth_axis = np.cross(long_axis, width_axis)
    first = _array(start_section, (2,), "start section", positive=True)
    last = _array(end_section, (2,), "end section", positive=True)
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


def _validated_inputs(
    segments: Mapping[str, dict], ankle_station: float | Mapping[str, float]
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Return per-segment dimensions and per-side ankle stations.

    Raises:
        ValueError: If a segment or station is missing or out of range.
    """
    sides = ("upper_arm", "forearm", "hand", "thigh", "shank", "foot")
    required = ["pelvis", "lumbar", "thorax", "head"]
    required += [f"{side}_{name}" for side in "lr" for name in sides]
    missing = sorted(set(required) - set(segments))
    if missing:
        raise ValueError(f"segment set is missing {missing}")
    dimensions = {
        name: _array(
            segments[name]["volume"]["dimensions_m"],
            (5,),
            f"{name} dimensions",
            positive=True,
        )
        for name in required
    }
    stations = {}
    for side in "lr":
        if isinstance(ankle_station, Mapping) and side not in ankle_station:
            raise ValueError(f"missing {side} ankle station")
        station = (
            ankle_station[side] if isinstance(ankle_station, Mapping) else ankle_station
        )
        if not np.isfinite(station) or station < 0:
            raise ValueError("ankle station must be finite and nonnegative")
        stations[side] = station

    return dimensions, stations


def place_segments(
    segments: Mapping[str, dict],
    joints: Mapping[str, npt.ArrayLike],
    hand_centres: Mapping[str, npt.ArrayLike],
    head_centre: npt.ArrayLike,
    ankle_station: float | Mapping[str, float],
) -> list[dict]:
    """Pose a corrected segment set on the model's joint centres.

    Args:
        segments: Name to ``{"volume": {"mass_kg", "dimensions_m"}}``, where the
            dimensions are length, proximal width and depth, distal width and depth.
        joints: Joint name to world position, metres.
        hand_centres: ``"l"``/``"r"`` to a point giving each hand's direction.
        head_centre: Point giving the head's direction from the neck.
        ankle_station: Distance of each ankle from its heel along the foot, metres,
            keyed by ``"l"``/``"r"``. A scalar applies the same station to both feet.

    Returns:
        One ``{"name", "mass", "points", "size_mm"}`` per segment. Parallel
        preferred lateral axes use the least-aligned world axis as a fallback;
        requested length, width and depth are preserved.

    Raises:
        ValueError: If a segment is missing, dimensions are not finite positive
            lengths, coordinates are non-finite, directions are zero, or ankle
            stations are not finite nonnegative distances.
    """
    dimensions, stations = _validated_inputs(segments, ankle_station)

    def point(name: str) -> np.ndarray:
        return _array(joints[name], (3,), f"{name} joint")

    def length(name: str) -> float:
        return float(dimensions[name][0])

    def solid(
        name: str,
        start: np.ndarray,
        direction: npt.ArrayLike,
        lateral: npt.ArrayLike,
        reverse: bool = False,
    ) -> dict:
        volume = segments[name]["volume"]
        size, w0, d0, w1, d1 = dimensions[name]
        long_axis = _unit(direction)
        lateral = _unit(lateral)
        if np.linalg.norm(lateral - long_axis * (lateral @ long_axis)) < 1e-9:
            # The hip axis is only a preference; valid limbs can point along it.
            lateral = np.eye(3)[np.argmin(np.abs(long_axis))]
        near, far = start, start + size * long_axis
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
        ("head", _array(head_centre, (3,), "head centre") - point("neck"), shoulders),
    ):
        placed.append(solid(name, base, direction, lateral, reverse=True))
        base = base + length(name) * _unit(direction)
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
        hand_axis = _array(hand_centres[s], (3,), f"{s} hand centre") - wrist
        placed.append(solid(f"{s}_hand", wrist, hand_axis, across))
        toe = point(f"{s}_mtp")
        forward = _unit((toe - point(f"{s}_subtalar")) * (1, 1, 0))
        ankle = point(f"{s}_ankle")
        heel = np.array([ankle[0], ankle[1], toe[2]]) - stations[s] * forward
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
