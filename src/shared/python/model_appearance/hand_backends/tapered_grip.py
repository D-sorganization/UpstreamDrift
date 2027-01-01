"""Tapered golf grip obstacle SDF and render mesh (Issue #15185).

Defines a single geometric source of truth for a tapered grip with a flared
butt cap along ``z``: the shaft tapers linearly from ``butt_radius_m`` at
``z = 0`` to ``tip_radius_m`` at ``z = -length_m``, and flares smoothly above
``z = 0`` up to ``z = butt_cap_height_m``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
IntArray = NDArray[np.int64]


def require_real_finite(value: object, name: str) -> float:
    """Validate that ``value`` is a non-bool real and finite (DbC)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def require_positive_finite(value: object, name: str) -> float:
    """Validate that ``value`` is finite and strictly positive."""
    out = require_real_finite(value, name)
    if out <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return out


def require_non_negative_finite(value: object, name: str) -> float:
    """Validate that ``value`` is finite and non-negative."""
    out = require_real_finite(value, name)
    if out < 0.0:
        raise ValueError(f"{name} must be non-negative and finite")
    return out


def _validate_profile(profile: TaperedGripProfile) -> TaperedGripProfile:
    """Validate profile type and fields, incl. forged instances (DbC)."""
    if not isinstance(profile, TaperedGripProfile):
        raise TypeError("profile must be a TaperedGripProfile")
    require_positive_finite(profile.butt_radius_m, "butt_radius_m")
    require_positive_finite(profile.tip_radius_m, "tip_radius_m")
    require_positive_finite(profile.length_m, "length_m")
    require_positive_finite(profile.butt_cap_height_m, "butt_cap_height_m")
    require_non_negative_finite(profile.butt_cap_flare_m, "butt_cap_flare_m")
    return profile


def validate_points(points: Array) -> Array:
    """Coerce and validate an ``(N, 3)`` array of 3D query points."""
    raw = np.asarray(points)
    if raw.dtype == np.bool_ or raw.dtype.kind not in "fiu":
        raise TypeError("points must be a real numeric array")
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if not np.isfinite(pts).all():
        raise ValueError("points must be finite")
    return pts


@dataclass(frozen=True)
class TaperedGripProfile:
    """Geometric dimensions of a tapered grip with a flared butt cap."""

    butt_radius_m: float
    tip_radius_m: float
    length_m: float
    butt_cap_height_m: float
    butt_cap_flare_m: float

    def __post_init__(self) -> None:
        """Fail closed on non-positive or non-finite profile dimensions."""
        require_positive_finite(self.butt_radius_m, "butt_radius_m")
        require_positive_finite(self.tip_radius_m, "tip_radius_m")
        require_positive_finite(self.length_m, "length_m")
        require_positive_finite(self.butt_cap_height_m, "butt_cap_height_m")
        require_non_negative_finite(self.butt_cap_flare_m, "butt_cap_flare_m")


def _radius_and_slope(z: Array, profile: TaperedGripProfile) -> tuple[Array, Array]:
    """Compute piecewise-smooth grip radius ``r(z)`` and slope ``dr/dz``."""
    z_arr = np.asarray(z, dtype=np.float64)
    taper = (profile.butt_radius_m - profile.tip_radius_m) / profile.length_m

    z_shaft = np.clip(z_arr, -profile.length_m, 0.0)
    r_shaft = profile.butt_radius_m + taper * z_shaft
    in_shaft = (z_arr >= -profile.length_m) & (z_arr <= 0.0)
    slope_shaft = np.where(in_shaft, taper, 0.0)

    u = np.clip(z_arr / profile.butt_cap_height_m, 0.0, 1.0)
    r_cap = profile.butt_radius_m + 0.5 * profile.butt_cap_flare_m * (
        1.0 - np.cos(math.pi * u)
    )
    in_cap = (z_arr > 0.0) & (z_arr < profile.butt_cap_height_m)
    cap_gain = 0.5 * math.pi * profile.butt_cap_flare_m / profile.butt_cap_height_m
    slope_cap = np.where(in_cap, cap_gain * np.sin(math.pi * u), 0.0)

    radius = np.where(z_arr <= 0.0, r_shaft, r_cap)
    slope = np.where(z_arr <= 0.0, slope_shaft, slope_cap)
    return radius, slope


def tapered_grip_radius(z: float | Array, profile: TaperedGripProfile) -> Array:
    """Return the piecewise-smooth grip radius ``r(z)`` along shaft ``z``."""
    _validate_profile(profile)
    raw_z = np.asarray(z)
    if raw_z.dtype == np.bool_ or raw_z.dtype.kind not in "fiu":
        raise TypeError("z must be a real number or numeric array")
    z_arr = np.asarray(z, dtype=np.float64)
    if not np.isfinite(z_arr).all():
        raise ValueError("z must be finite")
    radius, _ = _radius_and_slope(z_arr, profile)
    return radius


def hand_frame_anchor(
    profile: TaperedGripProfile, radius_m: float, below_butt_m: float
) -> tuple[float, float]:
    """``(cap_edge_m, radius_offset_m)`` placing the profile in a hand's frame.

    The hand's origin sits ``below_butt_m`` below the butt and ``+z`` runs
    toward the club head, so a profile height is ``-z - cap_edge_m``;
    ``radius_offset_m`` makes the grip ``radius_m`` wide at that origin. The
    solver's obstacle and the drawn mesh both use this. Preconditions:
    ``radius_m`` positive and finite; ``below_butt_m`` in
    ``[0, profile.length_m]`` (``ValueError`` otherwise).
    """
    _validate_profile(profile)
    require_positive_finite(radius_m, "grip radius")
    below = require_real_finite(below_butt_m, "below_butt_m")
    if not 0.0 <= below <= profile.length_m:
        raise ValueError("below_butt_m must lie on the grip")
    cap_edge_m = below - profile.butt_cap_height_m
    return cap_edge_m, radius_m - float(tapered_grip_radius(-cap_edge_m, profile))


def seat_butt_cap(
    vertices: Array,
    profile: TaperedGripProfile,
    radius_m: float,
    below_butt_m: float,
    *,
    max_depth_m: float,
) -> Array:
    """Return a copy with shallow residuals on the curved flare lifted radially.

    One step along the local normal can stop inside the curved cap. At fixed
    height the exact surface is a circle. Preserve height and azimuth, leaving
    deeper faults and points on the axis for QA. Zero depth disables lift-out.
    """
    limit = require_non_negative_finite(max_depth_m, "max_depth_m")
    edge, offset = hand_frame_anchor(profile, radius_m, below_butt_m)
    out = validate_points(vertices).copy()
    if limit == 0 or profile.butt_cap_flare_m == 0:
        return out
    z = -out[:, 2] - edge
    ids = np.flatnonzero((z > 0) & (z < profile.butt_cap_height_m))
    if ids.size:
        surface = tapered_grip_radius(z[ids], profile) + offset
        rho = np.hypot(out[ids, 0], out[ids, 1])
        depth = surface - rho
        lift = (rho > 0) & (depth > 0) & (depth <= limit)
        direction = out[ids[lift], :2] / rho[lift, None]
        out[ids[lift], :2] = surface[lift, None] * direction
    return out


def tapered_grip_distance(
    points: Array, profile: TaperedGripProfile, radius_offset_m: float = 0.0
) -> Array:
    """Signed distance (metres) from ``(N, 3)`` points to the tapered grip surface.

    ``radius_offset_m`` grows (positive) or shrinks (negative) the profile's
    radius everywhere, keeping its shape; a solver anchors an arbitrary grip
    radius to the profile with it. Preconditions: ``points`` an ``(N, 3)``
    array; ``radius_offset_m`` finite.
    """
    _validate_profile(profile)
    offset = require_real_finite(radius_offset_m, "radius_offset_m")
    pts = validate_points(points)
    radius, slope = _radius_and_slope(pts[:, 2], profile)
    slant = np.hypot(1.0, slope)
    return (np.hypot(pts[:, 0], pts[:, 1]) - (radius + offset)) / slant


def tapered_grip_gradient(points: Array, profile: TaperedGripProfile) -> Array:
    """Unit-norm outward surface gradient ``(N, 3)`` of the tapered grip SDF."""
    _validate_profile(profile)
    pts = validate_points(points)
    _, slope = _radius_and_slope(pts[:, 2], profile)
    slant = np.hypot(1.0, slope)
    rho = np.hypot(pts[:, 0], pts[:, 1])
    safe_rho = np.where(rho > 1e-12, rho, 1.0)
    ux = np.where(rho > 1e-12, pts[:, 0] / safe_rho, 1.0)
    uy = np.where(rho > 1e-12, pts[:, 1] / safe_rho, 0.0)
    return np.column_stack([ux / slant, uy / slant, -slope / slant])


def build_tapered_grip_mesh(
    profile: TaperedGripProfile,
    *,
    radial_segments: int = 24,
    axial_segments: int = 12,
    radius_offset_m: float = 0.0,
) -> tuple[Array, IntArray]:
    """Build a pure-NumPy watertight triangle mesh ``(vertices, faces)`` for the grip.

    ``radius_offset_m`` is :func:`tapered_grip_distance`'s; it must leave every
    ring a positive radius (``ValueError`` otherwise).
    """
    _validate_profile(profile)
    for seg_name, seg_value, seg_min in (
        ("radial_segments", radial_segments, 3),
        ("axial_segments", axial_segments, 2),
    ):
        if isinstance(seg_value, (bool, np.bool_)) or not isinstance(
            seg_value, Integral
        ):
            raise TypeError(f"{seg_name} must be an integer")
        if seg_value < seg_min:
            raise ValueError(f"{seg_name} must be at least {seg_min}")
    require_real_finite(radius_offset_m, "radius_offset_m")

    cap_segments = max(4, axial_segments // 2)
    z_shaft = np.linspace(-profile.length_m, 0.0, axial_segments + 1)
    z_cap = np.linspace(0.0, profile.butt_cap_height_m, cap_segments + 1)[1:]
    z_levels = np.concatenate([z_shaft, z_cap])
    radii = tapered_grip_radius(z_levels, profile) + radius_offset_m
    if not (np.isfinite(radii).all() and (radii > 0.0).all()):
        raise ValueError("radius_offset_m must leave the grip a positive radius")

    angles = np.linspace(0.0, 2.0 * math.pi, radial_segments, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    ring_verts = np.empty((len(z_levels), radial_segments, 3), dtype=np.float64)
    ring_verts[:, :, 0] = radii[:, None] * cos_a[None, :]
    ring_verts[:, :, 1] = radii[:, None] * sin_a[None, :]
    ring_verts[:, :, 2] = z_levels[:, None]

    vertices_list = [ring_verts.reshape(-1, 3)]
    bottom_idx = len(z_levels) * radial_segments
    top_idx = bottom_idx + 1
    centers = np.array(
        [[0.0, 0.0, -profile.length_m], [0.0, 0.0, profile.butt_cap_height_m]],
        dtype=np.float64,
    )
    vertices = np.vstack([*vertices_list, centers])

    faces: list[list[int]] = []
    for ring in range(len(z_levels) - 1):
        r0 = ring * radial_segments
        r1 = (ring + 1) * radial_segments
        for seg in range(radial_segments):
            nxt = (seg + 1) % radial_segments
            faces.append([r0 + seg, r0 + nxt, r1 + nxt])
            faces.append([r0 + seg, r1 + nxt, r1 + seg])

    top_ring = (len(z_levels) - 1) * radial_segments
    for seg in range(radial_segments):
        nxt = (seg + 1) % radial_segments
        faces.append([bottom_idx, nxt, seg])
        faces.append([top_idx, top_ring + seg, top_ring + nxt])

    return vertices, np.asarray(faces, dtype=np.int64)
