# ruff: noqa: E501
"""
Data structures for the humanoid model.

This module defines the classes used to represent the humanoid model,
including links, joints, and the model itself.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation as R

from src.shared.python.contracts import PreconditionError
from src.shared.python.humanoid_character_builder.contracts import precondition
from src.shared.python.humanoid_character_builder.mesh.inertia_calculator import (
    InertiaResult,
)

logger = logging.getLogger(__name__)


@dataclass
class GeneratedLink:
    """Generated URDF link data."""

    name: str
    mass: float
    inertia: InertiaResult
    visual_geometry: dict[str, Any]
    collision_geometry: dict[str, Any] | None
    origin_xyz: tuple[float, float, float]
    origin_rpy: tuple[float, float, float]


@dataclass
class GeneratedJoint:
    """Generated URDF joint data."""

    name: str
    joint_type: str
    parent: str
    child: str
    origin_xyz: tuple[float, float, float]
    origin_rpy: tuple[float, float, float]
    axis: tuple[float, float, float]
    limits: dict[str, float] | None
    dynamics: dict[str, float]


def _require_finite_point(point: tuple[float, float]) -> None:
    if point is None:
        raise ValueError("point must be provided")
    if not all(math.isfinite(c) for c in point):
        raise ValueError(f"point must be finite, got {point}")


#: Vertices are screened by type first: ``math.isfinite`` accepts ``bool`` (#16987).
_REAL_VERTEX_TYPES = (int, float, np.integer, np.floating)

#: Signed area at or below this slack encloses nothing. Same value and convention
#: as ``model_generation.core._support_geometry._DEGENERATE_SUPPORT_RTOL`` (#16987).
_DEGENERATE_SUPPORT_RTOL = 1e-12


def _require_finite_vertex(vertex: object) -> tuple[float, float]:
    """Return *vertex* as a finite (x, y) pair, refusing anything else.

    Runs before NumPy or Qhull see the coordinates: ``bool`` is an ``int``
    subclass, a numeric-looking string coerces silently, and a non-finite or
    wrong-length row would reach the hull as a malformed array (#16987).
    """
    if isinstance(vertex, np.ndarray):
        items: list[object] = list(vertex.ravel())
    elif isinstance(vertex, (str, bytes)) or not isinstance(vertex, Iterable):
        raise PreconditionError(
            f"support point must be an (x, y) pair, got {vertex!r}", vertex
        )
    else:
        items = list(vertex)
    if len(items) != 2:
        raise PreconditionError(
            f"support point must have exactly two coordinates, got {vertex!r}",
            vertex,
        )
    coordinates: list[float] = []
    for coordinate in items:
        if isinstance(coordinate, (bool, np.bool_)) or not isinstance(
            coordinate, _REAL_VERTEX_TYPES
        ):
            raise PreconditionError(
                f"support point coordinate must be a real number, got {coordinate!r}",
                vertex,
            )
        try:
            number = float(coordinate)
        except OverflowError:
            raise PreconditionError(
                f"support point must be finite, got {vertex!r}", vertex
            ) from None
        if not math.isfinite(number):
            raise PreconditionError(
                f"support point must be finite, got {vertex!r}", vertex
            )
        coordinates.append(number)
    return (coordinates[0], coordinates[1])


@dataclass
class SupportPolygon:
    """Represents the support polygon of the model."""

    vertices: list[tuple[float, float]]  # (x, y) coordinates of vertices

    def __post_init__(self) -> None:
        """Reject non-numeric (#16987) and NaN/inf vertices (#16190)."""
        for vertex in self.vertices:
            if any(
                isinstance(c, (bool, np.bool_)) or not isinstance(c, _REAL_VERTEX_TYPES)
                for c in vertex
            ):
                raise TypeError(f"vertex must be a real number, got {vertex!r}")
        if not all(math.isfinite(c) for vertex in self.vertices for c in vertex):
            raise ValueError("support polygon vertices must be finite")

    def _encloses_area(self) -> bool:
        """True only when the vertices span area beyond the degenerate slack.

        The extent is the bounding-box span of every vertex, so the verdict
        does not depend on which vertex is listed first; coordinates are
        scaled into the unit box before the shoelace products so no product
        can overflow to inf for a large-but-finite vertex (#16987).
        """
        scale = float(max(max(abs(x), abs(y)) for x, y in self.vertices))
        if scale == 0.0:
            return False
        scaled = [(float(x) / scale, float(y) / scale) for x, y in self.vertices]
        min_x = min(x for x, _ in scaled)
        min_y = min(y for _, y in scaled)
        extent = max(
            max(x for x, _ in scaled) - min_x,
            max(y for _, y in scaled) - min_y,
        )
        if extent == 0.0:
            return False
        normalised = [((x - min_x) / extent, (y - min_y) / extent) for x, y in scaled]
        twice_area = 0.0
        for index, (x1, y1) in enumerate(normalised):
            x2, y2 = normalised[(index + 1) % len(normalised)]
            twice_area += x1 * y2 - x2 * y1
        return abs(twice_area) > _DEGENERATE_SUPPORT_RTOL

    def contains(self, point: tuple[float, float]) -> bool:
        """Check if a point is inside the support polygon.

        Raises ``ValueError`` for a non-finite point instead of classifying it.
        A degenerate (collinear or coincident) vertex set supports nothing.
        """
        _require_finite_point(point)
        if len(self.vertices) < 3 or not self._encloses_area():
            return False

        # Using ray casting algorithm or checking sign of cross products
        # Since it's a convex polygon (hull), we can check if point is on the same side of all edges

        px, py = point
        n = len(self.vertices)

        # Check winding order first or just assume consistency?
        # A safer way for convex polygon is to check cross product signs

        prev_cross: float = 0.0
        for i in range(n):
            p1x, p1y = self.vertices[i]
            p2x, p2y = self.vertices[(i + 1) % n]

            edge_x, edge_y = p2x - p1x, p2y - p1y
            diff_x, diff_y = px - p1x, py - p1y

            cross = edge_x * diff_y - edge_y * diff_x

            if cross != 0:
                if prev_cross == 0:
                    prev_cross = cross
                elif (cross > 0) != (prev_cross > 0):
                    return False

        return True

    def distance_to_edge(self, point: tuple[float, float]) -> float:
        """Compute minimum distance from point to the polygon edge (-1.0 outside)."""
        if not self.contains(point):
            return -1.0  # Or positive distance to polygon? Convention usually margin > 0 is stable.
            # If outside, negative margin.

        px, py = point
        n = len(self.vertices)
        min_dist = float("inf")

        # Distance from point to line segment P1-P2
        for i in range(n):
            p1 = np.array(self.vertices[i])
            p2 = np.array(self.vertices[(i + 1) % n])
            p = np.array([px, py])

            # Project p onto line containing p1-p2
            # ⚡ Bolt: np.vdot is ~3-4x faster than np.sum(x**2) by avoiding temporary array allocation
            diff = p1 - p2
            l2: float = float(np.vdot(diff, diff))
            if l2 == 0:
                dist = np.linalg.norm(p - p1)
            else:
                t = max(0, min(1, np.dot(p - p1, p2 - p1) / l2))
                projection = p1 + t * (p2 - p1)
                dist = np.linalg.norm(p - projection)

            if dist < min_dist:
                min_dist = float(dist)

        return min_dist


class HumanoidModel:
    """Representation of the complete humanoid model."""

    @precondition(
        lambda self, links, joints: len(links) > 0,
        "Model must have at least one link",
    )
    @precondition(
        lambda self, links, joints, root_link_name: root_link_name in links,
        "Root link must exist in links",
    )
    def __init__(
        self,
        links: dict[str, GeneratedLink],
        joints: list[GeneratedJoint],
        root_link_name: str = "pelvis",
    ) -> None:
        if links is None:
            raise ValueError("links must be provided")
        self.links = links
        self.joints = joints
        self.root_link_name = root_link_name

        # Build tree structure
        self.children_map: dict[str, list[GeneratedJoint]] = {
            name: [] for name in links
        }
        self.joint_map: dict[str, GeneratedJoint] = {j.name: j for j in joints}

        for joint in joints:
            if joint.parent in self.children_map:
                self.children_map[joint.parent].append(joint)

    def get_global_transforms(self) -> dict[str, np.ndarray]:
        """
        Compute global transforms for all links (assuming zero joint angles).

        Returns:
            Dictionary mapping link name to 4x4 transformation matrix.
        """
        transforms = {}

        # Stack: (link_name, parent_transform)
        # Root transform is identity (or aligned with world frame)
        # Usually pelvis is at some height?
        # The URDF generator sets pelvis origin? No, the generator sets origins relative to parent.
        # The root link doesn't have a parent joint in the list (or it's connected to world).
        # In URDF, the first link is the root.

        stack = [(self.root_link_name, np.eye(4))]

        while stack:
            link_name, parent_transform = stack.pop()
            if link_name in transforms:
                # A revisit means a cycle (which never terminates) or a link
                # with two parents; neither is a URDF tree (#16190).
                raise ValueError(
                    f"joint graph is not a tree: link {link_name!r} is reached twice"
                )
            transforms[link_name] = parent_transform

            for joint in self.children_map.get(link_name, []):
                # T_parent_child = T_joint_origin
                # T_global_child = T_global_parent * T_joint_origin

                xyz = joint.origin_xyz
                rpy = joint.origin_rpy

                T_joint = np.eye(4)
                T_joint[:3, 3] = xyz
                T_joint[:3, :3] = R.from_euler("xyz", rpy).as_matrix()

                child_transform = parent_transform @ T_joint
                stack.append((joint.child, child_transform))

        return transforms

    def compute_center_of_mass(self) -> tuple[float, float, float]:
        """
        Compute the global center of mass of the model.

        Returns:
            (x, y, z) global coordinates of COM.
        """
        transforms = self.get_global_transforms()

        total_mass = 0.0
        weighted_pos = np.zeros(3)

        for link_name, link in self.links.items():
            if link_name not in transforms:
                continue

            T_global = transforms[link_name]

            # link.origin_xyz is the COM position in the link frame
            com_local = np.array(link.origin_xyz)

            # Transform to global
            # p_global = R * p_local + t
            R_global = T_global[:3, :3]
            t_global = T_global[:3, 3]

            com_global = R_global @ com_local + t_global

            weighted_pos += com_global * link.mass
            total_mass += link.mass

        if total_mass == 0:
            return (0.0, 0.0, 0.0)

        com = weighted_pos / total_mass
        return (float(com[0]), float(com[1]), float(com[2]))

    def compute_support_polygon(self) -> SupportPolygon:
        """
        Compute the support polygon projected on the ground (XY plane).
        Assumes feet are the support.
        """
        transforms = self.get_global_transforms()
        feet_links = self._identify_feet_links(transforms)
        points = self._collect_footprint_points(feet_links, transforms)
        return self._create_support_polygon_from_points(points)

    def _identify_feet_links(self, transforms: dict[str, np.ndarray]) -> list[str]:
        """Identify links that form the support base (feet)."""
        # Heuristic: links containing "foot" in name
        if transforms is None:
            raise ValueError("transforms must be provided")
        feet_links = [name for name in self.links if "foot" in name]

        if not feet_links:
            # Fallback: find lowest links
            sorted_links = sorted(
                self.links.keys(),
                key=lambda name: (
                    transforms[name][2, 3] if name in transforms else float("inf")
                ),
            )
            feet_links = sorted_links[:2]  # Take lowest 2

        return feet_links

    def _collect_footprint_points(
        self,
        feet_links: list[str],
        transforms: dict[str, np.ndarray],
    ) -> list[tuple[float, float]]:
        """Collect 2D footprint points from feet links."""
        if feet_links is None:
            raise ValueError("feet_links must be provided")
        points: list[tuple[float, float]] = []

        for link_name in feet_links:
            if link_name not in transforms:
                continue

            T_global = transforms[link_name]
            link = self.links[link_name]
            footprint = self._compute_link_footprint(link)

            # Transform points to global XY
            for pt in footprint:
                pt_global = T_global[:3, :3] @ np.array(pt) + T_global[:3, 3]
                points.append((float(pt_global[0]), float(pt_global[1])))

        return points

    def _compute_link_footprint(self, link: GeneratedLink) -> list[list[float]]:
        """Compute local footprint points for a link based on its geometry."""
        if link is None:
            raise ValueError("link must be provided")
        geom = link.collision_geometry or link.visual_geometry

        if geom and geom.get("type") == "box":
            return self._compute_box_footprint(geom["size"])
        if geom and geom.get("type") in ("cylinder", "capsule"):
            return self._compute_cylinder_footprint(geom["radius"], geom["length"])
        # Just use COM
        return [list(link.origin_xyz)]

    def _compute_box_footprint(
        self, size: tuple[float, float, float]
    ) -> list[list[float]]:
        """Compute footprint points for box geometry (8 corners)."""
        if size is None:
            raise ValueError("size must be provided")
        sx, sy, sz = size
        footprint = [
            [dx, dy, dz]
            for dx in [-sx / 2, sx / 2]
            for dy in [-sy / 2, sy / 2]
            for dz in [-sz / 2, sz / 2]
        ]
        return footprint

    def _compute_cylinder_footprint(
        self, radius: float, length: float
    ) -> list[list[float]]:
        """Compute footprint points for cylinder/capsule geometry."""
        if radius is None:
            raise ValueError("radius must be provided")
        footprint = [
            [radius * np.cos(theta), radius * np.sin(theta), z_offset]
            for theta in [0, np.pi / 2, np.pi, 3 * np.pi / 2]
            for z_offset in [-length / 2, length / 2]
        ]
        return footprint

    def _create_support_polygon_from_points(
        self, points: list[tuple[float, float]]
    ) -> SupportPolygon:
        """Create support polygon from 2D points using convex hull."""
        if points is None:
            raise ValueError("points must be provided")
        vertices = [_require_finite_vertex(point) for point in points]
        if len(vertices) < 3:
            return SupportPolygon(vertices)

        points_array = np.array(vertices)
        try:
            hull = ConvexHull(points_array)
            hull_vertices = points_array[hull.vertices]
            return SupportPolygon([tuple(p) for p in hull_vertices])
        except (KeyError, ValueError, TypeError, QhullError):
            # QhullError is a RuntimeError, so it was not covered before (#16987).
            # A failed hull means the footprint spans no area: report it as
            # unsupported (no vertices) instead of handing the raw unordered
            # points to a convex containment walk that assumes hull order.
            return SupportPolygon([])
