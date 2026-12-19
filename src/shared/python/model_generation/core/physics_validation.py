# mypy: ignore-errors
"""Physics Validation for URDF Models.

This module provides comprehensive physics validation to catch issues
before simulation:
- Inertia tensor validation (SPD, triangle inequality)
- Static stability analysis
- Collision self-intersection detection
- Dynamic feasibility checks

These validations extend the base Validator class with physics-specific
checks that ensure models will behave correctly in physics simulators.

Example:
    validator = PhysicsValidator()
    result = validator.validate_physics(model)
    if not result.is_stable:
        logger.info(f"Stability margin: {result.stability_margin}")
"""

from __future__ import annotations  # noqa: E402, F404

import logging  # noqa: E402
import math  # noqa: E402
from collections.abc import Iterable  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from typing import TYPE_CHECKING  # noqa: E402

import numpy as np  # noqa: E402

from src.shared.python.model_generation.core.constants import (  # noqa: E402
    GRAVITY_M_S2,
    TRIANGLE_INEQUALITY_RTOL,
)
from src.shared.python.model_generation.core.validation import (  # noqa: E402
    ValidationResult,
    Validator,
)

if TYPE_CHECKING:
    from src.shared.python.model_generation.core.types import Inertia, Joint, Link

logger = logging.getLogger(__name__)

# Slack for "COM lies on a degenerate support": relative part scales with
# the support extent / COM distance (translation-invariant — never the COM
# norm, i.e. distance from the world origin); the atol floor (metres) covers
# the zero-extent single-point case where no relative scale exists.
_DEGENERATE_SUPPORT_RTOL = 1e-12
_DEGENERATE_SUPPORT_ATOL_M = 1e-9

# Unique entries of the symmetric 3x3 inertia tensor, in validation order.
_INERTIA_COMPONENTS = ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")


@dataclass
class InertiaValidationResult:
    """Detailed result of inertia tensor validation."""

    is_valid: bool
    is_symmetric: bool
    is_positive_definite: bool
    satisfies_triangle_inequality: bool
    eigenvalues: tuple[float, float, float] | None = None
    condition_number: float | None = None
    principal_axes: np.ndarray | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass
class StabilityResult:
    """Result of static stability analysis."""

    is_stable: bool
    center_of_mass: tuple[float, float, float]
    support_polygon: list[tuple[float, float]] | None = None
    margin_to_edge: float = 0.0
    tipping_angle_deg: float = 90.0
    most_unstable_direction: tuple[float, float] | None = None
    gravity_torque: float = 0.0


@dataclass
class CollisionCheckResult:
    """Result of collision geometry validation."""

    has_self_intersection: bool
    penetration_pairs: list[tuple[str, str]] = field(default_factory=list)
    min_separation: float = float("inf")
    contact_points: list[tuple[float, float, float]] = field(default_factory=list)


@dataclass
class PhysicsValidationResult:
    """Complete physics validation result."""

    is_valid: bool
    inertia_results: dict[str, InertiaValidationResult] = field(default_factory=dict)
    stability: StabilityResult | None = None
    collision: CollisionCheckResult | None = None
    validation_result: ValidationResult | None = None
    total_mass: float = 0.0
    center_of_mass: tuple[float, float, float] | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class PhysicsValidator:
    """Comprehensive physics validation for URDF models.

    Extends the base Validator with physics-specific checks:
    - Detailed inertia tensor analysis
    - Static stability computation
    - Collision geometry validation
    - Dynamic feasibility analysis
    """

    def __init__(self, gravity: np.ndarray | None = None) -> None:
        """Initialize physics validator.

        Args:
            gravity: Gravity vector [m/s²] (default: [0, 0, -GRAVITY_M_S2])
        """
        self.gravity = (
            gravity if gravity is not None else np.array([0.0, 0.0, -GRAVITY_M_S2])
        )
        self._validator = Validator()

    def validate_inertia_tensor(
        self,
        inertia: Inertia,
        component: str | None = None,
    ) -> InertiaValidationResult:
        """Validate an inertia tensor comprehensively.

        Checks:
        - Symmetry of the 3x3 matrix
        - Positive definiteness via Cholesky
        - Triangle inequality: |Ia - Ib| <= Ic <= Ia + Ib
        - Condition number for numerical stability
        - Eigenvalue analysis

        Args:
            inertia: Inertia object to validate
            component: Optional component name for error messages

        Returns:
            Detailed InertiaValidationResult

        Raises:
            ValueError: If any of ``ixx, iyy, izz, ixy, ixz, iyz`` is a bool,
                non-numeric, NaN or infinite.
        """
        if inertia is None:
            raise ValueError("inertia must be provided")
        result = InertiaValidationResult(
            is_valid=True,
            is_symmetric=True,
            is_positive_definite=True,
            satisfies_triangle_inequality=True,
        )

        tensor, diagonal = self._build_inertia_tensor(inertia)

        # Check symmetry
        if not np.allclose(tensor, tensor.T, rtol=1e-10):
            result.is_symmetric = False
            result.is_valid = False
            result.errors.append(
                f"Inertia tensor is not symmetric for {component or 'unknown'}"
            )

        eigenvalues = self._populate_eigenvalues(result, tensor)
        if eigenvalues is None:
            return result

        # Triangle inequality on principal moments (ascending eigenvalues), not on
        # the diagonal: a rotated tensor's diagonal hides a violation.
        i1, i2, i3 = eigenvalues
        if i1 + i2 < i3 - TRIANGLE_INEQUALITY_RTOL * abs(i3):
            result.satisfies_triangle_inequality = False
            result.is_valid = False
            result.errors.append(
                "Triangle inequality violated for principal moments: "
                f"{i1:.6g} + {i2:.6g} < {i3:.6g}"
            )
        # Check for very small inertia values
        min_inertia = min(diagonal)
        if min_inertia < 1e-9:
            result.warnings.append(
                f"Very small inertia value ({min_inertia:.2e}) may cause "
                "numerical instability"
            )

        return result

    @classmethod
    def _build_inertia_tensor(
        cls, inertia: Inertia
    ) -> tuple[np.ndarray, tuple[float, float, float]]:
        """Build the 3x3 tensor from validated components; return its diagonal.

        A bool, non-numeric or non-finite entry is a caller error
        (ValueError), not a NaN-eigenvalue verdict or a numpy dtype crash.
        """
        ixx, iyy, izz, ixy, ixz, iyz = (
            cls._require_finite_number(getattr(inertia, name, None), name)
            for name in _INERTIA_COMPONENTS
        )
        tensor = np.array(
            [
                [ixx, ixy, ixz],
                [ixy, iyy, iyz],
                [ixz, iyz, izz],
            ]
        )
        return tensor, (ixx, iyy, izz)

    @staticmethod
    def _populate_eigenvalues(
        result: InertiaValidationResult, tensor: np.ndarray
    ) -> np.ndarray | None:
        """Fill eigenvalue fields on *result*; return eigenvalues or None.

        On ``LinAlgError`` the result is marked invalid and None is
        returned so the caller returns it unchanged otherwise.
        """
        try:
            eigenvalues = np.linalg.eigvalsh(tensor)
            result.eigenvalues = tuple(eigenvalues.tolist())
            _, eigenvectors = np.linalg.eigh(tensor)
        except np.linalg.LinAlgError as e:
            result.is_valid = False
            result.errors.append(f"Failed to compute eigenvalues: {e}")
            return None
        if not np.all(eigenvalues > 0):
            result.is_positive_definite = False
            result.is_valid = False
            result.errors.append(
                f"Inertia tensor is not positive definite. Eigenvalues: {eigenvalues}"
            )
        if eigenvalues.min() > 0:
            result.condition_number = eigenvalues.max() / eigenvalues.min()
            if result.condition_number > 1e5:
                result.warnings.append(
                    f"High condition number ({result.condition_number:.2e}) "
                    "may cause numerical instability"
                )
        result.principal_axes = eigenvectors
        return eigenvalues

    @staticmethod
    def _require_finite_number(value: object, name: str) -> float:
        """Return *value* as a float, rejecting bool/non-numeric/non-finite."""
        if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise ValueError(f"{name} must be a finite number")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name} must be a finite number")
        return number

    @classmethod
    def _require_finite_vector(
        cls, values: object, name: str, size: int | None = None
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
        return np.array(
            [cls._require_finite_number(item, name) for item in items], dtype=float
        )

    @classmethod
    def _require_support_points(cls, support_points: object) -> np.ndarray:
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
            [cls._require_finite_vector(row, "support point", size=2) for row in rows],
            dtype=float,
        )

    @classmethod
    def _inertial_mass_and_position(cls, inertial: object) -> tuple[float, np.ndarray]:
        """Return a link inertial's validated ``(mass, origin)``.

        Raises:
            ValueError: If the mass is bool/non-numeric/non-finite or negative
                (zero is allowed for massless frames), or an origin coordinate
                is bool/non-numeric/non-finite.
        """
        mass = cls._require_finite_number(getattr(inertial, "mass", None), "mass")
        if mass < 0.0:
            raise ValueError(f"mass must be non-negative, got {mass!r}")
        origin = getattr(inertial, "origin", None)
        pos = cls._require_finite_vector(
            [getattr(origin, axis, None) for axis in ("x", "y", "z")],
            "origin",
            size=3,
        )
        return mass, pos

    @classmethod
    def _compute_center_of_mass(
        cls,
        links: list[Link],
    ) -> tuple[np.ndarray, float] | None:
        """Compute overall center of mass from links with inertial data.

        Returns:
            Tuple of (com_array, total_mass) or None if no mass found.
        """
        total_mass = 0.0
        weighted_position = np.zeros(3)

        for link in links:
            if hasattr(link, "inertial") and link.inertial:
                mass, pos = cls._inertial_mass_and_position(link.inertial)
                weighted_position += mass * pos
                total_mass += mass

        if total_mass <= 0:
            return None
        return weighted_position / total_mass, total_mass

    @staticmethod
    def _find_support_polygon(
        links: list[Link],
        support_link_names: list[str] | None,
    ) -> tuple[list[tuple[float, float]], list[str] | None]:
        """Identify support links and extract their 2D positions.

        Returns:
            Tuple of (support_points, resolved_support_link_names).
        """
        if links is None:
            raise ValueError("links must be provided")
        if support_link_names is None:
            link_z_positions = []
            for link in links:
                if hasattr(link, "inertial") and link.inertial:
                    z = link.inertial.origin.z
                    link_z_positions.append((link.name, z))

            if link_z_positions:
                min_z = min(z for _, z in link_z_positions)
                support_link_names = [
                    name for name, z in link_z_positions if abs(z - min_z) < 0.1
                ]

        support_points: list[tuple[float, float]] = []
        for link in links:
            if (
                link.name in (support_link_names or [])
                and hasattr(link, "inertial")
                and link.inertial
            ):
                origin = link.inertial.origin
                support_points.append((origin.x, origin.y))

        return support_points, support_link_names

    @staticmethod
    def _hull_polygon(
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

    def _degenerate_stability(
        self, com_xy: np.ndarray, points: np.ndarray
    ) -> tuple[bool, float]:
        """Stability against a point/segment support set (FC-020).

        The support set is one point, or the segment between the two
        farthest-apart support points (the whole set when collinear).
        Stable only when the COM projection lies on it; the margin is
        zero there and the negative distance to it elsewhere.
        """
        if len(points) == 0:
            return False, float("-inf")
        distinct = np.unique(points, axis=0)
        if len(distinct) == 1:
            segment = [tuple(distinct[0].tolist())]
        else:
            pairs = [
                (float(np.linalg.norm(a - b)), a, b)
                for i, a in enumerate(distinct)
                for b in distinct[i + 1 :]
            ]
            _, first, second = max(pairs, key=lambda pair: pair[0])
            segment = [tuple(first.tolist()), tuple(second.tolist())]
        distance = float(self._distance_to_polygon_edge(com_xy, segment))
        segment_length = (
            float(np.linalg.norm(np.asarray(segment[0]) - np.asarray(segment[1])))
            if len(segment) == 2
            else 0.0
        )
        scale = max(segment_length, distance)
        slack = _DEGENERATE_SUPPORT_ATOL_M + _DEGENERATE_SUPPORT_RTOL * scale
        if distance <= slack:
            return True, 0.0
        return False, -distance

    def _evaluate_stability(
        self,
        com: np.ndarray,
        total_mass: float,
        support_points: list[tuple[float, float]],
    ) -> tuple[bool, float, list[tuple[float, float]] | None, float]:
        """Evaluate stability metrics from COM and support polygon.

        Returns:
            Tuple of (is_stable, margin, support_polygon, tipping_angle_deg).
            Margin is positive inside the support, negative outside, and
            zero on a degenerate (point/segment) support under the COM.
        """
        if com is None:
            raise ValueError("com must be provided")
        com_arr = self._require_finite_vector(com, "com", size=3)
        total_mass = self._require_finite_number(total_mass, "total_mass")
        if total_mass <= 0:
            raise ValueError("total_mass must be positive")
        points = self._require_support_points(support_points)

        com_2d = com_arr[:2]
        hull_polygon = self._hull_polygon(points)
        if hull_polygon is not None:
            support_polygon = hull_polygon
            is_stable = self._point_in_polygon(com_2d, support_polygon)
            distance = self._distance_to_polygon_edge(com_2d, support_polygon)
            margin = float(distance if is_stable else -distance)
            if margin == 0:
                margin = 0.0  # normalize -0.0 (COM exactly on hull edge)
        else:
            is_stable, margin = self._degenerate_stability(com_2d, points)
            support_polygon = [tuple(row) for row in points.tolist()] or None

        if margin > 0 and total_mass > 0:
            height = com_arr[2] if com_arr[2] > 0 else 1.0
            tipping_angle = float(np.degrees(np.arctan(margin / height)))
        else:
            tipping_angle = 0.0

        return is_stable, margin, support_polygon, tipping_angle

    def check_static_stability(
        self,
        links: list[Link],
        support_link_names: list[str] | None = None,
    ) -> StabilityResult:
        """Analyze static stability of the model.

        Computes:
        - Center of mass position
        - Support polygon from ground contact links
        - Stability margin (distance from COM to polygon edge)
        - Tipping angle

        Args:
            links: List of Link objects
            support_link_names: Names of links in ground contact (default: lowest links)

        Returns:
            StabilityResult with stability metrics
        """
        if links is None:
            raise ValueError("links must be provided")
        if not links:
            return StabilityResult(
                is_stable=False,
                center_of_mass=(0.0, 0.0, 0.0),
            )

        com_result = self._compute_center_of_mass(links)
        if com_result is None:
            return StabilityResult(
                is_stable=False,
                center_of_mass=(0.0, 0.0, 0.0),
            )

        com, total_mass = com_result
        support_points, support_link_names = self._find_support_polygon(
            links, support_link_names
        )
        is_stable, margin, support_polygon, tipping_angle = self._evaluate_stability(
            com, total_mass, support_points
        )

        return StabilityResult(
            is_stable=is_stable,
            center_of_mass=tuple(com.tolist()),
            support_polygon=support_polygon if support_points else None,
            margin_to_edge=margin,
            tipping_angle_deg=tipping_angle,
        )

    def check_collision_geometry(
        self,
        links: list[Link],
    ) -> CollisionCheckResult:
        """Check for self-intersection in collision geometries.

        This is a simplified check that detects obvious overlaps.
        Full mesh intersection would require a collision library.

        Args:
            links: List of Link objects with collision geometry

        Returns:
            CollisionCheckResult with intersection data
        """
        if links is None:
            raise ValueError("links must be provided")
        result = CollisionCheckResult(has_self_intersection=False)
        collision_spheres = []

        # Extract bounding spheres for each collision geometry
        for link in links:
            if hasattr(link, "collision") and link.collision:
                # Simplified: use bounding sphere approximation
                geom = link.collision.geometry
                origin = link.collision.origin

                # Estimate bounding sphere based on geometry type
                if hasattr(geom, "radius"):
                    radius = geom.radius
                elif hasattr(geom, "size"):
                    radius = max(geom.size) / 2
                else:
                    radius = 0.1  # Default

                center = np.array([origin.x, origin.y, origin.z])
                collision_spheres.append((link.name, center, radius))

        # Check pairwise distances
        for i, (name1, center1, radius1) in enumerate(collision_spheres):
            for _j, (name2, center2, radius2) in enumerate(collision_spheres[i + 1 :]):
                distance = np.linalg.norm(center1 - center2)
                min_separation = distance - radius1 - radius2

                result.min_separation = min(result.min_separation, min_separation)

                if min_separation < 0:
                    result.has_self_intersection = True
                    result.penetration_pairs.append((name1, name2))
                    # Approximate contact point
                    contact = (center1 + center2) / 2
                    result.contact_points.append(tuple(contact.tolist()))

        return result

    def validate_physics(
        self,
        links: list[Link],
        joints: list[Joint] | None = None,
        check_stability: bool = True,
        check_collisions: bool = True,
    ) -> PhysicsValidationResult:
        """Comprehensive physics validation.

        Args:
            links: List of Link objects
            joints: Optional list of Joint objects
            check_stability: Whether to perform stability analysis
            check_collisions: Whether to check for self-intersections

        Returns:
            Complete PhysicsValidationResult

        Raises:
            ValueError: If a link's mass, origin or inertia tensor component
                is bool, non-numeric or non-finite, or a mass is negative.
        """
        if links is None:
            raise ValueError("links must be provided")
        result = PhysicsValidationResult(is_valid=True)

        # Validate each link's inertia
        total_mass = 0.0
        weighted_position = np.zeros(3)

        for link in links:
            if hasattr(link, "inertial") and link.inertial:
                inertial = link.inertial

                # Check if inertial has full tensor attributes
                has_inertia_tensor = hasattr(inertial, "ixx") and hasattr(
                    inertial, "iyy"
                )

                if has_inertia_tensor:
                    inertia_result = self.validate_inertia_tensor(
                        inertial, component=link.name
                    )
                    result.inertia_results[link.name] = inertia_result

                    if not inertia_result.is_valid:
                        result.is_valid = False
                        result.errors.extend(inertia_result.errors)
                    result.warnings.extend(inertia_result.warnings)

                # Accumulate for COM (validated: NaN/inf/negative mass raises)
                mass, pos = self._inertial_mass_and_position(inertial)
                weighted_position += mass * pos
                total_mass += mass

        result.total_mass = total_mass
        if total_mass > 0:
            com = weighted_position / total_mass
            result.center_of_mass = tuple(com.tolist())

        # Stability analysis
        if check_stability:
            result.stability = self.check_static_stability(links)
            if not result.stability.is_stable:
                result.warnings.append("Model may be statically unstable")

        # Collision check
        if check_collisions:
            result.collision = self.check_collision_geometry(links)
            if result.collision.has_self_intersection:
                result.warnings.append(
                    f"Self-intersection detected in collision geometry: "
                    f"{result.collision.penetration_pairs}"
                )

        # Base validation
        if joints:
            # link_names = {link.name for link in links}
            base_result = Validator.validate_model(links, joints)
            result.validation_result = base_result
            if not base_result.is_valid:
                result.is_valid = False
                result.errors.extend(base_result.get_error_messages())
            result.warnings.extend(base_result.get_warning_messages())

        return result

    @staticmethod
    def _point_in_polygon(
        point: np.ndarray,
        polygon: list[tuple[float, float]],
    ) -> bool:
        """Check if a 2D point is inside a polygon using ray casting."""
        if point is None:
            raise ValueError("point must be provided")
        x, y = point
        n = len(polygon)
        inside = False

        j = n - 1
        for i in range(n):
            xi, yi = polygon[i]
            xj, yj = polygon[j]

            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
                inside = not inside
            j = i

        return inside

    @staticmethod
    def _distance_to_polygon_edge(
        point: np.ndarray,
        polygon: list[tuple[float, float]],
    ) -> float:
        """Compute minimum distance from point to polygon edge."""
        if point is None:
            raise ValueError("point must be provided")
        min_dist = float("inf")
        n = len(polygon)

        for i in range(n):
            p1 = np.array(polygon[i])
            p2 = np.array(polygon[(i + 1) % n])

            # Distance to line segment
            v = p2 - p1
            w = point - p1
            c1 = np.dot(w, v)
            c2 = np.dot(v, v)

            if c2 == 0 or c1 <= 0:
                dist = np.linalg.norm(point - p1)
            elif c2 <= c1:
                dist = np.linalg.norm(point - p2)
            else:
                b = c1 / c2
                pb = p1 + b * v
                dist = np.linalg.norm(point - pb)

            min_dist = float(min(min_dist, dist))

        return min_dist


__all__ = [
    "PhysicsValidator",
    "PhysicsValidationResult",
    "InertiaValidationResult",
    "StabilityResult",
    "CollisionCheckResult",
]
