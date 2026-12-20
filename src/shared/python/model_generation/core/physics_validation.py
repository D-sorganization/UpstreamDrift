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
from collections.abc import Iterable, Mapping  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from typing import TYPE_CHECKING, Any, cast  # noqa: E402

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

# Overridden upper-triangle attributes, for asymmetric-input detection.
_ASYMMETRIC_INERTIA_PAIRS = (("ixy", "iyx"), ("ixz", "izx"), ("iyz", "izy"))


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
            self._require_finite_vector(gravity, "gravity", size=3)
            if gravity is not None
            else np.array([0.0, 0.0, -GRAVITY_M_S2])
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

        tensor = self._build_inertia_tensor(inertia)

        # Check symmetry
        if not np.allclose(tensor, tensor.T, rtol=1e-10):
            result.is_symmetric = False
            result.is_valid = False
            result.errors.append(
                f"Inertia tensor is not symmetric for {component or 'unknown'}"
            )

        # The built tensor is symmetric by construction; only explicit
        # lower-triangle attributes on the input can break symmetry.
        scale = float(np.max(np.abs(tensor))) if tensor.size else 0.0
        for upper, lower in _ASYMMETRIC_INERTIA_PAIRS:
            if hasattr(inertia, lower):
                lower_value = self._require_finite_number(
                    getattr(inertia, lower), lower
                )
                upper_value = self._require_finite_number(
                    getattr(inertia, upper, None), upper
                )
                pair_scale = max(scale, abs(lower_value), abs(upper_value))
                tolerance = TRIANGLE_INEQUALITY_RTOL * pair_scale
                if abs(upper_value - lower_value) > tolerance:
                    result.is_symmetric = False
                    result.is_valid = False
                    result.errors.append(
                        f"Inertia tensor is not symmetric for {component or 'unknown'}"
                    )

        eigenvalues = self._populate_eigenvalues(result, tensor)
        if eigenvalues is None:
            return result

        # Triangle inequality on principal moments (ascending eigenvalues), not on
        # the diagonal: a rotated tensor's diagonal hides a violation. Written as
        # i1 < i3 - i2 so no sum can overflow float64 (i3 - i2 lies in [0, i3]).
        i1, i2, i3 = (float(v) for v in eigenvalues)
        if i1 < (i3 - i2) - TRIANGLE_INEQUALITY_RTOL * abs(i3):
            result.satisfies_triangle_inequality = False
            result.is_valid = False
            result.errors.append(
                "Triangle inequality violated for principal moments: "
                f"{i1:.6g} + {i2:.6g} < {i3:.6g}"
            )
        # Smallest principal moment: frame-independent, unlike min(diagonal).
        if i1 < 1e-9:
            result.warnings.append(
                f"Very small inertia value ({i1:.2e}) may cause numerical instability"
            )

        return result

    @classmethod
    def _build_inertia_tensor(cls, inertia: object) -> np.ndarray:
        """Build the symmetric 3x3 tensor from validated components.

        A bool, non-numeric or non-finite entry is a caller error
        (ValueError), not a NaN-eigenvalue verdict or a numpy dtype crash.
        """
        ixx, iyy, izz, ixy, ixz, iyz = (
            cls._require_finite_number(getattr(inertia, name, None), name)
            for name in _INERTIA_COMPONENTS
        )
        return np.array(
            [
                [ixx, ixy, ixz],
                [ixy, iyy, iyz],
                [ixz, iyz, izz],
            ]
        )

    @staticmethod
    def _populate_eigenvalues(
        result: InertiaValidationResult, tensor: np.ndarray
    ) -> np.ndarray | None:
        """Fill eigenvalue fields on *result*; return eigenvalues or None.

        On ``LinAlgError`` or non-finite (float64 overflow) eigenvalues the
        result is marked invalid and None is returned.
        """
        try:
            eigenvalues, eigenvectors = np.linalg.eigh(tensor)
        except np.linalg.LinAlgError as e:
            result.is_valid = False
            result.errors.append(f"Failed to compute eigenvalues: {e}")
            return None
        if not np.all(np.isfinite(eigenvalues)):
            result.is_positive_definite = False
            result.is_valid = False
            result.errors.append(
                "Inertia tensor has non-finite principal moments (float64 overflow)"
            )
            return None
        lam_min, lam_mid, lam_max = (float(v) for v in eigenvalues)
        result.eigenvalues = (lam_min, lam_mid, lam_max)
        if lam_min <= 0.0:
            result.is_positive_definite = False
            result.is_valid = False
            result.errors.append(
                f"Inertia tensor is not positive definite. Eigenvalues: {eigenvalues}"
            )
        else:
            with np.errstate(over="ignore"):
                ratio = float(np.float64(lam_max) / np.float64(lam_min))
            result.condition_number = ratio if math.isfinite(ratio) else None
            if not math.isfinite(ratio) or ratio > 1e5:
                result.warnings.append(
                    f"High condition number ({ratio:.2e}) "
                    "may cause numerical instability"
                )
        result.principal_axes = eigenvectors
        return eigenvalues

    @staticmethod
    def _require_finite_number(value: object, name: str) -> float:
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
        if mass == 0.0:
            mass = 0.0  # normalize -0.0
        origin = getattr(inertial, "origin", None)
        pos = cls._require_finite_vector(
            [getattr(origin, axis, None) for axis in ("x", "y", "z")],
            "origin",
            size=3,
        )
        return mass, pos

    @staticmethod
    def _coerce_links(links: object) -> list:
        """Return the link list for a link iterable or a model with ``.links``.

        Raises:
            ValueError: If links (or a model's ``.links``) is None, a
                string/bytes/mapping, or otherwise not iterable.
        """
        candidate = links.links if hasattr(links, "links") else links  # type: ignore[attr-defined]
        if (
            candidate is None
            or isinstance(candidate, (str, bytes, Mapping))
            or not isinstance(candidate, Iterable)
        ):
            raise ValueError("links must be provided as an iterable of links")
        return list(candidate)

    @staticmethod
    def _coerce_support_link_names(
        support_link_names: object,
    ) -> list[str] | None:
        """Return support link names as a list, rejecting wrong types.

        Raises:
            ValueError: If names are a string/bytes/mapping, not iterable,
                or contain a non-string entry.
        """
        if support_link_names is None:
            return None
        if isinstance(support_link_names, (str, bytes, Mapping)) or not isinstance(
            support_link_names, Iterable
        ):
            raise ValueError("support_link_names must be an iterable of link names")
        names = list(support_link_names)
        if any(not isinstance(name, str) for name in names):
            raise ValueError("support_link_names must be an iterable of link names")
        return names

    @classmethod
    def _compute_center_of_mass(
        cls,
        links: Iterable[Link],
    ) -> tuple[np.ndarray, float] | None:
        """Compute overall center of mass from links with inertial data.

        Masses are scaled by the largest mass before weighting, so finite
        mass/position products cannot overflow float64 into NaN.

        Returns:
            Tuple of (com_array, total_mass) or None if no mass found.
            Raises ValueError when the total mass or COM is not finite.
        """
        inertials = (
            getattr(link, "inertial", None) for link in cls._coerce_links(links)
        )
        entries = [
            cls._inertial_mass_and_position(i) for i in inertials if i is not None
        ]
        total_mass = sum(mass for mass, _ in entries)
        if not math.isfinite(total_mass):
            raise ValueError("total mass overflows float64")
        if total_mass <= 0:
            return None
        m_max = max(mass for mass, _ in entries)
        weights = np.array([mass / m_max for mass, _ in entries])
        positions = np.array([pos for _, pos in entries])
        with np.errstate(over="ignore", invalid="ignore"):
            com = (weights @ positions) / weights.sum()
        if not np.all(np.isfinite(com)):
            raise ValueError("center of mass is not finite (float64 overflow)")
        return com, float(total_mass)

    @classmethod
    def _find_support_polygon(
        cls,
        links: list[Link],
        support_link_names: list[str] | None,
    ) -> tuple[list[tuple[float, float]], list[str] | None]:
        """Identify support links and extract their 2D positions.

        Returns:
            Tuple of (support_points, resolved_support_link_names).
        """
        if links is None:
            raise ValueError("links must be provided")
        links = cls._coerce_links(links)
        support_link_names = cls._coerce_support_link_names(support_link_names)

        # Validate every inertial origin through the shared rule so a bad
        # coordinate raises a typed ValueError instead of leaking TypeError
        # or being silently dropped by a NaN comparison.
        positioned_links: list[tuple[str, np.ndarray]] = []
        for link in links:
            inertial = getattr(link, "inertial", None)
            if inertial is None:
                continue
            _mass, pos = cls._inertial_mass_and_position(inertial)
            name = getattr(link, "name", None)
            if not isinstance(name, str):
                raise ValueError("link must have a name")
            positioned_links.append((name, pos))

        if support_link_names is None and positioned_links:
            min_z = min(float(pos[2]) for _name, pos in positioned_links)
            support_link_names = [
                name
                for name, pos in positioned_links
                if abs(float(pos[2]) - min_z) < 0.1
            ]

        support_points: list[tuple[float, float]] = [
            (float(pos[0]), float(pos[1]))
            for name, pos in positioned_links
            if name in (support_link_names or [])
        ]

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
        # Scale coordinates by their largest magnitude so dot/norm on
        # 1e200-scale supports cannot overflow; the decision is made in
        # scaled units and only the reported margin is rescaled.
        com_xy_arr = np.asarray(com_xy, dtype=float)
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
        scaled_distance = float(self._distance_to_polygon_edge(scaled_com, segment))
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
        support_polygon: list[tuple[float, float]] | None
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
        links = self._coerce_links(links)
        # Validate support names even for an empty model (fail closed).
        self._coerce_support_link_names(support_link_names)
        if not links:
            return StabilityResult(
                is_stable=False,
                center_of_mass=(0.0, 0.0, 0.0),
            )
        return self._stability_from_com(
            links, self._compute_center_of_mass(links), support_link_names
        )

    def _stability_from_com(
        self,
        links: list[Link],
        com_result: tuple[np.ndarray, float] | None,
        support_link_names: list[str] | None,
    ) -> StabilityResult:
        """Stability analysis from an already computed ``(com, total_mass)``."""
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
        links = self._coerce_links(links)
        result = CollisionCheckResult(has_self_intersection=False)
        collision_spheres = []

        # Extract bounding spheres for each collision geometry
        for link in links:
            collision = getattr(link, "collision", None)
            if collision is not None:
                center, radius = self._collision_sphere(collision)
                name = getattr(link, "name", None)
                if not isinstance(name, str):
                    raise ValueError("link must have a name")
                collision_spheres.append((name, center, radius))

        # Check pairwise distances
        for i, (name1, center1, radius1) in enumerate(collision_spheres):
            for _j, (name2, center2, radius2) in enumerate(collision_spheres[i + 1 :]):
                with np.errstate(over="ignore", invalid="ignore"):
                    distance = float(np.linalg.norm(center1 - center2))
                    min_separation = float(distance - radius1 - radius2)
                if not math.isfinite(min_separation):
                    raise ValueError(
                        "collision geometry overflow: non-finite separation"
                    )

                result.min_separation = min(
                    result.min_separation, float(min_separation)
                )

                if min_separation < 0:
                    result.has_self_intersection = True
                    result.penetration_pairs.append((name1, name2))
                    # Approximate contact point (overflow-safe midpoint form)
                    with np.errstate(over="ignore", invalid="ignore"):
                        contact = center1 + (center2 - center1) / 2
                    result.contact_points.append(tuple(contact.tolist()))

        return result

    @classmethod
    def _collision_sphere(cls, collision: object) -> tuple[np.ndarray, float]:
        """Return a bounding sphere ``(center, radius)``; ValueError if not finite."""
        origin = getattr(collision, "origin", None)
        center = cls._require_finite_vector(
            [getattr(origin, axis, None) for axis in ("x", "y", "z")],
            "collision origin",
            size=3,
        )
        geom: Any = getattr(collision, "geometry", None)
        if hasattr(geom, "radius"):
            radius = cls._require_finite_number(geom.radius, "collision radius")
        elif hasattr(geom, "size"):
            extents = cls._require_finite_vector(geom.size, "collision size")
            if extents.size == 0:
                raise ValueError("collision size must have finite components")
            if np.any(extents < 0.0):
                raise ValueError("collision size must be non-negative")
            radius = float(extents.max()) / 2
        else:
            radius = 0.1  # Default
        if radius < 0.0:
            raise ValueError("collision radius must be non-negative")
        return center, radius

    def _check_link_inertia(
        self, result: PhysicsValidationResult, name: str, inertial: object
    ) -> None:
        """Validate one link's mass/inertia coupling into *result*.

        Any tensor attribute present means all six are validated (fail
        closed). A massless link must carry exactly zero inertia; a massive
        link must have a positive-definite tensor.
        """
        mass, _ = self._inertial_mass_and_position(inertial)
        if not any(hasattr(inertial, comp) for comp in _INERTIA_COMPONENTS):
            return
        tensor = self._build_inertia_tensor(inertial)
        if mass == 0.0:
            lower_nonzero = any(
                hasattr(inertial, lower)
                and self._require_finite_number(getattr(inertial, lower), lower) != 0.0
                for _upper, lower in _ASYMMETRIC_INERTIA_PAIRS
            )
            if lower_nonzero or np.any(tensor != 0.0):
                result.is_valid = False
                result.errors.append(
                    f"Link {name} is massless but has non-zero inertia"
                )
            return
        inertia_result = self.validate_inertia_tensor(
            cast("Inertia", inertial), component=name
        )
        result.inertia_results[name] = inertia_result
        if not inertia_result.is_valid:
            result.is_valid = False
            result.errors.extend(inertia_result.errors)
        result.warnings.extend(inertia_result.warnings)

    def validate_physics(
        self,
        links: Iterable[Link],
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
            ValueError: If a link's mass, origin or any present inertia tensor
                component is bool, non-numeric or non-finite, a mass is
                negative, or the total mass / COM overflows float64.
        """
        if links is None:
            raise ValueError("links must be provided")
        links = self._coerce_links(
            links
        )  # materialize once: generators read repeatedly
        result = PhysicsValidationResult(is_valid=True)

        for link in links:
            inertial = getattr(link, "inertial", None)
            if inertial is not None:
                self._check_link_inertia(
                    result, getattr(link, "name", "unknown"), inertial
                )

        com_result = self._compute_center_of_mass(links)
        if com_result is not None:
            com, result.total_mass = com_result
            result.center_of_mass = tuple(com.tolist())

        # Stability analysis (reuses the COM computed above)
        if check_stability:
            result.stability = self._stability_from_com(links, com_result, None)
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
        # Scale by the largest magnitude first so the ray-cast products
        # cannot overflow on 1e200-scale coordinates (scale-invariant).
        raw = [(float(point[0]), float(point[1]))] + [
            (float(px), float(py)) for px, py in polygon
        ]
        scale = max(max(abs(v) for v in pair) for pair in raw)
        if scale == 0.0 or not math.isfinite(scale):
            return False
        x, y = float(point[0]) / scale, float(point[1]) / scale
        scaled = [(px / scale, py / scale) for px, py in polygon]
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

    @staticmethod
    def _distance_to_polygon_edge(
        point: np.ndarray,
        polygon: list[tuple[float, float]],
    ) -> float:
        """Compute minimum distance from point to polygon edge."""
        if point is None:
            raise ValueError("point must be provided")
        if not polygon:
            return float("inf")
        # Scale by the largest magnitude first so dot products cannot
        # overflow on 1e200-scale coordinates; rescale only the result.
        pt = (float(point[0]), float(point[1]))
        poly = [(float(px), float(py)) for px, py in polygon]
        scale = max(
            max(abs(v) for v in pt), *(max(abs(v) for v in pair) for pair in poly)
        )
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
    "PhysicsValidator",
    "PhysicsValidationResult",
    "InertiaValidationResult",
    "StabilityResult",
    "CollisionCheckResult",
]
