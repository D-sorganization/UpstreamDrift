"""Finite XY coordinate contract and support-polygon geometry (#16987, #16997).

The support polygon is the convex set a model can rest on. This module owns
the one coordinate contract every entry path shares, the polygon's support
state, and its containment/distance queries, so the model graph in
``model.py`` never re-derives what a valid coordinate or a verified hull is.

The finiteness, containment and distance rules are the shared ones from
``model_generation.core._support_geometry``; this module adds the support
state and the signed-margin composition, not a second copy of the geometry.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from src.shared.python.contracts import PreconditionError
from src.shared.python.model_generation.core._support_geometry import (
    distance_to_polygon_edge,
    point_in_polygon,
    require_finite_vector,
)

logger = logging.getLogger(__name__)

#: Signed area at or below this slack encloses nothing. The value matches
#: ``model_generation.core._support_geometry._DEGENERATE_SUPPORT_RTOL``; the
#: convention does not — there it bounds a scaled distance, here an area (#16997).
_DEGENERATE_SUPPORT_RTOL = 1e-12

#: Outside margins are reported as exactly this sentinel: the polygon says
#: "outside", never a precise distance it cannot vouch for (#16997).
_MAX_OUTSIDE_MARGIN = 1.0


class SupportState(StrEnum):
    """What the vertex set proves about support (#16997).

    ``DEGENERATE`` is a measured zero area; ``NO_VERIFIED_HULL`` is missing
    evidence (a hull that could not be computed). Neither supports anything,
    but they are different claims, so downstream code can tell a bad pose
    from a failed construction.
    """

    SUPPORTING = "supporting"
    DEGENERATE = "degenerate"
    NO_VERIFIED_HULL = "no_verified_hull"


def require_xy(value: object, *, role: str = "point") -> tuple[float, float]:
    """Return *value* as a finite (x, y) pair of plain floats.

    Contract (the one coordinate rule for construction and queries):

    - Precondition: *value* is a two-element iterable/array of real numbers
      (``int``, ``float`` or a NumPy real scalar). ``None``, strings/bytes,
      booleans, complex numbers, wrong lengths and NaN/±inf are refused rather
      than coerced (``bool`` is an ``int``; a numeric-looking string would
      coerce silently).
    - Postcondition: the result is exactly two finite Python floats.
    - On violation: raises :class:`PreconditionError` (a ``ValueError``) whose
      message names *role* and the refused value.
    """
    try:
        pair = require_finite_vector(value, role, size=2)
    except ValueError as exc:
        raise PreconditionError(str(exc), value) from exc
    return (float(pair[0]), float(pair[1]))


@dataclass
class SupportPolygon:
    """Represent the support polygon of the model.

    Contract:

    - Every vertex is a finite (x, y) pair per :func:`require_xy`; they are
      stored as plain floats.
    - ``hull_verified`` is False only when a hull could not be computed. Such
      a polygon carries no vertices: an unverified hull is not a vertex set.
    - :attr:`state` names the three cases (supporting, degenerate, no verified
      hull) instead of encoding "no evidence" as a zero area.
    - :meth:`contains` is the closed set (the boundary is inside) and is
      exactly the non-negative sign of :meth:`distance_to_edge`.
    - :meth:`distance_to_edge` is the signed margin: ``>= 0`` inside (``0`` on
      the boundary), negative outside, clamped to ``-1.0``. The sign is the
      single edge rule both queries share.
    """

    vertices: list[tuple[float, float]]  # (x, y) coordinates of vertices
    hull_verified: bool = True

    def __post_init__(self) -> None:
        """Validate the vertex set once, through the shared coordinate rule."""
        if isinstance(self.vertices, (str, bytes)) or not isinstance(
            self.vertices, Iterable
        ):
            raise PreconditionError(
                "support polygon vertices must be an iterable of (x, y) pairs",
                self.vertices,
            )
        self.vertices = [
            require_xy(vertex, role="support polygon vertex")
            for vertex in self.vertices
        ]
        if not self.hull_verified and self.vertices:
            raise PreconditionError(
                "an unverified hull cannot carry vertices", self.vertices
            )

    @property
    def state(self) -> SupportState:
        """Classify the vertex set; queries ask this instead of re-deriving it."""
        if not self.hull_verified:
            return SupportState.NO_VERIFIED_HULL
        if len(self.vertices) < 3 or not self._encloses_area():
            return SupportState.DEGENERATE
        return SupportState.SUPPORTING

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
        return 0.5 * abs(twice_area) > _DEGENERATE_SUPPORT_RTOL

    def contains(self, point: tuple[float, float]) -> bool:
        """Check if a point is inside the support polygon.

        The boundary counts as inside. The verdict is exactly
        ``distance_to_edge(point) >= 0.0``: both queries share one edge rule,
        so they cannot classify a point differently (#16997).

        Precondition: *point* is a finite (x, y) pair per :func:`require_xy`;
        a non-finite point raises ``PreconditionError`` instead of being
        classified. A polygon with no area (or no verified hull) supports
        nothing.
        """
        return self.distance_to_edge(point) >= 0.0

    def distance_to_edge(self, point: tuple[float, float]) -> float:
        """Return the signed margin of *point* against the polygon boundary.

        Positive inside (exactly ``0.0`` on the boundary) and the fixed
        ``-1.0`` sentinel outside: an outside point is clamped to
        :data:`_MAX_OUTSIDE_MARGIN`, so the polygon never implies a precise
        outside distance. A degenerate polygon or one with no verified hull
        has no margin to report and returns ``-1.0`` (fail closed).

        The boundary belongs to the closed set: a point whose unsigned
        distance is exactly zero is contained even when the parity walk
        grazes an edge. A point that is only approximately on the boundary in
        floating point reads outside, and both queries agree on that.

        Precondition: *point* is a finite (x, y) pair per :func:`require_xy`.
        """
        xy = require_xy(point, role="point")
        if self.state is not SupportState.SUPPORTING:
            return -_MAX_OUTSIDE_MARGIN
        point_array = np.array(xy, dtype=float)
        distance = distance_to_polygon_edge(point_array, self.vertices)
        if distance == 0.0 or point_in_polygon(point_array, self.vertices):
            return distance
        return -_MAX_OUTSIDE_MARGIN

    @classmethod
    def from_points(cls, points: Iterable[object]) -> SupportPolygon:
        """Build the convex hull of *points* through the same coordinate rule.

        Every point is validated by :func:`require_xy` before NumPy or Qhull
        sees it. A hull that Qhull rejects yields a polygon in the
        ``NO_VERIFIED_HULL`` state (no vertices), never the raw unordered
        points and never a claim of zero physical area.
        """
        if isinstance(points, (str, bytes)) or not isinstance(points, Iterable):
            raise PreconditionError(
                "support points must be an iterable of (x, y) pairs", points
            )
        vertices = [require_xy(point, role="support point") for point in points]
        if len(vertices) < 3:
            return cls(vertices)

        points_array = np.array(vertices)
        try:
            hull = ConvexHull(points_array)
        except (KeyError, ValueError, TypeError, QhullError) as exc:
            # QhullError is a RuntimeError, so it was not covered before (#16987).
            # A refused hull is missing evidence, not a measured zero area, and
            # Qhull also refuses precision-failing sets that enclose area, so
            # the discarded footprint is logged rather than silently dropped.
            logger.warning(
                "support hull unavailable for points %s (%s: %s); "
                "reporting NO_VERIFIED_HULL",
                vertices,
                type(exc).__name__,
                exc,
            )
            return cls([], hull_verified=False)
        hull_vertices = points_array[hull.vertices]
        return cls([(float(x), float(y)) for x, y in hull_vertices])
