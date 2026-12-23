"""Finite XY coordinate contract and support-polygon geometry (#16987, #16997).

The support polygon is the convex set a model can rest on. This module owns
the one coordinate contract every entry path shares, the polygon's support
state, and its containment/distance queries, so the model graph in
``model.py`` never re-derives what a valid coordinate or a verified hull is.

The finiteness, containment and distance rules are the shared ones from
``model_generation.core._support_geometry``; this module adds the support
state, the hull-ordering precondition and the signed-margin composition, not
a second copy of the geometry.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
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

#: Relative *area* slack for the normalised support polygon: the compared
#: quantity is ``area / extent**2`` (dimensionless), where ``extent`` is the
#: larger bounding-box span, and a vertex set at or below it encloses nothing.
#: Only the *number* matches
#: ``model_generation.core._support_geometry._DEGENERATE_SUPPORT_RTOL``: there
#: it is a dimensionless distance slack multiplied by a length in
#: ``degenerate_stability``, and that module's ``hull_polygon`` uses an SVD
#: singular-value ratio instead. The conventions are not shared (#16997).
_DEGENERATE_SUPPORT_AREA_RTOL = 1e-12

#: Numerical-rank slack for the post-Qhull collinearity fallback: the same
#: rank rule as ``_support_geometry.hull_polygon``, applied to
#: coordinate-scaled points so 1e308-scale vertices cannot overflow the SVD.
#: The compared quantity is the second over the first singular value of the
#: centred coordinate matrix, so crossing it is a *rank* decision made under
#: this tolerance — never a proof that the points are exactly collinear.
_COLLINEAR_RANK_RTOL = 1e-12

#: Outside margins are reported as exactly this sentinel: the polygon says
#: "outside", never a precise distance it cannot vouch for (#16997).
_MAX_OUTSIDE_MARGIN = 1.0


class SupportState(StrEnum):
    """What the vertex set proves about support (#16997).

    ``DEGENERATE`` is a measured area at or below the numerical slack
    :data:`_DEGENERATE_SUPPORT_AREA_RTOL` — a decision under a tolerance, not a
    proof that the area is exactly zero. ``NO_VERIFIED_HULL`` is missing
    evidence (a hull that could not be computed, or a flatness probe that could
    not run). Neither supports anything, but they are different claims, so
    downstream code can tell a bad pose from a failed construction.
    """

    SUPPORTING = "supporting"
    DEGENERATE = "degenerate"
    NO_VERIFIED_HULL = "no_verified_hull"


class HullFailure(StrEnum):
    """Why a :class:`SupportPolygon` carries no verified hull (#16997).

    ``NOT_ATTEMPTED`` is a caller-declared unverified polygon: nothing was
    discarded. ``QHULL_REJECTED`` and ``INVALID_POINTS`` mean a hull was
    attempted and its result was dropped; the polygon stays unsupported, but
    the caller can now tell that drop apart from a deliberate declaration.
    ``RANK_PROBE_FAILED`` is the weaker claim of all: the hull was refused and
    the fallback that would have classified the set could not run, so neither
    an area nor a degeneracy is known.
    """

    NOT_ATTEMPTED = "not_attempted"
    QHULL_REJECTED = "qhull_rejected"
    INVALID_POINTS = "invalid_points"
    RANK_PROBE_FAILED = "rank_probe_failed"


class CoordinateTypeError(PreconditionError, TypeError):
    """A coordinate of the wrong type, not merely a bad value (#16987).

    Also a :class:`PreconditionError`, so existing contract handlers still
    catch it.
    """


_REAL_TYPES = (int, float, np.integer, np.floating)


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
      message names *role* and the refused value. A wrong type (``None``,
      string, bool, complex) raises its :class:`CoordinateTypeError` subclass,
      which is also a ``TypeError``.
    """
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise CoordinateTypeError(f"{role} must be a pair of real numbers", value)
    value = tuple(value)
    if any(
        isinstance(item, bool) or not isinstance(item, _REAL_TYPES) for item in value
    ):
        raise CoordinateTypeError(f"{role} must be a pair of real numbers", value)
    try:
        pair = require_finite_vector(value, role, size=2)
    except ValueError as exc:
        raise PreconditionError(str(exc), value) from exc
    return (float(pair[0]), float(pair[1]))


def _normalised_area(vertices: Sequence[tuple[float, float]]) -> float:
    """Return ``area / extent**2`` for *vertices*.

    ``extent`` is the larger bounding-box span. Coordinates are rescaled by
    their largest magnitude and re-centred on the bounding box first, so no
    product can overflow for large-but-finite vertices, and the ratio is
    invariant under translation and uniform scale.
    """
    if len(vertices) < 3:
        return 0.0
    scale = max(max(abs(x), abs(y)) for x, y in vertices)
    if scale == 0.0:
        return 0.0
    scaled = [(x / scale, y / scale) for x, y in vertices]
    min_x = min(x for x, _ in scaled)
    min_y = min(y for _, y in scaled)
    extent = max(
        max(x for x, _ in scaled) - min_x,
        max(y for _, y in scaled) - min_y,
    )
    if extent == 0.0:
        return 0.0
    normalised = [((x - min_x) / extent, (y - min_y) / extent) for x, y in scaled]
    twice_area = 0.0
    for index, (x1, y1) in enumerate(normalised):
        x2, y2 = normalised[(index + 1) % len(normalised)]
        twice_area += x1 * y2 - x2 * y1
    return abs(twice_area) / 2.0


def _spans_area(points: np.ndarray) -> bool:
    """True when *points* have two-dimensional rank (not collinear/coincident).

    *points* must already be coordinate-scaled to magnitude at most one; the
    SVD then cannot overflow.

    This is a tolerance-based numerical rank, not an exact collinearity
    test: the singular values of the centred coordinates are taken and the set
    is flat — it does *not* span area — when the second is at most
    ``_COLLINEAR_RANK_RTOL`` times the first (the ratio rule of
    ``model_generation.core._support_geometry.hull_polygon``, 1e-12 there);
    above that slack the set spans area. "Rank deficient" here always means
    "below the numerical tolerance", never "exactly singular".

    Raises:
        np.linalg.LinAlgError: when the SVD does not converge, so no rank
            answer exists. Callers must treat that as missing evidence, never
            as a flat set: :func:`_verified_hull` maps it to
            :attr:`HullFailure.RANK_PROBE_FAILED`.
    """
    distinct = np.unique(points, axis=0)
    if len(distinct) < 3:
        return False
    centred = distinct - distinct[0]
    singular = np.linalg.svd(centred, compute_uv=False)
    return bool(singular[0] > 0.0 and singular[1] > _COLLINEAR_RANK_RTOL * singular[0])


def _verified_hull(
    vertices: list[tuple[float, float]],
) -> tuple[list[tuple[float, float]], HullFailure | None]:
    """Return the ordered hull of *vertices*, or a typed failure.

    Postcondition: a success is an ordered (counter-clockwise) convex vertex
    list. A ``QhullError`` is split by what the fallback can measure: when the
    numerical rank probe answers "flat" (second singular value at or below
    ``_COLLINEAR_RANK_RTOL`` times the first, per :func:`_spans_area` — a
    tolerance-bound rank loss, not exact collinearity), the canonical (sorted,
    unique) flat list is kept with no failure, because the probe reached an
    answer; when the probe cannot run, or it reports full rank while Qhull
    still refused, the result is ``([], failure)``. No documented Qhull or
    rank-probe failure escapes this function as an exception.
    """
    if len(vertices) < 3:
        return vertices, None
    points = np.array(vertices, dtype=float)
    scale = float(np.max(np.abs(points)))
    scaled = points if scale == 0.0 else points / scale
    try:
        hull = ConvexHull(scaled)
    except QhullError:
        try:
            spans = _spans_area(scaled)
        except np.linalg.LinAlgError:
            logger.warning(
                "support hull unavailable: reason=%s points=%d",
                HullFailure.RANK_PROBE_FAILED.value,
                len(vertices),
            )
            return [], HullFailure.RANK_PROBE_FAILED
        if not spans:
            unique = np.unique(points, axis=0)
            return [(float(x), float(y)) for x, y in unique], None
        logger.warning(
            "support hull unavailable: reason=%s points=%d",
            HullFailure.QHULL_REJECTED.value,
            len(vertices),
        )
        return [], HullFailure.QHULL_REJECTED
    except (KeyError, ValueError, TypeError):
        logger.warning(
            "support hull unavailable: reason=%s points=%d",
            HullFailure.INVALID_POINTS.value,
            len(vertices),
        )
        return [], HullFailure.INVALID_POINTS
    return [(float(points[i][0]), float(points[i][1])) for i in hull.vertices], None


@dataclass(frozen=True)
class SupportPolygon:
    """Represent the support polygon of the model.

    Contract:

    - Every vertex is a finite (x, y) pair per :func:`require_xy`; the stored
      vertex sequence is immutable (a tuple, on a frozen value object), so a
      validated polygon cannot be mutated into an unvalidated one.
    - Construction is the hull builder: direct construction and
      :meth:`from_points` both validate coordinates and then store the
      ordered (counter-clockwise) convex hull of the validated vertices.
      Convexity and counter-clockwise order are postconditions of
      construction, not preconditions the caller must establish: an
      unordered, concave or self-intersecting point set cannot masquerade as
      a polygon. Fewer than three vertices are kept as given (there is
      nothing to order).
    - ``hull_verified`` is False only when a hull was attempted and could not
      be computed. Such a polygon carries no vertices: an unverified hull is
      not a vertex set. ``hull_failure`` names why, so a discarded hull never
      looks like a caller's deliberate "unsupported".
    - :attr:`state` names the three cases (supporting, degenerate, no verified
      hull) instead of encoding "no evidence" as a zero area.
    - :meth:`contains` is the closed set (the boundary is inside) and is
      exactly the non-negative sign of :meth:`distance_to_edge`.
    - :meth:`distance_to_edge` is the signed margin: ``>= 0`` inside (``0`` on
      the boundary), negative outside, clamped to ``-1.0``. The sign is the
      single edge rule both queries share.
    """

    vertices: Sequence[tuple[float, float]]  # (x, y) coordinates of vertices
    hull_verified: bool = True
    hull_failure: HullFailure | None = None

    def __post_init__(self) -> None:
        """Validate the vertex set, then normalise it to its convex hull.

        Postconditions: ``vertices`` is a tuple holding the ordered convex
        hull, the canonical sorted flat sequence for a set the rank probe
        called numerically flat, or empty for an unverified hull;
        ``hull_failure`` is a :class:`HullFailure` exactly when no hull was
        verified.
        """
        if not isinstance(self.hull_verified, bool):
            raise PreconditionError("hull_verified must be a bool", self.hull_verified)
        if self.hull_failure is not None and not isinstance(
            self.hull_failure, HullFailure
        ):
            raise PreconditionError(
                "hull_failure must be a HullFailure or None", self.hull_failure
            )
        if isinstance(self.vertices, (str, bytes)) or not isinstance(
            self.vertices, Iterable
        ):
            raise PreconditionError(
                "support polygon vertices must be an iterable of (x, y) pairs",
                self.vertices,
            )
        vertices = [
            require_xy(vertex, role="support polygon vertex")
            for vertex in self.vertices
        ]
        if not self.hull_verified:
            if vertices:
                raise PreconditionError(
                    "an unverified hull cannot carry vertices", vertices
                )
            object.__setattr__(self, "vertices", ())
            if self.hull_failure is None:
                object.__setattr__(self, "hull_failure", HullFailure.NOT_ATTEMPTED)
            return
        if self.hull_failure is not None:
            raise PreconditionError(
                "a verified hull cannot carry a hull failure", self.hull_failure
            )
        hull, failure = _verified_hull(vertices)
        object.__setattr__(self, "vertices", tuple(hull))
        if failure is not None:
            object.__setattr__(self, "hull_verified", False)
            object.__setattr__(self, "hull_failure", failure)

    @property
    def state(self) -> SupportState:
        """Classify the vertex set; queries ask this instead of re-deriving it."""
        if not self.hull_verified:
            return SupportState.NO_VERIFIED_HULL
        if len(self.vertices) < 3 or not self._encloses_area():
            return SupportState.DEGENERATE
        return SupportState.SUPPORTING

    def _encloses_area(self) -> bool:
        """True only when the normalised area exceeds the degenerate slack.

        The boundary is in area units: the compared quantity is
        ``area / extent**2`` (see :data:`_DEGENERATE_SUPPORT_AREA_RTOL`), not
        twice the area and not a distance. The vertices are already an
        ordered hull by construction, so the shoelace sum is their area.
        """
        return _normalised_area(self.vertices) > _DEGENERATE_SUPPORT_AREA_RTOL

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
        vertices = list(self.vertices)
        distance = distance_to_polygon_edge(point_array, vertices)
        if distance == 0.0 or point_in_polygon(point_array, vertices):
            return distance
        return -_MAX_OUTSIDE_MARGIN

    @classmethod
    def from_points(cls, points: Iterable[object]) -> SupportPolygon:
        """Build the support polygon of *points* through the shared contract.

        Every point is validated by :func:`require_xy` before NumPy or Qhull
        sees it. The constructor then owns the one hull rule, so this factory
        and direct construction cannot disagree. A hull that Qhull rejects
        yields either a numerically flat vertex set in the ``DEGENERATE``
        state (the rank probe answered, under
        :data:`_COLLINEAR_RANK_RTOL` — a numerical rank loss, not exact
        collinearity) or a polygon in the ``NO_VERIFIED_HULL`` state carrying a
        typed :class:`HullFailure`. Never the raw unordered points, and never a
        claim of zero physical area that nothing measured.
        """
        if isinstance(points, (str, bytes)) or not isinstance(points, Iterable):
            raise PreconditionError(
                "support points must be an iterable of (x, y) pairs", points
            )
        vertices = [require_xy(point, role="support point") for point in points]
        return cls(vertices)
