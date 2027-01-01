"""Graph and support-polygon contracts on ``core/model.py`` (#16190, Tools #6216).

* A cyclic joint graph made ``get_global_transforms`` loop forever.
* A NaN point was classified as inside the support polygon with an infinite
  stability margin, because every NaN cross product compares false.

#16987 adds the degenerate-support contracts: a collinear or coincident vertex
set encloses no area and must read as unsupported, vertices must be real
numbers, and a Qhull-rejecting footprint must degrade to a typed verdict.
"""

from __future__ import annotations

import logging
import math

import humanoid_character_builder.core.support_polygon as support_polygon_module
import numpy as np
import pytest
from humanoid_character_builder.core.model import (
    GeneratedJoint,
    GeneratedLink,
    HumanoidModel,
    SupportPolygon,
)
from humanoid_character_builder.core.support_polygon import (
    HullFailure,
    SupportState,
)
from humanoid_character_builder.mesh.inertia_calculator import InertiaResult
from humanoid_character_builder.validation.physics_validator import PhysicsValidator
from scipy.spatial import QhullError
from src.shared.python.contracts import PreconditionError

pytestmark = pytest.mark.unit

NAN = float("nan")
SQUARE = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
FOOT_BOX = {"type": "box", "size": (0.3, 0.1, 0.05)}


def _link(name: str, mass: float = 1.0) -> GeneratedLink:
    return GeneratedLink(
        name=name,
        mass=mass,
        inertia=InertiaResult.create_default(1.0),
        visual_geometry=FOOT_BOX if "foot" in name else {},
        collision_geometry=None,
        origin_xyz=(0.0, 0.0, 0.0),
        origin_rpy=(0.0, 0.0, 0.0),
    )


def _joint(parent: str, child: str, index: int) -> GeneratedJoint:
    zero, z_axis = (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    xyz = (0.1 * index, 0.0, -0.5)
    name = f"{parent}_to_{child}"
    return GeneratedJoint(name, "fixed", parent, child, xyz, zero, z_axis, None, {})


def _model(edges: list[tuple[str, str]], mass: float = 1.0) -> HumanoidModel:
    links = {name: _link(name, mass) for edge in edges for name in edge}
    joints = [_joint(p, c, i) for i, (p, c) in enumerate(edges)]
    return HumanoidModel(links, joints, root_link_name="pelvis")


def _single_point_foot_link(name: str) -> GeneratedLink:
    """Foot link without geometry: its footprint is its origin point alone."""
    return GeneratedLink(
        name=name,
        mass=1.0,
        inertia=InertiaResult.create_default(1.0),
        visual_geometry={},
        collision_geometry=None,
        origin_xyz=(0.0, 0.0, 0.0),
        origin_rpy=(0.0, 0.0, 0.0),
    )


def _collinear_foot_model() -> HumanoidModel:
    """Three foot links whose footprint points are all collinear (y == 0)."""
    edges = [
        ("pelvis", "left_foot"),
        ("pelvis", "right_foot"),
        ("left_foot", "third_foot"),
    ]
    links = {
        name: (_single_point_foot_link(name) if "foot" in name else _link(name))
        for edge in edges
        for name in edge
    }
    joints = [_joint(p, c, i) for i, (p, c) in enumerate(edges)]
    return HumanoidModel(links, joints, root_link_name="pelvis")


@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    "edges",
    [
        [("pelvis", "thigh"), ("thigh", "pelvis")],
        [("pelvis", "thigh"), ("thigh", "shin"), ("shin", "thigh")],
        [("pelvis", "a"), ("pelvis", "b"), ("a", "shin"), ("b", "shin")],
    ],
    ids=["two_cycle", "three_cycle", "two_parents"],
)
def test_non_tree_joint_graph_fails_fast(edges: list[tuple[str, str]]) -> None:
    model = _model(edges)

    with pytest.raises(ValueError, match="not a tree"):
        model.get_global_transforms()
    with pytest.raises(ValueError, match="not a tree"):
        model.compute_center_of_mass()


def test_tree_joint_graph_still_resolves() -> None:
    model = _model([("pelvis", "left_foot"), ("pelvis", "right_foot")])

    assert set(model.get_global_transforms()) == {"pelvis", "left_foot", "right_foot"}


@pytest.mark.parametrize("point", [(NAN, 0.5), (0.5, NAN), (float("inf"), 0.5)])
def test_non_finite_point_is_never_supported(point: tuple[float, float]) -> None:
    polygon = SupportPolygon(SQUARE)

    with pytest.raises(PreconditionError, match="point must be a finite number"):
        polygon.contains(point)
    with pytest.raises(PreconditionError, match="point must be a finite number"):
        polygon.distance_to_edge(point)


def test_non_finite_vertices_are_rejected() -> None:
    with pytest.raises(
        PreconditionError, match="support polygon vertex must be a finite number"
    ):
        SupportPolygon([(0.0, 0.0), (1.0, 0.0), (NAN, 1.0)])


def test_finite_queries_keep_their_meaning() -> None:
    polygon = SupportPolygon(SQUARE)

    assert polygon.contains((0.5, 0.5))
    assert polygon.distance_to_edge((0.5, 0.25)) == pytest.approx(0.25)
    assert polygon.distance_to_edge((2.0, 2.0)) == -1.0


def test_nan_mass_model_is_not_reported_stable() -> None:
    # End to end: a NaN mass gives a NaN centre of mass, which must be
    # rejected rather than classified as supported with infinite margin.
    model = _model([("pelvis", "left_foot"), ("pelvis", "right_foot")], mass=NAN)

    with pytest.raises(ValueError, match="finite"):
        PhysicsValidator().check_static_stability(model)


@pytest.mark.parametrize(
    ("vertices", "point"),
    [
        ([(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)], (5.0, 0.0)),
        ([(1.5, -2.0)] * 3, (1.5, -2.0)),
        ([(1e6, 1e6), (1e6 + 1.0, 1e6), (1e6 + 2.0, 1e6)], (1e6 + 5.0, 1e6)),
        ([(0.0, 0.0), (1.0, 0.0), (0.5, 1e-13)], (0.5, 1e-14)),
    ],
    ids=["collinear", "coincident", "far_from_origin", "near_degenerate"],
)
def test_degenerate_polygon_supports_nothing(
    vertices: list[tuple[float, float]], point: tuple[float, float]
) -> None:
    """No area means no support, however the cross-product walk behaves (#16987).

    Pre-fix this fails for every id: the sign-of-cross-product walk sees no
    sign change on a collinear set, so ``contains`` returned True and
    ``distance_to_edge`` reported a positive margin (3.0 for the collinear id).
    """
    polygon = SupportPolygon(vertices)

    assert polygon.state is SupportState.DEGENERATE
    assert polygon.contains(point) is False
    assert polygon.distance_to_edge(point) < 0.0


def test_degenerate_rule_is_translation_invariant() -> None:
    """The area test scales with the vertex span, never with the origin (#16987).

    Pre-fix failure: the far-from-origin collinear set read as supported.
    """
    shift = 1e9
    thin = [(shift, shift), (shift + 1.0, shift), (shift + 0.5, shift + 1e-13)]
    supported = [
        (shift + x, shift + y)
        for x, y in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    ]

    assert SupportPolygon(thin).contains((shift + 0.5, shift)) is False
    assert SupportPolygon(supported).contains((shift + 0.5, shift + 0.5)) is True


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e6])
def test_square_verdicts_are_unchanged_by_scale(scale: float) -> None:
    """A real polygon keeps its verdict at every scale; thin is not degenerate.

    Evidence for the tolerance's scale-invariance only: this passes against the
    pre-fix code too, so it is a guard, not a failing-first test.
    """
    polygon = SupportPolygon([(scale * x, scale * y) for x, y in SQUARE])
    centre = (0.5 * scale, 0.5 * scale)

    assert polygon.contains(centre) is True
    assert polygon.distance_to_edge(centre) == pytest.approx(0.5 * scale, rel=1e-9)
    assert polygon.distance_to_edge((2.0 * scale, 2.0 * scale)) == -1.0


def test_thin_but_real_polygon_still_supports() -> None:
    """2e-6 of signed area is far above the 1e-12 slack, so it stays supported.

    Guard against over-rejection: passes pre-fix as well.
    """
    polygon = SupportPolygon([(0.0, 0.0), (1.0, 0.0), (0.5, 1e-6)])

    assert polygon.contains((0.5, 5e-7)) is True


def _thin_triangle(height: float) -> list[tuple[float, float]]:
    """A genuine triangle with base 1: its normalised area is ``height / 2``."""
    return [(0.0, 0.0), (1.0, 0.0), (0.5, height)]


@pytest.mark.parametrize(
    ("height", "expected"),
    [
        (math.nextafter(2e-12, 0.0), SupportState.DEGENERATE),
        (2e-12, SupportState.DEGENERATE),
        (math.nextafter(2e-12, math.inf), SupportState.SUPPORTING),
    ],
    ids=["just_below", "exactly_at", "just_above"],
)
def test_degeneracy_boundary_is_a_normalised_area(
    height: float, expected: SupportState
) -> None:
    """The 1e-12 slack bounds ``area / extent**2``, not twice the area.

    The triangle is non-collinear at every height (Qhull returns all three
    vertices), so the verdict is the area convention, not a failed hull.
    Exactly at the slack is not *above* it, hence DEGENERATE; the just-below
    and exactly-at rows are red against a twice-area comparison, which would
    call both SUPPORTING.
    """
    polygon = SupportPolygon(_thin_triangle(height))

    assert len(polygon.vertices) == 3
    assert polygon.state is expected


def test_degeneracy_boundary_is_exact_not_approximate() -> None:
    """The exactly-at row really sits on the boundary, to the last ulp.

    A boundary case that is only *near* the threshold tests nothing about the
    closed side: it would pass under ``>`` and ``>=`` alike. The measured
    normalised area of the thin triangle at height ``2e-12`` is asserted to
    equal the module's slack exactly, and the neighbouring floats are
    asserted strictly below and above it. The quad repeats the exact-boundary
    verdict on a four-vertex hull, so the rule is not a triangle-shoelace
    coincidence.
    """
    slack = support_polygon_module._DEGENERATE_SUPPORT_AREA_RTOL
    below = SupportPolygon(_thin_triangle(math.nextafter(2e-12, 0.0)))
    at = SupportPolygon(_thin_triangle(2e-12))
    above = SupportPolygon(_thin_triangle(math.nextafter(2e-12, math.inf)))
    quad = SupportPolygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1e-12), (0.0, 1e-12)])

    measured = support_polygon_module._normalised_area
    assert measured(below.vertices) < slack
    assert measured(at.vertices) == slack
    assert measured(above.vertices) > slack
    assert measured(quad.vertices) == slack
    assert len(quad.vertices) == 4
    assert at.state is SupportState.DEGENERATE
    assert quad.state is SupportState.DEGENERATE
    assert above.state is SupportState.SUPPORTING


@pytest.mark.parametrize(
    "vertex",
    [
        None,
        "0",
        (True, 0.0),
        (np.bool_(True), 0.0),
        (NAN, 0.0),
        (float("inf"), 0.0),
        (1 + 0j, 0.0),
        (0.0, 0.0, 0.0),
        (0.0,),
    ],
    ids=[
        "none",
        "numeric_string",
        "bool",
        "numpy_bool",
        "nan",
        "inf",
        "complex",
        "three_coordinates",
        "one_coordinate",
    ],
)
def test_direct_construction_refuses_malformed_coordinates(vertex: object) -> None:
    """Direct construction obeys the same coordinate contract as the factory.

    ``bool`` is an ``int`` subclass, a numeric-looking string coerces silently,
    and a wrong-length row would only fail later inside a query (#16987,
    #16997). Every entry path must refuse it here, with the contract error.
    """
    with pytest.raises(PreconditionError, match="support polygon vertex"):
        SupportPolygon([vertex, (1.0, 0.0), (0.0, 1.0)])  # type: ignore[list-item]


@pytest.mark.parametrize(
    "point",
    [None, "0", (True, 0.5), (NAN, 0.5), (float("inf"), 0.5), (0.5, 0.5, 0.5)],
    ids=["none", "numeric_string", "bool", "nan", "inf", "three_coordinates"],
)
def test_queries_refuse_malformed_coordinates(point: object) -> None:
    """Query points pass the same contract as construction (#16997)."""
    polygon = SupportPolygon(SQUARE)

    with pytest.raises(PreconditionError, match="point"):
        polygon.contains(point)  # type: ignore[arg-type]
    with pytest.raises(PreconditionError, match="point"):
        polygon.distance_to_edge(point)  # type: ignore[arg-type]


def test_numeric_vertex_types_are_accepted() -> None:
    """Integers, numpy scalars and floats stay valid vertices (guard)."""
    polygon = SupportPolygon([(0, 0), (np.int64(1), 0.0), (0.5, np.float64(1.0))])

    assert polygon.contains((0.5, 0.5)) is True


def test_winding_order_does_not_change_the_verdict() -> None:
    """The span must not depend on which vertex happens to be first (#16997).

    Pre-fix failure: the span was measured from ``vertices[0]``, so rotating
    the triangle to start at (5, 5e-12) halved it (and the degeneracy
    threshold with it) and the same polygon read supported in one order and
    unsupported in another.
    """
    vertices = [(0.0, 0.0), (10.0, 0.0), (5.0, 5e-12)]
    point = (5.0, 1e-12)
    rotations = [vertices[index:] + vertices[:index] for index in range(3)]
    orders = rotations + [list(reversed(order)) for order in rotations]

    verdicts = {SupportPolygon(order).contains(point) for order in orders}

    assert len(verdicts) == 1


@pytest.mark.parametrize(
    ("vertices", "point"),
    [
        ([(0.0, 0.0), (4.0, 0.0), (0.0, 3.0)], (1.0, 1.0)),
        (SQUARE, (0.5, 0.5)),
    ],
    ids=["triangle", "square"],
)
def test_genuine_polygon_is_supported(
    vertices: list[tuple[float, float]], point: tuple[float, float]
) -> None:
    """A well-conditioned polygon must stay supported (guard against over-rejection)."""
    polygon = SupportPolygon(vertices)

    assert polygon.contains(point) is True
    assert polygon.distance_to_edge(point) > 0.0


def test_large_but_finite_polygon_answers_consistently() -> None:
    """1e308-scale coordinates keep contains and distance on one rule (#16997).

    Pre-fix failure: the shoelace products and ``extent * extent`` both
    overflowed to inf, so ``inf > inf`` was False and a genuine square read as
    degenerate; the distance products overflowed to nan.
    """
    scale = 1e308
    polygon = SupportPolygon([(scale * x, scale * y) for x, y in SQUARE])
    centre = (0.5 * scale, 0.5 * scale)
    edge_midpoint = (scale, 0.5 * scale)
    just_outside = (math.nextafter(scale, math.inf), 0.5 * scale)

    assert polygon.contains(centre) is True
    assert polygon.distance_to_edge(centre) == 0.5 * scale
    assert polygon.contains(edge_midpoint) is True
    assert polygon.distance_to_edge(edge_midpoint) == 0.0
    assert polygon.contains(just_outside) is False
    assert polygon.distance_to_edge(just_outside) == -1.0


def test_boundary_is_closed_and_a_hair_outside_is_not() -> None:
    """The boundary is inside; the margin's sign is the shared verdict (#16997)."""
    polygon = SupportPolygon(SQUARE)
    boundary = (1.0, 0.5)
    outside = (1.0 + 1e-9, 0.5)

    assert polygon.contains(boundary) is True
    assert polygon.distance_to_edge(boundary) == 0.0
    assert polygon.contains(outside) is False
    assert polygon.distance_to_edge(outside) == -1.0


def test_thin_sliver_is_classified_the_same_by_both_queries() -> None:
    """A near-degenerate sliver above the area slack keeps one verdict (#16997)."""
    sliver = SupportPolygon([(0.0, 0.0), (1.0, 0.0), (0.5, 1e-6)])

    for point, expected in [
        ((0.5, 2.5e-7), True),
        ((0.5, 0.0), True),
        ((0.5, -2.5e-7), False),
        ((0.5, 1.5e-6), False),
    ]:
        assert sliver.contains(point) is expected, point
        assert (sliver.distance_to_edge(point) >= 0.0) is expected, point


def test_vertex_order_does_not_change_the_one_edge_rule() -> None:
    """Rotating or reversing the vertices changes neither query (#16997).

    Ordered, explicit expectations (not tolerance): every edge becomes the
    first edge in some order, so a contains/distance pair with different edge
    rules would disagree on at least one row.
    """
    triangle = [(0.0, 0.0), (4.0, 0.0), (2.0, 3.0)]
    cases = [
        ((2.0, 0.75), True),  # inside, nearest edge is the base
        ((3.0, 1.5), True),  # exactly on the right edge
        ((1.0, 1.0), True),  # inside, nearest edge is the left edge
        ((2.0, -0.5), False),  # below the base
        ((2.0, 3.5), False),  # beyond the apex
        ((4.5, 0.0), False),  # beyond a vertex, on the base line
    ]
    rotations = [triangle[index:] + triangle[:index] for index in range(3)]
    orders = rotations + [list(reversed(order)) for order in rotations]

    for order in orders:
        polygon = SupportPolygon(order)
        for point, expected in cases:
            assert polygon.contains(point) is expected, (order, point)
            assert (polygon.distance_to_edge(point) >= 0.0) is expected, (
                order,
                point,
            )


@pytest.mark.parametrize(
    "points",
    [
        [(NAN, 0.0), (1.0, 0.0), (0.0, 1.0)],
        [(float("inf"), 0.0), (1.0, 0.0), (0.0, 1.0)],
        [(True, 0.0), (1.0, 0.0), (0.0, 1.0)],
        [(np.bool_(True), 0.0), (1.0, 0.0), (0.0, 1.0)],
        [("0", 0.0), (1.0, 0.0), (0.0, 1.0)],
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
        [(0.0,), (1.0, 0.0), (0.0, 1.0)],
    ],
    ids=[
        "nan",
        "inf",
        "bool",
        "numpy_bool",
        "numeric_string",
        "three_coordinates",
        "one_coordinate",
    ],
)
def test_malformed_support_points_are_refused(points: list[object]) -> None:
    """Coordinates are screened before NumPy or Qhull can coerce them (#16997).

    Pre-fix failure: a bool row hulled as 1.0, a 3-coordinate row hulled as a
    3D simplex and came back as a "2D" polygon, and the rest raised a bare
    ValueError/TypeError from a later stage instead of the contract error.
    """
    model = _model([("pelvis", "left_foot"), ("pelvis", "right_foot")])

    with pytest.raises(PreconditionError):
        model._create_support_polygon_from_points(points)  # type: ignore[arg-type]


def test_forced_hull_failure_is_no_verified_hull(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refusing hull yields no support, not the raw unordered points (#16997).

    The data stays a genuine square and only the hull call is forced to fail,
    so the control proves the guard rather than the data.

    Pre-fix failure: the ``except`` returned ``SupportPolygon(points)`` with the
    raw square, so ``contains`` answered True from a point set that was never a
    hull.
    """

    def _refuse_hull(_points: np.ndarray) -> None:
        raise QhullError("forced hull failure")

    monkeypatch.setattr(support_polygon_module, "ConvexHull", _refuse_hull)
    model = _model([("pelvis", "left_foot"), ("pelvis", "right_foot")])

    polygon = model._create_support_polygon_from_points(SQUARE)

    assert polygon.vertices == ()
    assert polygon.state is SupportState.NO_VERIFIED_HULL
    assert polygon.contains((0.5, 0.5)) is False
    assert polygon.distance_to_edge((0.5, 0.5)) == -1.0


def test_no_verified_hull_is_not_a_zero_area_polygon() -> None:
    """Missing evidence and a measured flat area are different, named states.

    A failed hull must not masquerade as a physically flat support set: the
    first says "we could not decide", the second says "we measured an area at
    or below the numerical slack". Both support nothing, but downstream code
    acts on them differently.
    """
    unverified = SupportPolygon([], hull_verified=False)
    zero_area = SupportPolygon([])

    assert unverified.state is SupportState.NO_VERIFIED_HULL
    assert zero_area.state is SupportState.DEGENERATE
    assert unverified.state is not zero_area.state
    assert unverified.contains((0.0, 0.0)) is False
    assert zero_area.contains((0.0, 0.0)) is False

    with pytest.raises(PreconditionError, match="unverified hull"):
        SupportPolygon([(0.0, 0.0)], hull_verified=False)


def test_collinear_feet_give_a_typed_verdict() -> None:
    """A degenerate footprint must yield ``is_stable is False``, not a raise.

    Pre-fix failure: ``QhullError`` is a ``RuntimeError``, outside the
    ``except (KeyError, ValueError, TypeError)`` in
    ``_create_support_polygon_from_points``, so the whole check aborted with a
    Qhull traceback instead of a ``StabilityResult``.
    """
    result = PhysicsValidator().check_static_stability(_collinear_foot_model())

    assert result.is_stable is False
    assert result.margin == -1.0
    assert result.tipping_angle == 0.0
    assert result.support_state is SupportState.DEGENERATE
    assert result.hull_failure is None


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (QhullError("forced hull failure"), HullFailure.QHULL_REJECTED),
        (ValueError("forced bad points"), HullFailure.INVALID_POINTS),
        (TypeError("forced bad points"), HullFailure.INVALID_POINTS),
        (KeyError("forced bad points"), HullFailure.INVALID_POINTS),
    ],
    ids=["qhull", "value", "type", "key"],
)
def test_hull_failure_reason_is_typed(
    monkeypatch: pytest.MonkeyPatch, error: Exception, expected: HullFailure
) -> None:
    """A discarded hull carries its reason; it is not an anonymous empty list.

    Pre-fix failure: ``hull_failure`` did not exist, so a Qhull rejection and
    a deliberately declared unsupported polygon were indistinguishable.
    """

    def _refuse_hull(_points: np.ndarray) -> None:
        raise error

    monkeypatch.setattr(support_polygon_module, "ConvexHull", _refuse_hull)

    polygon = SupportPolygon.from_points(SQUARE)

    assert polygon.vertices == ()
    assert polygon.state is SupportState.NO_VERIFIED_HULL
    assert polygon.hull_failure is expected


def test_declared_unverified_hull_is_not_a_discarded_one() -> None:
    """A caller's deliberate "unsupported" has its own reason, not a Qhull one."""
    declared = SupportPolygon([], hull_verified=False)
    discarded = SupportPolygon(
        [], hull_verified=False, hull_failure=HullFailure.QHULL_REJECTED
    )

    assert declared.hull_failure is HullFailure.NOT_ATTEMPTED
    assert discarded.hull_failure is HullFailure.QHULL_REJECTED
    assert declared.hull_failure is not discarded.hull_failure


def test_static_stability_surfaces_the_hull_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stability consumer carries "dropped evidence" to its caller.

    Pre-fix failure: ``StabilityResult`` had no state, so a forced hull
    failure and a truly flat footprint both reported only
    ``is_stable=False, margin=-1.0``.
    """

    def _refuse_hull(_points: np.ndarray) -> None:
        raise QhullError("forced hull failure")

    monkeypatch.setattr(support_polygon_module, "ConvexHull", _refuse_hull)
    model = _model([("pelvis", "left_foot"), ("pelvis", "right_foot")])

    result = PhysicsValidator().check_static_stability(model)

    assert result.is_stable is False
    assert result.support_state is SupportState.NO_VERIFIED_HULL
    assert result.hull_failure is HullFailure.QHULL_REJECTED


def test_static_stability_tells_unverified_hull_from_degenerate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two different facts must not read the same downstream (#16997).

    Both results are unsupported with the same margin, so the shared
    ``is_stable``/``margin`` fields cannot distinguish them; the state and the
    typed failure must. A measured flat area is a bad pose, a dropped hull is
    missing evidence.
    """

    def _refuse_hull(_points: np.ndarray) -> None:
        raise QhullError("forced hull failure")

    monkeypatch.setattr(support_polygon_module, "ConvexHull", _refuse_hull)
    model = _model([("pelvis", "left_foot"), ("pelvis", "right_foot")])
    unverified = PhysicsValidator().check_static_stability(model)
    degenerate = PhysicsValidator().check_static_stability(_collinear_foot_model())

    assert unverified.is_stable is degenerate.is_stable is False
    assert unverified.margin == degenerate.margin == -1.0
    assert unverified.support_state is SupportState.NO_VERIFIED_HULL
    assert degenerate.support_state is SupportState.DEGENERATE
    assert unverified.hull_failure is HullFailure.QHULL_REJECTED
    assert degenerate.hull_failure is None


def test_direct_construction_is_the_hull_builder() -> None:
    """An unordered set with an interior point cannot masquerade as a polygon.

    Pre-fix failure: direct construction kept all five rows, including the
    interior point, in the caller's order.
    """
    polygon = SupportPolygon(
        [(1.0, 1.0), (0.0, 0.0), (0.5, 0.5), (1.0, 0.0), (0.0, 1.0)]
    )

    assert set(polygon.vertices) == {(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)}
    assert polygon.state is SupportState.SUPPORTING
    assert polygon.contains((0.5, 0.5)) is True


def test_direct_construction_orders_a_self_intersecting_set() -> None:
    """A bowtie order is stored as its convex hull, so shoelace area is real.

    Pre-fix failure: the stored order was the caller's bowtie, whose shoelace
    area is zero even though the four points span the unit square.
    """
    polygon = SupportPolygon([(0.0, 0.0), (1.0, 1.0), (1.0, 0.0), (0.0, 1.0)])

    twice_area = 0.0
    for index, (x1, y1) in enumerate(polygon.vertices):
        x2, y2 = polygon.vertices[(index + 1) % len(polygon.vertices)]
        twice_area += x1 * y2 - x2 * y1

    assert abs(twice_area) / 2.0 == pytest.approx(1.0)
    assert polygon.state is SupportState.SUPPORTING


def test_direct_construction_stores_a_convex_counter_clockwise_hull() -> None:
    """The stored order is convex and counter-clockwise, even for a concave input.

    Guard: the hull builder already guaranteed this before the immutability
    change. It is pinned here because the docstring now states convexity as a
    construction postcondition, and a stored order that is not convex would
    make the shoelace area meaningless.
    """
    concave = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 0.25), (0.0, 1.0)]

    polygon = SupportPolygon(concave)

    assert set(polygon.vertices) == {(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)}
    for index, (x1, y1) in enumerate(polygon.vertices):
        x2, y2 = polygon.vertices[(index + 1) % len(polygon.vertices)]
        x3, y3 = polygon.vertices[(index + 2) % len(polygon.vertices)]
        cross = (x2 - x1) * (y3 - y2) - (y2 - y1) * (x3 - x2)
        assert cross > 0.0


def test_direct_construction_cannot_be_mutated_into_an_invalid_polygon() -> None:
    """A validated polygon is immutable, in place and by rebinding (#16997).

    Pre-fix failure: ``vertices`` was a plain list, so a caller could append
    or overwrite a vertex after construction and keep a "validated" object
    whose stored set was never validated (and whose shoelace order was gone).
    """
    polygon = SupportPolygon(SQUARE)

    with pytest.raises(TypeError):
        polygon.vertices[0] = (2.0, 2.0)  # type: ignore[index]
    with pytest.raises((AttributeError, TypeError)):
        polygon.vertices = [(2.0, 2.0)]  # type: ignore[misc]

    assert set(polygon.vertices) == set(SQUARE)


def test_construction_refuses_a_non_typed_hull_failure() -> None:
    """The failure field carries a HullFailure, not an arbitrary string.

    Pre-fix failure: any value was accepted, so a plain string could stand in
    for a typed reason and downstream ``is`` comparisons silently missed it.
    """
    with pytest.raises(PreconditionError, match="hull_failure"):
        SupportPolygon([], hull_verified=False, hull_failure="qhull_rejected")  # type: ignore[arg-type]


def test_construction_refuses_a_non_bool_hull_verified() -> None:
    """The verified flag is a bool, not any truthy value.

    Pre-fix failure: ``1`` was accepted and coerced by truthiness, so the
    polygon's own record of how it was built was not type-checked.
    """
    with pytest.raises(PreconditionError, match="hull_verified"):
        SupportPolygon([], hull_verified=1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("height", "expected_state"),
    [
        (1.9e-12, SupportState.DEGENERATE),
        (2.1e-12, SupportState.SUPPORTING),
    ],
)
def test_degenerate_slack_compares_area_not_twice_area(
    height: float, expected_state: SupportState
) -> None:
    """The 1e-12 slack bounds the (signed) area, not twice the area (#16997).

    A triangle on a unit base with height ``h`` has area ``h / 2`` (extent 1),
    so ``h = 1.9e-12`` sits below the slack and must read degenerate while
    ``h = 2.1e-12`` sits above it and must support. Comparing the shoelace
    double area against the slack admits the first case permissively.
    """
    polygon = SupportPolygon([(0.0, 0.0), (1.0, 0.0), (0.5, height)])

    assert polygon.state is expected_state
    assert polygon.contains((0.5, height / 3.0)) is (
        expected_state is SupportState.SUPPORTING
    )


def test_collinear_hull_rejection_is_a_measured_degeneracy() -> None:
    """A flat set Qhull refuses is DEGENERATE, not missing evidence.

    The rank probe answers for a numerically flat set (second singular value
    at or below ``_COLLINEAR_RANK_RTOL`` times the first, per
    :func:`_spans_area`), so a Qhull refusal on it is a measurement, not
    "we could not decide". This pins the conflict resolution against the
    earlier expectation of ``NO_VERIFIED_HULL`` for a collinear point set.
    """
    polygon = SupportPolygon.from_points([(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)])

    assert polygon.state is SupportState.DEGENERATE
    assert polygon.hull_failure is None


def test_rank_probe_answering_flat_is_measured_not_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refused hull on a set the probe *can* call flat stays DEGENERATE.

    Counterpart to :func:`test_svd_rank_probe_failure_is_typed_unverified`:
    both inject the same Qhull refusal, and only the rank probe's answer
    differs. An answered probe is a conclusion — a numerical rank decision at
    ``_COLLINEAR_RANK_RTOL``, not a proof of exact collinearity — and the
    vertex set is kept as a canonical flat list the area rule reads, so the
    polygon must not be filed under missing evidence; unanswerable is not an
    answer.
    """

    def _refuse_hull(_points: np.ndarray) -> None:
        raise QhullError("nearly singular")

    monkeypatch.setattr(support_polygon_module, "ConvexHull", _refuse_hull)

    polygon = SupportPolygon.from_points([(0.0, 0.0), (2.0, 0.0), (1.0, 0.0)])

    assert polygon.state is SupportState.DEGENERATE
    assert polygon.hull_verified is True
    assert polygon.hull_failure is None
    assert polygon.vertices == ((0.0, 0.0), (1.0, 0.0), (2.0, 0.0))
    assert polygon.contains((1.0, 0.0)) is False
    assert polygon.distance_to_edge((1.0, 0.0)) == -1.0


def test_svd_rank_probe_failure_is_typed_unverified(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A rank probe that cannot run yields a typed unverified polygon, not a raise.

    NumPy reports a non-converging SVD with ``LinAlgError``. That is missing
    evidence: the polygon must be ``NO_VERIFIED_HULL`` carrying its own
    :class:`HullFailure`, never ``DEGENERATE`` (which asserts the vertex set
    encloses no area) and never an exception (which leaves the caller nothing
    to act on). Construction always returns a value.

    Pre-fix failure: ``LinAlgError`` escaped ``SupportPolygon.from_points``, so
    a static-stability check aborted with a NumPy traceback instead of
    returning a ``StabilityResult``.
    """

    def _refuse_hull(_points: np.ndarray) -> None:
        raise QhullError("nearly singular")

    def _refuse_probe(*_args: object, **_kwargs: object) -> np.ndarray:
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(support_polygon_module, "ConvexHull", _refuse_hull)
    monkeypatch.setattr(support_polygon_module.np.linalg, "svd", _refuse_probe)
    with caplog.at_level(logging.WARNING, logger=support_polygon_module.__name__):
        polygon = SupportPolygon.from_points([(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)])

    assert polygon.state is SupportState.NO_VERIFIED_HULL
    assert polygon.hull_verified is False
    assert polygon.hull_failure is HullFailure.RANK_PROBE_FAILED
    assert polygon.vertices == ()
    assert polygon.contains((0.0, 0.0)) is False
    assert polygon.distance_to_edge((0.0, 0.0)) == -1.0

    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 1
    message = messages[0]
    assert "reason=rank_probe_failed" in message
    assert "points=3" in message
    assert len(message) < 120
    assert "converge" not in message and "SVD" not in message


def test_static_stability_reports_a_failed_rank_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The consumer distinguishes an unanswerable probe from a flat footprint.

    Three unsupported cases must stay three: Qhull rejecting a set that spans
    area, the rank probe failing, and a genuinely flat pose. Only the last is
    ``DEGENERATE``; the probe failure is missing evidence with its own typed
    reason, and the check returns a result instead of raising.
    """

    def _refuse_hull(_points: np.ndarray) -> None:
        raise QhullError("nearly singular")

    def _refuse_probe(*_args: object, **_kwargs: object) -> np.ndarray:
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(support_polygon_module, "ConvexHull", _refuse_hull)
    monkeypatch.setattr(support_polygon_module.np.linalg, "svd", _refuse_probe)
    model = _model([("pelvis", "left_foot"), ("pelvis", "right_foot")])

    probe_failed = PhysicsValidator().check_static_stability(model)
    monkeypatch.undo()
    flat_pose = PhysicsValidator().check_static_stability(_collinear_foot_model())

    assert probe_failed.is_stable is flat_pose.is_stable is False
    assert probe_failed.margin == flat_pose.margin == -1.0
    assert probe_failed.support_state is SupportState.NO_VERIFIED_HULL
    assert probe_failed.hull_failure is HullFailure.RANK_PROBE_FAILED
    assert flat_pose.support_state is SupportState.DEGENERATE
    assert flat_pose.hull_failure is None


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (QhullError("forced hull failure " + "x" * 1000), "qhull_rejected"),
        (ValueError("forced bad points " + "y" * 1000), "invalid_points"),
    ],
    ids=["qhull", "value"],
)
def test_failed_hull_logs_a_typed_bounded_reason(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    error: Exception,
    reason: str,
) -> None:
    """A discarded hull is loud, typed and bounded (#16997).

    Qhull also refuses precision-failing sets whose hull does enclose area,
    so the empty NO_VERIFIED_HULL result must leave a diagnostic instead of
    reading identically to a deliberately unsupported polygon. The line names
    the typed reason and the point count only: no coordinates and no raw
    solver text, so the log cannot leak a footprint or grow with it.

    Pre-fix failure: the line embedded up to 200 characters of the exception
    text and no typed reason, so the two failure kinds read the same and the
    message depended on the solver's wording.
    """

    def _refuse_hull(_points: np.ndarray) -> None:
        raise error

    monkeypatch.setattr(support_polygon_module, "ConvexHull", _refuse_hull)
    with caplog.at_level(logging.WARNING, logger=support_polygon_module.__name__):
        polygon = SupportPolygon.from_points(SQUARE)

    assert polygon.state is SupportState.NO_VERIFIED_HULL
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 1
    message = messages[0]
    assert f"reason={reason}" in message
    assert "points=4" in message
    assert "forced" not in message
    assert "xxxx" not in message and "yyyy" not in message
    raw_text = str(error)
    assert raw_text not in message and repr(error) not in message
    # The pre-fix line embedded ``str(error)[:200]``: the truncation window
    # itself must be absent, not just the text beyond it.
    assert raw_text[:200] not in message
    assert "QhullError" not in message and "ValueError" not in message
    assert "0.0" not in message and "1.0" not in message
    assert len(message) < 120
    assert all(len(message) < 400 for message in messages)


@pytest.mark.parametrize(
    "vertex",
    [
        None,
        "0",
        ("0", 0.0),
        (True, 0.0),
        (np.bool_(True), 0.0),
        (1j, 0.0),
        (None, 0.0),
        np.array([True, False]),
    ],
    ids=[
        "none",
        "str",
        "str_item",
        "bool",
        "numpy_bool",
        "complex",
        "none_item",
        "arr",
    ],
)
def test_non_real_coordinates_raise_type_error(vertex: object) -> None:
    """A wrong coordinate type is a ``TypeError`` and still a contract error."""
    with pytest.raises(TypeError, match="support polygon vertex") as caught:
        SupportPolygon([vertex, (1.0, 0.0), (0.0, 1.0)])  # type: ignore[list-item]
    assert isinstance(caught.value, PreconditionError)


@pytest.mark.parametrize(
    "vertex",
    [(NAN, 0.0), (float("inf"), 0.0), (1.0,), (1.0, 2.0, 3.0)],
    ids=["nan", "inf", "one", "three"],
)
def test_wrong_coordinate_values_are_not_type_errors(vertex: object) -> None:
    """Non-finite values and wrong lengths stay value errors."""
    with pytest.raises(PreconditionError) as caught:
        SupportPolygon([vertex, (1.0, 0.0), (0.0, 1.0)])  # type: ignore[list-item]
    assert not isinstance(caught.value, TypeError)


def test_generator_vertex_is_consumed_once() -> None:
    """The type check must not exhaust a one-shot coordinate iterable."""
    vertex = (value for value in (0.0, 0.0))
    polygon = SupportPolygon([vertex, (1.0, 0.0), (0.0, 1.0)])  # type: ignore[list-item]
    assert polygon.vertices[0] == (0.0, 0.0)
