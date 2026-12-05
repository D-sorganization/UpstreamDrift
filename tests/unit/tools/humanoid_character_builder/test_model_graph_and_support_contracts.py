"""Graph and support-polygon contracts on ``core/model.py`` (#16190, Tools #6216).

* A cyclic joint graph made ``get_global_transforms`` loop forever.
* A NaN point was classified as inside the support polygon with an infinite
  stability margin, because every NaN cross product compares false.
"""

from __future__ import annotations

import pytest
from humanoid_character_builder.core.model import (
    GeneratedJoint,
    GeneratedLink,
    HumanoidModel,
    SupportPolygon,
)
from humanoid_character_builder.mesh.inertia_calculator import InertiaResult
from humanoid_character_builder.validation.physics_validator import PhysicsValidator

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

    with pytest.raises(ValueError, match="point must be finite"):
        polygon.contains(point)
    with pytest.raises(ValueError, match="point must be finite"):
        polygon.distance_to_edge(point)


def test_non_finite_vertices_are_rejected() -> None:
    with pytest.raises(ValueError, match="vertices must be finite"):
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
