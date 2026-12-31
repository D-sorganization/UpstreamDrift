"""Translational ellipsoids for a synthetic Drake prismatic chain."""

import numpy as np
import pytest

pytest.importorskip("pydrake.all")
from pydrake.all import MultibodyPlant, PrismaticJoint, SpatialInertia, UnitInertia

from src.engines.physics_engines.drake.python.src.manipulability import (
    DrakeManipulabilityAnalyzer,
    ManipulabilityResult,
)

pytestmark = pytest.mark.unit


def _metrics(final_axis: list[float] | None) -> list[ManipulabilityResult]:
    plant = MultibodyPlant(time_step=0.0)
    inertia = SpatialInertia(1.0, np.zeros(3), UnitInertia.SolidSphere(0.1))
    base = plant.AddRigidBody("fixed", inertia)
    plant.WeldFrames(plant.world_frame(), base.body_frame())
    parent = base.body_frame()
    for name, axis in (
        ("first", [1.0, 0.0, 0.0]),
        ("second", [0.6, 0.8, 0.0]),
        ("tip", final_axis),
    ):
        if axis is None:
            continue
        body = plant.AddRigidBody(name, inertia)
        plant.AddJoint(
            PrismaticJoint(name, parent, body.body_frame(), np.asarray(axis))
        )
        parent = body.body_frame()
    plant.Finalize()
    return DrakeManipulabilityAnalyzer(plant).compute_metrics(
        plant.CreateDefaultContext(), ["missing", "fixed", "first", "second", "tip"]
    )


def test_only_full_rank_bodies_have_reciprocal_force_axes() -> None:
    results = _metrics([0.0, 0.0, 1.0])
    assert [result.body_name for result in results] == ["tip"]
    tip = results[0]
    mobility, force = tip.mobility_ellipsoid, tip.force_ellipsoid
    assert mobility is not None and force is not None
    np.testing.assert_allclose(mobility.radii, np.sqrt([1.6, 1.0, 0.4]))
    np.testing.assert_allclose(mobility.radii * force.radii, np.ones(3))
    np.testing.assert_allclose(mobility.axes, force.axes)
    # Recover J J^T in Cartesian coordinates, independent of axis signs.
    gram = mobility.axes @ np.diag(mobility.radii**2) @ mobility.axes.T
    np.testing.assert_allclose(
        gram, np.array([[1.36, 0.48, 0], [0.48, 0.64, 0], [0, 0, 1]]), atol=1e-14
    )
    assert tip.condition_number == pytest.approx(2.0)
    assert tip.isotropy == pytest.approx(0.5)
    assert tip.manipulability_index == pytest.approx(0.8)


def test_two_available_velocities_cannot_span_three_dimensions() -> None:
    assert _metrics(None) == []


def test_three_coplanar_axes_do_not_create_a_force_ellipsoid() -> None:
    assert _metrics([0.0, 1.0, 0.0]) == []


def test_small_resolved_axis_is_not_inflated_for_display() -> None:
    results = _metrics([1.0, 0.0, 1e-6])
    tip = next(result for result in results if result.body_name == "tip")
    # The 3D volume is the absolute determinant of the normalized joint axes.
    assert tip.manipulability_index == pytest.approx(0.8e-6 / np.hypot(1.0, 1e-6))
    assert tip.condition_number > 1e6
