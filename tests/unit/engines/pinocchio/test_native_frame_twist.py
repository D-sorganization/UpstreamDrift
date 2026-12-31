"""Physical frame twists from nonzero native Pinocchio Jacobians."""

import numpy as np
import pytest

pin = pytest.importorskip("pinocchio")
from src.engines.physics_engines.pinocchio.python.pinocchio_screw_kinematics import (
    PinocchioScrewKinematics,
)

pytestmark = [pytest.mark.unit, pytest.mark.requires_pinocchio]


def _analyzer(*, slide: bool = False) -> PinocchioScrewKinematics:
    model = pin.Model()
    parent = 0
    if slide:
        parent = model.addJoint(parent, pin.JointModelPZ(), pin.SE3.Identity(), "lift")
    pivot = model.addJoint(parent, pin.JointModelRZ(), pin.SE3.Identity(), "pivot")
    offset = pin.SE3(np.eye(3), np.array([1.0, 0.0, 0.0]))
    model.addFrame(pin.Frame("tip", pivot, 0, offset, pin.FrameType.OP_FRAME))
    return PinocchioScrewKinematics(model, model.createData())


def test_single_hinge_at_a_metre_offset() -> None:
    analyzer = _analyzer()
    twist = analyzer.compute_twist(np.zeros(1), np.array([2.0]), "tip")
    np.testing.assert_allclose(twist.angular, [0.0, 0.0, 2.0])
    np.testing.assert_allclose(twist.linear, [0.0, 2.0, 0.0])
    np.testing.assert_allclose(twist.reference_point, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(
        analyzer.compute_screw_axis(twist).axis_point, np.zeros(3), atol=1e-12
    )


@pytest.mark.parametrize(
    ("frame", "linear", "point"),
    [
        ("LOCAL_WORLD_ALIGNED", [-2.0, 0.0, 3.0], [0.0, 1.0, 0.5]),
        ("LOCAL", [0.0, 2.0, 3.0], [0.0, 0.0, 0.0]),
        ("WORLD", [0.0, 0.0, 3.0], [0.0, 0.0, 0.0]),
    ],
)
def test_spinning_lift_uses_the_selected_axes_and_origin(
    frame: str,
    linear: list[float],
    point: list[float],
) -> None:
    analyzer = _analyzer(slide=True)
    twist = analyzer.compute_twist(
        np.array([0.5, np.pi / 2]),
        np.array([3.0, 2.0]),
        "tip",
        getattr(pin.ReferenceFrame, frame),
    )
    np.testing.assert_allclose(twist.angular, [0.0, 0.0, 2.0], atol=1e-12)
    np.testing.assert_allclose(twist.linear, linear, atol=1e-12)
    np.testing.assert_allclose(twist.reference_point, point, atol=1e-12)
    assert analyzer.compute_screw_axis(twist).pitch == pytest.approx(1.5)
