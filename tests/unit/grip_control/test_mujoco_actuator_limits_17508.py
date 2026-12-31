"""Verify the clamp against compiled actuators, including the actual force output."""

from typing import Any

import pytest

from src.shared.python.grip_control import (
    BuiltGrip,
    GripClampConfig,
    MappingSegmentForceProvider,
    MujocoFingerClampController,
)
from src.shared.python.grip_spec import GripSpec

pytestmark = pytest.mark.unit


@pytest.fixture
def model() -> Any:
    mj = pytest.importorskip("mujoco")
    return mj.MjModel.from_xml_string("""
        <mujoco>
          <worldbody>
            <body><joint name="slide" type="slide"/><geom type="sphere" size=".01"/></body>
          </worldbody>
          <actuator>
            <general joint="slide" gainprm="2"/>
            <motor joint="slide"/>
            <motor joint="slide" forcerange="-3 3" ctrlrange="-4 4"/>
          </actuator>
        </mujoco>
    """)


@pytest.fixture
def controller() -> MujocoFingerClampController:
    provider = MappingSegmentForceProvider({"index": 5.0})
    clamp = MujocoFingerClampController(GripClampConfig(force_provider=provider))
    clamp.reset(GripSpec(), BuiltGrip(("index", "thumb")))
    return clamp


@pytest.mark.parametrize(("control", "expected"), [(8.0, 5.0), (-2.0, 0.0), (1.0, 2.0)])
def test_compiled_force_limits(
    model: Any, controller: MujocoFingerClampController, control: float, expected: float
) -> None:
    import mujoco

    ranges = controller.configure_actuators(model, {"index": 0, "thumb": 1})
    data = mujoco.MjData(model)
    data.ctrl[:] = [control, 12.0, -8.0]
    mujoco.mj_forward(model, data)
    assert data.actuator_force.tolist() == pytest.approx([expected, 12.0, -3.0])
    assert ranges == {"index": (0.0, 5.0), "thumb": (0.0, float("inf"))}
    assert model.actuator_forcelimited.tolist() == [True, False, True]
    assert model.actuator_ctrllimited.tolist() == [True, False, True]
    assert model.actuator_ctrlrange[0].tolist() == [0.0, 5.0]
    assert model.actuator_ctrlrange[2].tolist() == [-4.0, 4.0]


@pytest.mark.parametrize("bad_id", [0, 3, -1, True])
def test_reject_bad_mapping_before_writing(
    model: Any, controller: MujocoFingerClampController, bad_id: int
) -> None:
    before = _snapshot(model)
    with pytest.raises(ValueError, match="actuator"):
        controller.configure_actuators(model, {"index": 0, "thumb": bad_id})
    assert _snapshot(model) == before


def _snapshot(model: Any) -> list[bytes]:
    return [
        array.tobytes()
        for array in (
            model.actuator_forcerange,
            model.actuator_ctrlrange,
            model.actuator_forcelimited,
            model.actuator_ctrllimited,
        )
    ]


def test_finite_limit_requires_enforcement_flags(
    controller: MujocoFingerClampController,
) -> None:
    class RangeOnly:
        actuator_forcerange = [[0.0, 0.0]]
        actuator_ctrlrange = [[0.0, 0.0]]

    with pytest.raises(ValueError, match="limited"):
        controller.configure_actuators(RangeOnly(), {"index": 0})
    assert RangeOnly.actuator_forcerange == [[0.0, 0.0]]
    assert RangeOnly.actuator_ctrlrange == [[0.0, 0.0]]


def test_unlimited_provider_preserves_motor_limits(
    model: Any, controller: MujocoFingerClampController
) -> None:
    before = _snapshot(model)
    controller.configure_actuators(model, {"thumb": 2})
    assert _snapshot(model) == before
