"""Independent physical pendulum oracle for ADR-0062, run in the four-SDK lane."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.slow

URDF = """<robot name="rotor"><link name="world"/>
<link name="bob"><inertial><origin xyz="0.5 0 0"/><mass value="2"/>
<inertia ixx="0.1" iyy="0.1" izz="0.1" ixy="0" ixz="0" iyz="0"/>
</inertial></link>
<joint name="hinge" type="revolute"><parent link="world"/><child link="bob"/>
<axis xyz="0 1 0"/><limit lower="-3" upper="3" effort="100" velocity="10"/></joint>
<transmission name="motor"><type>transmission_interface/SimpleTransmission</type>
<joint name="hinge"/><actuator name="drive"/></transmission></robot>"""

MJCF = """<mujoco><worldbody><body><joint name="hinge" axis="0 1 0"/>
<inertial mass="2" pos=".5 0 0" diaginertia=".1 .1 .1"/>
</body></worldbody><actuator><motor joint="hinge"/></actuator></mujoco>"""


def _opensim(path: Path) -> Any:
    import opensim as os
    from src.engines.physics_engines.opensim.python.opensim_physics_engine import (
        OpenSimPhysicsEngine,
    )

    model = os.Model()
    model.setGravity(os.Vec3(0, 0, -9.81))
    bob = os.Body("bob", 2, os.Vec3(0.5, 0, 0), os.Inertia(0.1, 0.1, 0.1))
    rotation = os.Vec3(-np.pi / 2, 0, 0)
    hinge = os.PinJoint(
        "hinge", model.getGround(), os.Vec3(0), rotation, bob, os.Vec3(0), rotation
    )
    hinge.updCoordinate().setName("theta")
    model.addBody(bob)
    model.addJoint(hinge)
    drive = os.CoordinateActuator("theta")
    drive.setOptimalForce(1)
    model.addForce(drive)
    model.finalizeConnections()
    model.printToXML(str(path))
    engine = OpenSimPhysicsEngine()
    engine.load_from_path(str(path))
    return engine


def _engine(name: str, path: Path) -> Any:
    if name == "opensim":
        return _opensim(path)
    if name == "myosuite":
        from myosuite.physics.mj_sim_scene import DMSimScene
        from src.engines.physics_engines.myosuite.python.myosuite_physics_engine import (
            MyoSuitePhysicsEngine,
        )

        myo = MyoSuitePhysicsEngine()
        myo.sim = DMSimScene(MJCF)
        return myo
    if name == "drake":
        from src.engines.physics_engines.drake.python.drake_physics_engine import (
            DrakePhysicsEngine,
        )

        engine = DrakePhysicsEngine(time_step=0.0)
    else:
        from src.engines.physics_engines.pinocchio.python.pinocchio_physics_engine import (
            PinocchioPhysicsEngine,
        )

        engine = PinocchioPhysicsEngine()
    engine.load_from_string(URDF, "urdf")
    return engine


@pytest.mark.parametrize("name", ["pinocchio", "drake", "opensim", "myosuite"])
def test_control_under_gravity(name: str, tmp_path: Path) -> None:
    engine = _engine(name, tmp_path / "rotor.osim")
    before = np.copy(engine.get_state())
    inertia = 0.1 + 2 * 0.5**2
    q, v = np.array([0.37]), np.array([-0.7])
    for torque in (0.0, -2.4, 1.3):
        a = engine.compute_zvcf_v2(q, v, np.array([torque]))
        np.testing.assert_allclose(a, [torque / inertia], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(engine.get_state(), before)
    with pytest.warns(DeprecationWarning, match="ADR-0062"):
        baseline = engine.compute_zvcf(q)
    np.testing.assert_allclose(baseline, 9.81 * np.cos(q) / inertia, atol=1e-12, rtol=0)
    for invalid in ([True], [np.nan], [[0.0]]):
        with pytest.raises(ValueError):
            engine.compute_zvcf_v2(q, v, invalid)

    np.testing.assert_array_equal(engine.get_state(), before)


def test_stateful_drive_rejected(tmp_path: Path) -> None:
    from myosuite.physics.mj_sim_scene import DMSimScene
    from src.shared.python.engine_core.zvcf_adapter import ZvcfUnsupportedError

    engine = _engine("myosuite", tmp_path)
    engine.sim = DMSimScene(MJCF.replace("<motor ", '<general dyntype="filter" '))
    with pytest.raises(ZvcfUnsupportedError):
        engine.compute_zvcf_v2(np.zeros(1), np.zeros(1), np.ones(1))
