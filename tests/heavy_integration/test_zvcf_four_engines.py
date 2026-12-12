"""Independent physical pendulum oracle for ADR-0062, run in the four-SDK lane."""

from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.slow

URDF = """<robot name="rotor"><link name="world"/>
<link name="bob"><inertial><origin xyz="0.5 0 0"/><mass value="2"/>
<inertia ixx="0.1" iyy="0.1" izz="0.1" ixy="0" ixz="0" iyz="0"/>
</inertial></link><joint name="hinge" type="revolute"><parent link="world"/><child link="bob"/>
<axis xyz="0 1 0"/><limit lower="-3" upper="3" effort="100" velocity="10"/></joint>
<transmission name="motor"><type>transmission_interface/SimpleTransmission</type>
<joint name="hinge"/><actuator name="drive"/></transmission></robot>"""

MJCF = """<mujoco><worldbody><body><joint name="hinge" axis="0 1 0"/>
<inertial mass="2" pos=".5 0 0" diaginertia=".1 .1 .1"/>
</body></worldbody><actuator><motor joint="hinge"/></actuator></mujoco>"""

URDF_2DOF = """<robot name="two_link"><link name="world"/>
<link name="upper"><inertial><origin xyz="0.25 0 0"/><mass value="1"/>
<inertia ixx="0.03" iyy="0.03" izz="0.03" ixy="0" ixz="0" iyz="0"/>
</inertial></link><joint name="shoulder" type="revolute"><parent link="world"/>
<child link="upper"/><axis xyz="0 1 0"/>
<limit lower="-3" upper="3" effort="100" velocity="10"/></joint>
<link name="forearm"><inertial><origin xyz="0.25 0 0"/><mass value="1"/>
<inertia ixx="0.03" iyy="0.03" izz="0.03" ixy="0" ixz="0" iyz="0"/>
</inertial></link><joint name="elbow" type="revolute"><parent link="upper"/>
<child link="forearm"/><origin xyz="0.5 0 0"/><axis xyz="0 1 0"/>
<limit lower="-3" upper="3" effort="100" velocity="10"/></joint>
<transmission name="shoulder_motor"><type>transmission_interface/SimpleTransmission</type>
<joint name="shoulder"/><actuator name="shoulder_drive"/></transmission>
<transmission name="elbow_motor"><type>transmission_interface/SimpleTransmission</type>
<joint name="elbow"/><actuator name="elbow_drive"/></transmission></robot>"""

MJCF_2DOF = """<mujoco><worldbody><body><joint name="shoulder" axis="0 1 0"/>
<inertial mass="1" pos=".25 0 0" diaginertia=".03 .03 .03"/>
<body pos=".5 0 0"><joint name="elbow" axis="0 1 0"/>
<inertial mass="1" pos=".25 0 0" diaginertia=".03 .03 .03"/>
</body></body></worldbody><actuator><motor joint="shoulder"/>
<motor joint="elbow"/></actuator></mujoco>"""


def _require_sdk(name: str) -> None:
    """Skip, never fail, when an optional engine SDK is absent (#16596)."""
    if name == "opensim":
        from tests.helpers.opensim_support import require_opensim

        require_opensim()
    elif name == "myosuite":
        pytest.importorskip("myosuite.physics.mj_sim_scene")
    elif name == "drake":
        pytest.importorskip("pydrake")
    else:
        pytest.importorskip("pinocchio")


def _opensim(path: Path) -> None:
    from tests.helpers.opensim_support import require_opensim

    os = require_opensim()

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


def _opensim_two_link(path: Path) -> None:
    from tests.helpers.opensim_support import require_opensim

    os = require_opensim()

    model = os.Model()
    model.setGravity(os.Vec3(0, 0, -9.81))
    rotation = os.Vec3(-np.pi / 2, 0, 0)
    upper = os.Body("upper", 1, os.Vec3(0, 0, -0.25), os.Inertia(0.03, 0.03, 0.03))
    forearm = os.Body("forearm", 1, os.Vec3(0, 0, -0.25), os.Inertia(0.03, 0.03, 0.03))
    shoulder = os.PinJoint(
        "shoulder", model.getGround(), os.Vec3(0), rotation, upper, os.Vec3(0), rotation
    )
    shoulder.updCoordinate().setName("shoulder")
    elbow = os.PinJoint(
        "elbow", upper, os.Vec3(0, 0, -0.5), rotation, forearm, os.Vec3(0), rotation
    )
    elbow.updCoordinate().setName("elbow")
    model.addBody(upper)
    model.addBody(forearm)
    model.addJoint(shoulder)
    model.addJoint(elbow)
    for coordinate in ("shoulder", "elbow"):
        drive = os.CoordinateActuator(coordinate)
        drive.setOptimalForce(1)
        model.addForce(drive)
    model.finalizeConnections()
    model.printToXML(str(path))


def _engine_two_link(name: str, path: Path) -> Any:
    _require_sdk(name)
    if name == "opensim":
        _opensim_two_link(path)
    factory = import_module(f"src.engines.physics_engines.{name}").Engine
    engine = factory(time_step=0.0) if name == "drake" else factory()
    if name == "opensim":
        engine.load_from_path(str(path))
    elif name == "myosuite":
        DMSimScene = pytest.importorskip("myosuite.physics.mj_sim_scene").DMSimScene

        engine.sim = DMSimScene(MJCF_2DOF)
    else:
        engine.load_from_string(URDF_2DOF, "urdf")
    return engine


def _engine(name: str, path: Path) -> Any:
    _require_sdk(name)
    if name == "opensim":
        _opensim(path)
    factory = import_module(f"src.engines.physics_engines.{name}").Engine
    engine = factory(time_step=0.0) if name == "drake" else factory()
    if name == "opensim":
        engine.load_from_path(str(path))
    elif name == "myosuite":
        DMSimScene = pytest.importorskip("myosuite.physics.mj_sim_scene").DMSimScene

        engine.sim = DMSimScene(MJCF)
    else:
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


@pytest.mark.parametrize("name", ["pinocchio", "drake", "opensim", "myosuite"])
def test_coupled_two_dof_control_response(name: str, tmp_path: Path) -> None:
    """Off-diagonal inertia must couple the 2-DOF control response on all engines."""
    engine = _engine_two_link(name, tmp_path / "two_link.osim")
    q, v = np.array([0.3, -0.4]), np.array([0.5, -0.2])
    tau = np.array([1.2, -0.7])
    engine.set_state(q, v)
    before = (np.copy(engine.get_state()[0]), np.copy(engine.get_state()[1]))
    # Analytic planar mass matrix: m = 1 kg per link, COM 0.25 m from its
    # joint, elbow 0.5 m from the shoulder, Iyy = 0.03 kg m^2 per link.
    cos_q2 = np.cos(q[1])
    mass = np.array(
        [
            [0.435 + 0.25 * cos_q2, 0.0925 + 0.125 * cos_q2],
            [0.0925 + 0.125 * cos_q2, 0.0925],
        ]
    )
    assert abs(mass[0, 1]) > 1e-3, "model must couple the two joints"
    result = engine.compute_zvcf_v2(q, v, tau)
    np.testing.assert_allclose(result, np.linalg.solve(mass, tau), atol=1e-9)
    np.testing.assert_array_equal(engine.get_state()[0], before[0])
    np.testing.assert_array_equal(engine.get_state()[1], before[1])


def test_stateful_drive_rejected(tmp_path: Path) -> None:
    DMSimScene = pytest.importorskip("myosuite.physics.mj_sim_scene").DMSimScene
    from src.shared.python.engine_core.zvcf_adapter import ZvcfUnsupportedError

    engine = _engine("myosuite", tmp_path)
    engine.sim = DMSimScene(MJCF.replace("<motor ", '<general dyntype="filter" '))
    with pytest.raises(ZvcfUnsupportedError):
        engine.compute_zvcf_v2(np.zeros(1), np.zeros(1), np.ones(1))


def test_drake_zvbl_before_initialization_fails_closed() -> None:
    """ADR-0062 D4: never publish an empty zvbl/1 from an uninitialized plant."""
    from src.shared.python.core.contracts import StateError

    factory = import_module("src.engines.physics_engines.drake").Engine
    engine = factory(time_step=0.0)
    with pytest.raises(StateError, match="zvbl"):
        engine.compute_zvbl(np.zeros(1))
