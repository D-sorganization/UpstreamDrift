"""Drake ground-reaction breakdown on the force frame (GCV-2, #11708).

A pelvis carrying two sphere feet (``calcn_l`` / ``calcn_r``) stands on a
static ground; after settling for at least 0.2 s the frame must carry per-foot
and net GRF, CoP, free moment and moment about the centre of mass with net
vertical force equal to the weight.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pydrake.multibody.plant")  # skips if pydrake is mocked

from pydrake.math import RigidTransform  # noqa: E402
from pydrake.multibody.parsing import Parser  # noqa: E402
from pydrake.multibody.plant import AddMultibodyPlantSceneGraph  # noqa: E402
from pydrake.systems.analysis import Simulator  # noqa: E402
from pydrake.systems.framework import DiagramBuilder  # noqa: E402

from src.engines.physics_engines.drake.python.drake_force_torque import (  # noqa: E402
    DrakeForceTorqueSource,
)

pytestmark = [pytest.mark.unit, pytest.mark.requires_drake]

G = 9.80665
PELVIS_KG = 70.0
FOOT_KG = 1.0
FOOT_Y = 0.15
RADIUS = 0.05
SETTLE_S = 1.0
WEIGHT_RTOL = 0.02
WEIGHT_N = (PELVIS_KG + 2 * FOOT_KG) * G

_INERTIA = '<inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/>'
STANCE_URDF = f"""<robot name="stance">
<link name="pelvis"><inertial><mass value="{PELVIS_KG}"/>{_INERTIA}</inertial></link>
<link name="calcn_l"><inertial><mass value="{FOOT_KG}"/>{_INERTIA}</inertial>
<collision><geometry><sphere radius="{RADIUS}"/></geometry></collision></link>
<link name="calcn_r"><inertial><mass value="{FOOT_KG}"/>{_INERTIA}</inertial>
<collision><geometry><sphere radius="{RADIUS}"/></geometry></collision></link>
<joint name="wl" type="fixed"><parent link="pelvis"/><child link="calcn_l"/>
<origin xyz="0 {FOOT_Y} -0.8"/></joint>
<joint name="wr" type="fixed"><parent link="pelvis"/><child link="calcn_r"/>
<origin xyz="0 -{FOOT_Y} -0.8"/></joint>
</robot>"""
GROUND_SDF = """<?xml version="1.0"?>
<sdf version="1.7"><model name="ground"><static>true</static><link name="g">
<collision name="c"><pose>0 0 -0.5 0 0 0</pose>
<geometry><box><size>5 5 1</size></box></geometry></collision></link></model></sdf>"""


def build_stance():
    builder = DiagramBuilder()
    plant, _ = AddMultibodyPlantSceneGraph(builder, 1e-3)
    parser = Parser(plant)
    parser.AddModelsFromString(STANCE_URDF, "urdf")
    parser.AddModelsFromString(GROUND_SDF, "sdf")
    plant.Finalize()
    diagram = builder.Build()
    ctx = diagram.CreateDefaultContext()
    pctx = plant.GetMyContextFromRoot(ctx)
    plant.SetFreeBodyPose(
        pctx, plant.GetBodyByName("pelvis"), RigidTransform([0, 0, 0.8 + RADIUS])
    )
    Simulator(diagram, ctx).AdvanceTo(SETTLE_S)
    return plant, diagram, pctx


@pytest.fixture(scope="module")
def stance():
    return build_stance()


def _labelled(stance):
    plant, diagram, pctx = stance
    return {
        w.label: w for w in DrakeForceTorqueSource(plant, diagram).sample(pctx).wrenches
    }


def test_static_stance_net_grf_equals_body_weight(stance) -> None:
    w = _labelled(stance)
    net = np.asarray(w["contact:grf_net"].force_n)
    assert abs(net[2] - WEIGHT_N) / WEIGHT_N < WEIGHT_RTOL
    np.testing.assert_allclose(net[:2], 0.0, atol=0.01 * WEIGHT_N)
    left = np.asarray(w["contact:grf_left"].force_n)
    right = np.asarray(w["contact:grf_right"].force_n)
    np.testing.assert_allclose(left + right, net, atol=1e-9)
    assert abs(left[2] - right[2]) / WEIGHT_N < WEIGHT_RTOL


def test_static_stance_cop_is_between_the_feet_on_the_ground(stance) -> None:
    w = _labelled(stance)
    cop = np.asarray(w["contact:grf_net"].point_m)
    assert abs(cop[0]) < RADIUS and abs(cop[1]) < FOOT_Y
    assert abs(cop[2]) < 0.01
    assert w["contact:grf_left"].point_m[1] > 0.0 > w["contact:grf_right"].point_m[1]


def test_static_stance_com_moment_uses_the_plant_com(stance) -> None:
    plant, diagram, pctx = stance
    w = _labelled(stance)
    com = plant.CalcCenterOfMassPositionInWorld(pctx)
    np.testing.assert_allclose(w["contact:moment_com_net"].point_m, com, atol=1e-9)
    for label in ("contact:free_moment_net", "contact:free_moment_left"):
        assert label in w
    m_com = np.asarray(w["contact:moment_com_net"].torque_nm)
    com_height = w["contact:moment_com_net"].point_m[2]
    assert np.linalg.norm(m_com[:2]) < 0.01 * WEIGHT_N * com_height


def test_airborne_has_no_ground_reaction() -> None:
    builder = DiagramBuilder()
    plant, _ = AddMultibodyPlantSceneGraph(builder, 1e-3)
    parser = Parser(plant)
    parser.AddModelsFromString(STANCE_URDF, "urdf")
    parser.AddModelsFromString(GROUND_SDF, "sdf")
    plant.Finalize()
    diagram = builder.Build()
    ctx = diagram.CreateDefaultContext()
    pctx = plant.GetMyContextFromRoot(ctx)
    plant.SetFreeBodyPose(
        pctx, plant.GetBodyByName("pelvis"), RigidTransform([0, 0, 3.0])
    )
    labels = {
        w.label for w in DrakeForceTorqueSource(plant, diagram).sample(pctx).wrenches
    }
    assert not any(label.startswith("contact:grf") for label in labels)


def _sliding_foot(height: float, hydro: bool, ground_first: bool, tilt: float = 0.0):
    """Continuous dynamics with both slip and spin, at a translated world origin."""
    from pydrake.multibody.math import SpatialVelocity
    from pydrake.multibody.plant import ContactModel

    builder = DiagramBuilder()
    plant, _ = AddMultibodyPlantSceneGraph(builder, 0.0)
    parser = Parser(plant)
    foot = f"""<robot name="slider" xmlns:drake="http://drake.mit.edu">
    <link name="calcn_l"><inertial><mass value="2"/>{_INERTIA}</inertial>
    <collision><geometry><sphere radius="{RADIUS}"/></geometry>
    <drake:proximity_properties><drake:compliant_hydroelastic/>
    <drake:hydroelastic_modulus value="1e7"/>
    <drake:mesh_resolution_hint value="0.01"/></drake:proximity_properties>
    </collision></link></robot>"""
    x, z = 0.4 - 0.5 * np.sin(tilt), height - 0.5 * np.cos(tilt)
    deck = (
        GROUND_SDF.replace(
            '<sdf version="1.7"',
            '<sdf xmlns:drake="http://drake.mit.edu" version="1.7"',
        )
        .replace("0 0 -0.5 0 0 0", f"{x} 0 {z} 0 {tilt} 0")
        .replace(
            "</collision>",
            "<drake:proximity_properties><drake:rigid_hydroelastic/></drake:proximity_properties></collision>",
        )
    )
    models = [(deck, "sdf"), (foot, "urdf")]
    for text, fmt in models if ground_first else reversed(models):
        parser.AddModelsFromString(text, fmt)
    plant.set_contact_model(
        ContactModel.kHydroelastic if hydro else ContactModel.kPoint
    )
    plant.Finalize()
    diagram = builder.Build()
    ctx = diagram.CreateDefaultContext()
    pctx = plant.GetMyContextFromRoot(ctx)
    body = plant.GetBodyByName("calcn_l")
    plant.SetFreeBodyPose(
        pctx, body, RigidTransform([0.4, -0.3, height + RADIUS * 0.9])
    )
    velocity = np.array([0.5, -0.3, 0.0])
    plant.SetFreeBodySpatialVelocity(
        pctx, body, SpatialVelocity(w=[0, 0, 10], v=velocity)
    )
    accel = plant.EvalBodySpatialAccelerationInWorld(pctx, body)
    reaction = body.get_mass(pctx) * (
        accel.translational() - plant.gravity_field().gravity_vector()
    )
    # Unit spherical inertia at the body origin, hence I alpha = alpha.
    return plant, diagram, pctx, reaction, accel.rotational()


def _assert_relative(actual, expected, scale: float) -> None:
    assert np.linalg.norm(np.asarray(actual) - expected) / scale < 1e-8


@pytest.mark.parametrize("hydro", [False, True])
@pytest.mark.parametrize("ground_first", [False, True])
@pytest.mark.parametrize("height", [-0.2, 0.35])
def test_drake_support_wrench_sign_and_origin(height, hydro, ground_first) -> None:
    plant, diagram, ctx, reaction, rotational = _sliding_foot(
        height, hydro, ground_first
    )
    frame = DrakeForceTorqueSource(plant, diagram).sample(ctx)
    by_label = {w.label: w for w in frame.wrenches}
    (contact,) = [w for w in frame.wrenches if w.label.startswith("contact:calcn_l:")]
    load = float(np.linalg.norm(reaction))
    assert reaction[2] > 0 and np.linalg.norm(reaction[:2]) / load > 0.01
    _assert_relative(contact.force_n, reaction, load)
    couple = np.zeros(3) if contact.torque_nm is None else np.asarray(contact.torque_nm)
    assert (contact.torque_nm is not None) == hydro
    if hydro:
        assert np.linalg.norm(couple) / (load * RADIUS) > 1e-6
    # Reconstruct about a third point, independent of both contact and CoP.
    origin = np.array([-0.1, 0.25, height])
    moment = np.cross(contact.point_m - origin, reaction) + couple
    com = plant.CalcCenterOfMassPositionInWorld(ctx)
    foot_com = plant.GetBodyByName("calcn_l").EvalPoseInWorld(ctx).translation()
    _assert_relative(
        moment - np.cross(foot_com - origin, reaction), rotational, load * RADIUS
    )
    for side in ("left", "net"):
        grf = by_label[f"contact:grf_{side}"]
        free = by_label[f"contact:free_moment_{side}"]
        about_com = by_label[f"contact:moment_com_{side}"]
        _assert_relative(grf.force_n, reaction, load)
        assert grf.point_m[2] == pytest.approx(height, rel=1e-10)
        assert free.point_m == grf.point_m
        _assert_relative(
            np.cross(grf.point_m - origin, reaction) + free.torque_nm,
            moment,
            load * RADIUS,
        )
        _assert_relative(about_com.point_m, com, RADIUS)
        _assert_relative(
            about_com.torque_nm,
            moment - np.cross(com - origin, reaction),
            load * RADIUS,
        )


def test_drake_split_level_support_does_not_invent_net_plane() -> None:
    builder = DiagramBuilder()
    plant, _ = AddMultibodyPlantSceneGraph(builder, 1e-3)
    parser = Parser(plant)
    parser.AddModelsFromString(STANCE_URDF, "urdf")
    for name, y, z in (("left", FOOT_Y, -0.5), ("right", -FOOT_Y, -0.499)):
        deck = (
            GROUND_SDF.replace('name="ground"', f'name="{name}"')
            .replace("0 0 -0.5", f"0 {y} {z}")
            .replace("5 5 1", "1 0.2 1")
        )
        parser.AddModelsFromString(deck, "sdf")
    plant.Finalize()
    diagram = builder.Build()
    ctx = diagram.CreateDefaultContext()
    pctx = plant.GetMyContextFromRoot(ctx)
    plant.SetFreeBodyPose(
        pctx, plant.GetBodyByName("pelvis"), RigidTransform([0, 0, 0.8 + RADIUS * 0.95])
    )
    Simulator(diagram, ctx).AdvanceTo(plant.time_step())
    source = DrakeForceTorqueSource(plant, diagram)
    frame = source.sample(pctx)
    assert sum(w.label.startswith("contact:calcn_") for w in frame.wrenches) == 2
    assert "contact:grf_net" not in {w.label for w in frame.wrenches}
    assert "contact:support_plane" in source.unavailable_labels
    by_label = {w.label: w for w in frame.wrenches}
    assert by_label["contact:grf_left"].point_m[2] == 0.0
    assert by_label["contact:grf_right"].point_m[2] == pytest.approx(0.001, rel=1e-9)


@pytest.mark.parametrize("hydro", [False, True])
def test_drake_slope_keeps_raw_contact_without_level_cop(hydro) -> None:
    plant, diagram, ctx, reaction, _ = _sliding_foot(0.35, hydro, True, tilt=-0.2)
    source = DrakeForceTorqueSource(plant, diagram)
    frame = source.sample(ctx)
    (raw,) = [w for w in frame.wrenches if w.label.startswith("contact:calcn_l:")]
    _assert_relative(raw.force_n, reaction, float(np.linalg.norm(reaction)))
    assert not any(w.label.startswith("contact:grf_") for w in frame.wrenches)
    assert "contact:support_plane" in source.unavailable_labels


@pytest.mark.parametrize(
    "normal",
    [
        [0, 0, np.nan],
        [0, 0, np.inf],
        [[0, 0, 1]],
        [0, 0, 2],
        [],
        [0, 0, 0],
        [False, False, True],
    ],
)
def test_invalid_normal_cannot_certify_support(normal) -> None:
    from src.engines.physics_engines.drake.python.drake_force_torque import (
        _vertical_sign,
    )

    assert _vertical_sign(np.asarray(normal)) == 0
