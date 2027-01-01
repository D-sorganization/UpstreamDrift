"""Synthetic flex poses, local contact, and one-way renderer contracts."""

import ast
from dataclasses import replace
import inspect

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.club_fitting import head_export
from src.shared.python.club_fitting.club_build import (
    ClubBuild,
    synthetic_build,
)
from src.shared.python.physics.impact_model import ImpactParameters, PreImpactState
from src.shared.python.physics.shaft_contact import HoselDelivery

pytestmark = pytest.mark.unit
CENTER = (0.035, 0.0, 0.0)
# Hand-worked geometry of offset_build: bore entrance + 0.03 m along (0, .8, .6),
# and the rows of the mount that clocks shaft X onto head X.
SEAT = np.array([0.01, -0.006, 0.02])
CG = np.array([-0.005, 0.002, 0.001])
MOUNT = np.array([[1.0, 0.0, 0.0], [0.0, 0.8, -0.6], [0.0, 0.6, 0.8]])


def offset_build() -> ClubBuild:
    """Seat, CG, mount and loft all differ from zero and from each other."""
    data = synthetic_build("driver").model_dump()
    data["head"].update(
        neutral_loft_deg=12,
        cg_m=tuple(CG.tolist()),
        hosel_origin_m=(0.01, -0.03, 0.002),
        hosel_axis=(0.0, 0.8, 0.6),
    )
    return ClubBuild.model_validate(data)


def test_native_renderer_landmarks() -> None:
    import mujoco

    shaft = Rotation.from_euler("xyz", [0.1, 0.3, -0.2]).as_matrix()
    tip = (0.8, 0.3, 1.0)
    delivery = HoselDelivery(offset_build(), shaft, CENTER, tip, half_width_m=0.04)
    pose = delivery.pose
    matrix = np.array(head_export.blender_matrix(pose))
    pos, quat = head_export.mujoco_pose(pose)
    flat = np.empty(9)
    mujoco.mju_quat2Mat(flat, np.array(quat))
    toe = np.array([0.035, -0.04, 0])  # Heel is native +y.
    np.testing.assert_allclose(pose.toe_local_m, toe, atol=1e-15)
    for native, sampled in [
        (SEAT, tip),
        (CENTER, pose.center_m),
        (toe, pose.toe_m),
        (CG, pose.cg_m),
    ]:
        expected = tip + shaft @ MOUNT.T @ (native - SEAT)
        for actual in (
            sampled,
            (matrix @ [*native, 1])[:3],
            flat.reshape(3, 3) @ native + pos,
        ):
            np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)
    np.testing.assert_allclose(pose.cg_m, delivery.tip_to_cg_m + tip)
    with pytest.raises(ValueError):
        pose.rotation.setflags(write=True)


def test_exporters_only_read_solver_pose() -> None:
    for export in (head_export.mujoco_pose, head_export.blender_matrix):
        assert list(inspect.signature(export).parameters) == ["pose"]
    tree = ast.parse(inspect.getsource(head_export))
    imports = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert all(
        m
        and m.startswith(
            (
                "src.shared.python.club_data.head_pose",
                "scipy.spatial.transform",
                "__future__",
            )
        )
        for m in imports
    )
    assert not any(isinstance(n, ast.Import) for n in ast.walk(tree))


def test_curved_contact_spin_loft_and_signed_gear() -> None:
    build = synthetic_build("driver")
    delivery = HoselDelivery(
        build, np.eye(3), CENTER, bulge_radius_m=0.3, roll_radius_m=0.3
    )
    pre = PreImpactState(
        np.array([45.0, 0, 0]),
        np.zeros(3),
        np.array([1.0, 0, 0]),
        np.zeros(3),
        np.zeros(3),
        np.zeros(3),
        clubhead_loft=0,
    )
    assert delivery.spin_loft_deg(pre) == 0
    for axis in (0, 1):
        spins = []
        flat = replace(delivery, bulge_radius_m=None, roll_radius_m=None)
        for sign in (-1, 1):
            shifted = replace(pre, impact_offset=np.eye(2)[axis] * sign * 0.012)
            assert delivery.spin_loft_deg(shifted) == pytest.approx(
                np.degrees(np.arctan(0.04))
            )
            gear = flat.solve(shifted, ImpactParameters()).ball_angular_velocity
            assert sign * gear[2 - axis] > 0
            spins.append(
                delivery.solve(shifted, ImpactParameters()).ball_angular_velocity[
                    2 - axis
                ]
            )
        # At 0.30 m curvature the local-normal contribution exceeds flat gear.
        assert spins[1] < 0 < spins[0]
        assert spins[0] == pytest.approx(-spins[1])
    moving = replace(
        pre,
        ball_velocity=np.array([5.0, 0, 4]),
        clubhead_angular_velocity=np.array([0.0, -20, 0]),
    )
    assert delivery.spin_loft_deg(moving) == pytest.approx(
        np.degrees(np.arctan(3.3 / 40))
    )


def test_curved_offset_strike_uses_tip_lever_and_recession() -> None:
    shaft = Rotation.from_euler("xyz", [0.1, 0.05, -0.08]).as_matrix()
    toe, high, bulge, roll = 0.03, -0.02, 0.3, 0.25
    delivery = HoselDelivery(
        offset_build(), shaft, CENTER, bulge_radius_m=bulge, roll_radius_m=roll
    )
    velocity, omega = np.array([45.0, 1.0, -2.0]), np.array([12.0, -25.0, 30.0])
    pre = PreImpactState(
        velocity,
        omega,
        np.array([1.0, 0, 0]),
        np.zeros(3),
        np.zeros(3),
        np.zeros(3),
        clubhead_loft=0,
        impact_offset=np.array([toe, high]),
    )
    c, s = np.cos(np.radians(12)), np.sin(np.radians(12))
    face = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    recession = (toe**2 / bulge + high**2 / roll) / 2
    contact = CENTER + face @ [-recession, -toe, high]
    rotation = shaft @ MOUNT.T
    surface_v = velocity + np.cross(omega, rotation @ (contact - SEAT))
    normal = rotation @ face @ [1, -toe / bulge, high / roll]
    cosine = surface_v @ normal / np.linalg.norm(surface_v) / np.linalg.norm(normal)
    assert delivery.spin_loft_deg(pre) == pytest.approx(
        np.degrees(np.arccos(cosine)), rel=1e-9
    )


def test_bent_tip_samples_are_used_directly() -> None:
    from src.shared.python.club_fitting import simulate_grip_driven_shaft
    from src.shared.python.motion_matching import (
        club_models as cm,
        club_shaft_chain as cs,
    )
    from tests.unit.club_fitting.test_flex_sweep import FAST, HEAD, track

    run = simulate_grip_driven_shaft(
        track(),
        cs.build_shaft_chain(cm.DRIVER, FAST.chain_links, flex="Regular", torsion=True),
        HEAD,
        0.0,
        replace(
            FAST,
            integration_dt_s=1e-6,
            lead_in_s=0.003,
            post_impact_s=0.00025,
            record_every=10,
        ),
    )
    assert run.step_stability_number is not None and run.step_stability_number < 2.6
    samples = HoselDelivery.from_run(run, synthetic_build("driver"), CENTER)
    assert len(samples) == len(run.times_s)
    assert not np.allclose(run.tip_rotation, run.rigid_rotation)
    for i in range(len(samples)):
        np.testing.assert_array_equal(samples[i].head_rotation, run.tip_rotation[i])
        np.testing.assert_allclose(samples[i].pose.cg_m, run.head_centre_m[i])
    curved = {"bulge_radius_m": 0.3, "roll_radius_m": 0.25, "half_width_m": 0.04}
    offset = HoselDelivery.from_run(run, offset_build(), CENTER, **curved)
    assert run.tip_world_m is not None
    for sample, q, tip in zip(offset, run.tip_rotation, run.tip_world_m, strict=True):
        assert {k: getattr(sample, k) for k in curved} == curved
        cg = tip + q @ MOUNT.T @ (CG - SEAT)
        np.testing.assert_allclose(sample.pose.cg_m, cg, atol=1e-13)
