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
    SleeveSetting,
    synthetic_build,
)
from src.shared.python.physics.impact_model import ImpactParameters, PreImpactState
from src.shared.python.physics.shaft_contact import HoselDelivery

pytestmark = pytest.mark.unit
CENTER = (0.035, 0.0, 0.0)


def test_native_renderer_landmarks() -> None:
    import mujoco

    data = synthetic_build("driver").model_dump()
    data["head"].update(neutral_loft_deg=12, cg_m=(-0.005, 0.002, 0.0))
    data["adjustment"] = SleeveSetting(index=1)
    rot = Rotation.from_euler("xyz", [0.1, 0.3, -0.2]).as_matrix()
    delivery = HoselDelivery(
        ClubBuild.model_validate(data), rot, CENTER, (0.8, 0.3, 1.0)
    )
    pose = delivery.pose
    assert pose is delivery.pose
    matrix = np.array(head_export.blender_matrix(pose))
    pos, quat = head_export.mujoco_pose(pose)
    flat = np.empty(9)
    mujoco.mju_quat2Mat(flat, np.array(quat))
    for point, expected in [
        (CENTER, pose.center_m),
        (pose.toe_local_m, pose.toe_m),
        (data["head"]["cg_m"], pose.cg_m),
    ]:
        np.testing.assert_allclose(
            (matrix @ [*point, 1])[:3], expected, atol=1e-14, rtol=0
        )
        np.testing.assert_allclose(
            flat.reshape(3, 3) @ point + pos, expected, atol=1e-14, rtol=0
        )
    np.testing.assert_allclose(pose.cg_m, delivery.tip_to_cg_m + delivery.tip_world_m)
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
