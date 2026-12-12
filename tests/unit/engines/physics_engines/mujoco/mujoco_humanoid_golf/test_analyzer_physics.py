"""Analytic rigid-body regressions for #16541."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.kinematic_forces import (  # noqa: E402
    KinematicForceAnalyzer,
)

pytestmark = pytest.mark.unit


def analyzer_for(bodies: str) -> KinematicForceAnalyzer:
    model = mujoco.MjModel.from_xml_string(
        f"<mujoco><worldbody>{bodies}</worldbody></mujoco>"
    )
    return KinematicForceAnalyzer(model, mujoco.MjData(model), require_club_head=True)


@pytest.fixture
def floating() -> KinematicForceAnalyzer:
    return analyzer_for("""
    <body quat="1 1 0 0">
      <freejoint/>
      <inertial pos="0 0 0" quat="1 0 0 1" mass="1" diaginertia="2 3 4"/>
      <body name="club_head" pos="1 0 0">
        <inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/>
      </body>
    </body>""")


def test_rotated_energy(floating: KinematicForceAnalyzer) -> None:
    q = floating.model.qpos0.copy()
    v = np.array([1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
    energy = floating.compute_kinetic_energy_components(q, v)
    mass = floating.compute_mass_matrix(q)
    assert mass[1, 5] != 0 or mass[1, 4] != 0
    # Principal angular rates (2,-1,3), head velocity (1,4,6).
    assert energy["rotational"] == pytest.approx((8 + 3 + 36 + 14) / 2)
    assert energy["translational"] == pytest.approx(7 + 53)
    assert energy["total"] == pytest.approx(0.5 * v @ mass @ v, abs=1e-12)


def test_free_base_and_virtual_work(floating: KinematicForceAnalyzer) -> None:
    assert (floating.model.nq, floating.model.nv) == (7, 6)
    q = floating.model.qpos0.copy()
    v = np.array([1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
    # Jv = (vx, vy + wy, vz + wz) at this orientation (body angular rates).
    tau = np.array([2.0, -4.0, 5.0, 0.0, -4.0, 5.0])
    inertial, radial, force = floating.compute_club_head_apparent_forces(
        q, v, np.zeros(6), coriolis_forces=tau
    )
    # -m omega x (omega x r), world omega = (1,-3,2), r = (1,0,0).
    np.testing.assert_allclose(inertial, [26, 6, -4], atol=1e-8)
    np.testing.assert_allclose(force, [2, -4, 5], atol=1e-12)
    np.testing.assert_allclose(radial, [2, 0, 0], atol=1e-9)
    assert force @ [1, 4, 6] == pytest.approx(tau @ v)
    np.testing.assert_array_equal(q, floating.model.qpos0)
    np.testing.assert_array_equal(floating.data.qvel, np.zeros(6))


def test_rank_deficient_projection() -> None:
    analyzer = analyzer_for("""
    <body name="club_head">
      <joint type="slide" axis="1 0 0"/>
      <joint type="hinge" axis="0 0 1"/>
      <geom type="sphere" size=".1" pos="0 1 0" mass="2"/>
    </body>""")
    q = np.zeros(2)
    v = np.array([3.0, 2.0])
    _, _, force = analyzer.compute_club_head_apparent_forces(
        q, v, q, coriolis_forces=np.array([7.0, 9.0])
    )
    np.testing.assert_allclose(force, [7, 0, 0], atol=1e-12)
    # The offset COM moves at 3 - 2 m/s.
    assert analyzer.compute_kinetic_energy_components(q, v)[
        "translational"
    ] == pytest.approx(1.0)
