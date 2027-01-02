"""Mounted head boundary conditions for conservative WP3 shafts."""

from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.club_data.address import MountedHead
from src.shared.python.club_data.assemble import assemble
from src.shared.python.club_data.shaft_discretizer import discretize_shaft
from src.shared.python.club_fitting.club_build import ClubBuild, synthetic_build
from src.shared.python.physics.shaft_contact import HoselDelivery
from src.shared.python.club_fitting.grip_driven_shaft import (
    ShaftRun,
    chain_model,
    simulate_grip_driven_shaft,
)
from src.shared.python.motion_matching import club_models as cm, club_shaft_chain as cs
from tests.unit.club_data.test_address_fixtures import indexed

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "mass", [True, np.True_, 0.0, -0.2, float("nan"), float("inf")]
)
def test_mounted_head_rejects_an_invalid_mass(mass: float) -> None:
    inertia = ((2e-4, 0.0, 0.0), (0.0, 2e-4, 0.0), (0.0, 0.0, 2e-4))
    with pytest.raises(ValueError, match="positive head mass"):
        MountedHead(mass, (0.0, 0.0, 0.0), inertia)


@pytest.mark.parametrize("links", [4, 12])
def test_tip_linear_and_angular_momentum(links: int) -> None:
    data = indexed("soled").model_dump()
    data["head"]["cg_m"] = (0.004, -0.005, 0.003)
    club = ClubBuild.model_validate(data)
    result = assemble(club)
    shaft = discretize_shaft(result, links)
    mass = shaft.mounted_head
    addr = result.address
    assert mass is not None and addr is not None
    r = np.asarray(addr.shaft_to_head)
    offset = np.subtract(club.head.cg_m, addr.tip_m)
    omega, v = np.array([2.0, 1.0, -3.0]), np.array([20.0, 4.0, 1.0])
    p = club.head.mass_kg * (r @ v + np.cross(r @ omega, offset))
    h = np.asarray(club.head.inertia_kg_m2) @ (r @ omega) + np.cross(offset, p)
    momentum = mass.spatial_inertia @ np.r_[omega, v]
    np.testing.assert_allclose(r @ momentum[:3], h, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(r @ momentum[3:], p, rtol=1e-13, atol=1e-15)
    assert not np.allclose(mass.inertia_cg_kg_m2, club.head.inertia_kg_m2)
    assert sum(link.mass_kg for link in shaft.links) == pytest.approx(
        result.shaft_mass_kg
    )


@pytest.mark.parametrize("links", [4, 12])
def test_neutral_solver_mass_and_joint_columns(links: int) -> None:
    club = synthetic_build("driver")
    chain = cs.build_shaft_chain(cm.DRIVER, links, torsion=True)
    old = chain_model(chain, 1e-6)
    neutral = chain_model(chain, 1e-6, build=club)
    other = chain_model(chain, 1e-6, build=indexed("square_face"))
    for key in (
        "body_mass",
        "body_ipos",
        "body_iquat",
        "body_inertia",
        "jnt_stiffness",
        "dof_damping",
    ):
        assert getattr(old, key).tobytes() == getattr(neutral, key).tobytes()
    np.testing.assert_array_equal(other.body_mass, old.body_mass)
    assert not np.allclose(other.body_ipos[-1], old.body_ipos[-1])
    assert not np.allclose(other.body_iquat[-1], old.body_iquat[-1])
    with pytest.raises(ValueError, match="length"):
        chain_model(chain, 1e-6, build=synthetic_build("iron7"))


def test_terminal_dynamics_change_all_three_axes() -> None:
    from tests.unit.club_fitting.test_flex_sweep import FAST, HEAD, track

    chain = cs.build_shaft_chain(cm.DRIVER, 1, torsion=True)
    settings = replace(FAST, lead_in_s=0.012, post_impact_s=0.001)

    def run(build: ClubBuild | None) -> ShaftRun:
        return simulate_grip_driven_shaft(
            track(), chain, HEAD, 0.0, settings, build=build
        )

    original, neutral = run(None), run(synthetic_build("driver"))
    for key in ("chain_q", "tip_rotation", "head_velocity_mps", "tip_deflection_m"):
        assert getattr(original, key).tobytes() == getattr(neutral, key).tobytes()
    adjusted = run(indexed("soled"))
    assert np.all(np.max(abs(adjusted.chain_q - neutral.chain_q), axis=0) > 1e-9)

    with pytest.raises(ValueError, match="simulated head load"):
        HoselDelivery.from_run(adjusted, synthetic_build("driver"), (0.035, 0, 0))
