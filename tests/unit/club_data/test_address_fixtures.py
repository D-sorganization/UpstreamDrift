"""Analytic synthetic address fixtures (#18063)."""

import math
from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.club_data.assemble import assemble, verify_assembled_club
from src.shared.python.club_fitting.club_build import (
    ClubBuild,
    SleeveSetting,
    synthetic_build,
)
from src.shared.python.physics.shaft_contact import HoselDelivery

pytestmark = pytest.mark.unit


def indexed(convention: str) -> ClubBuild:
    data = synthetic_build("driver").model_dump()
    data["address_convention"] = convention
    data["head"]["neutral_loft_deg"] = 30.0
    # Half-turn round the bisector sends Y to (1, 2, -2) / 3.
    x, y, z = (float(v) for v in np.array([1, 5, -2]) / math.sqrt(30))
    data["adjustment"] = SleeveSetting(
        index=1,
        rotation_axis=(x, y, z),
        positions_deg=(0, 180),
        pivot_m=(0.02, 0.01, -0.01),
    )
    return ClubBuild.model_validate(data)


@pytest.mark.parametrize("convention", ["square_face", "soled"])
def test_measured_angles_and_mount(convention: str) -> None:
    club = indexed(convention)
    addr = assemble(club).address
    assert addr is not None
    expected: tuple[float, float, float]
    if convention == "soled":
        expected = (30, math.degrees(math.asin(2 / 3)), math.degrees(math.atan(0.5)))
        assert addr.shaft_world[0] == pytest.approx(0, abs=1e-14)
        assert addr.shaft_world[1] > 0
        for x, y in [(0, 0), (0.1, 0), (0, 0.1)]:
            assert addr.world_point((x, y, club.head.sole_z_m))[2] == pytest.approx(0)
    else:
        # Projected +X is proportional to (8,-2,2). Level it about +Y.
        expected = (
            30 - math.degrees(math.atan(1 / 4)),
            math.degrees(math.asin(3 / math.sqrt(17))),
            0,
        )
    assert (addr.loft_deg, addr.lie_deg, addr.face_angle_deg) == pytest.approx(expected)
    r = np.asarray(addr.shaft_to_head)
    np.testing.assert_allclose(r[:, 1], [1 / 3, 2 / 3, -2 / 3])
    np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-14)
    assert np.linalg.det(r) == pytest.approx(1)
    assert addr.tip_m != (0, 0, 0)
    pose = HoselDelivery(club, np.eye(3), (0.035, 0, 0))
    np.testing.assert_array_equal(pose.head_rotation, r.T)
    np.testing.assert_allclose(pose.tip_to_cg_m, -r.T @ addr.tip_m)


def test_neutral_legacy_columns_and_reverification() -> None:
    build = synthetic_build("iron7")
    baseline = assemble(build)
    addr = baseline.address
    assert addr is not None
    assert (addr.loft_deg, addr.lie_deg, addr.face_angle_deg) == (0, 0, 0)
    np.testing.assert_array_equal(addr.shaft_to_head, np.eye(3))
    other = assemble(
        ClubBuild.model_validate({**build.model_dump(), "address_convention": "soled"})
    )
    for field in (
        "total_mass_kg",
        "balance_point_m",
        "moment_14in_kg_m",
        "moi_butt_kg_m2",
        "sw_points",
        "ei_nm2",
    ):
        assert (
            np.asarray(getattr(baseline, field)).tobytes()
            == np.asarray(getattr(other, field)).tobytes()
        )
    forged = replace(baseline, address=replace(addr, loft_deg=9))
    assert forged != baseline
    with pytest.raises(ValueError, match="mismatch"):
        verify_assembled_club(build, forged)


@pytest.mark.parametrize("axis", [(1, 0, 0), (0, 0, -1)])
def test_singular_soled_fixture(axis: tuple[float, float, float]) -> None:
    data = synthetic_build("driver").model_dump()
    data["head"]["hosel_axis"] = axis
    with pytest.raises(ValueError):
        assemble(ClubBuild.model_validate({**data, "address_convention": "soled"}))
