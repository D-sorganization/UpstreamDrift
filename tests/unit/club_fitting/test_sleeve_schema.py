"""Synthetic WP1 adjustment contracts and legacy exchange (#18062)."""

import json
import math

import numpy as np
import pytest

from src.shared.python.club_fitting.club_build import (
    ClubBuild,
    SleeveSetting,
    SyntheticOverride,
    synthetic_build,
)
from src.shared.python.club_fitting.replay_sweep import (
    ReplaySweep,
    Response,
    ShaftFitRecord,
    Strike,
)
from src.shared.python.physics.rigid_contact import (
    RigidContactInput,
    solve_rigid_contact,
)
from src.shared.python.physics.impact_model import ImpactParameters
from src.shared.python.physics.shaft_contact import HoselDelivery
from tests.unit.physics.test_shaft_contact import delivery, strike

pytestmark = pytest.mark.unit


def test_native_loft_rotates_contact_and_visual_face_together() -> None:
    data = synthetic_build("driver").model_dump()
    data["head"]["neutral_loft_deg"] = 12.0
    build = ClubBuild.model_validate(data)
    pose = HoselDelivery(build, np.eye(3), (0.035, 0, 0))
    n = pose.face_rotation[:, 0]
    assert math.degrees(math.atan2(n[2], math.hypot(*n[:2]))) == pytest.approx(12)
    np.testing.assert_allclose(
        pose.face_vertices_m(0.1, 0.05).mean(axis=0), pose.face_center_m
    )
    assert np.ptp(pose.face_vertices_m(0.1, 0.05) @ n) < 1e-15
    assert strike(0, pose).impact_state.ball_velocity[2] > 0


def test_neutral_identity_and_legacy_build() -> None:
    original = delivery()
    data = original.club.model_dump()
    data.pop("adjustment")
    data.pop("address_convention")
    data["head"].pop("neutral_loft_deg")
    legacy = ClubBuild.model_validate(data)
    assert legacy.adjustment == SleeveSetting()
    r, head, params = original.shaft_rotation, legacy.head, ImpactParameters()
    for toe in (-0.014, 0, 0.014):
        # Pre-sleeve reference: the shaft triad was the native face triad.
        before = solve_rigid_contact(
            RigidContactInput(
                club_velocity_mps=np.array([45.0, 0, 0]),
                club_angular_velocity_rad_s=np.zeros(3),
                ball_velocity_mps=np.zeros(3),
                ball_angular_velocity_rad_s=np.zeros(3),
                normal=r[:, 0],
                club_lever_m=r @ np.array([0.035, -toe, 0]),
                club_inertia_world_kg_m2=r @ np.asarray(head.inertia_kg_m2) @ r.T,
                club_mass_kg=head.mass_kg,
                restitution=params.cor,
                friction_coefficient=params.friction_coefficient,
            )
        )
        after = strike(toe, original).impact_state
        for old, new in (
            (before.ball_velocity_mps, after.ball_velocity),
            (before.ball_angular_velocity_rad_s, after.ball_angular_velocity),
            (before.club_velocity_mps, after.clubhead_velocity),
            (before.club_angular_velocity_rad_s, after.clubhead_angular_velocity),
        ):
            assert old.tobytes() == new.tobytes()


def test_indexed_tilt_and_override_are_disjoint() -> None:
    build = synthetic_build("driver")
    setting = SleeveSetting(index=1)
    changed = ClubBuild.model_validate({**build.model_dump(), "adjustment": setting})
    assert changed.hosel.hosel_axis != build.head.hosel_axis
    assert changed.hosel.hosel_origin_m != build.head.hosel_origin_m
    assert changed.head == build.head
    with pytest.raises(ValueError):
        SleeveSetting.model_validate({**setting.model_dump(), "loft_deg": 5})
    for invalid in (
        {"index": 4},
        {"index": True},
        {"rotation_axis": (0, 2, 0)},
        {"positions_deg": (0, 360)},
        {"positions_deg": (90, 180)},
    ):
        with pytest.raises(ValueError):
            SleeveSetting.model_validate(invalid)
    with pytest.raises(ValueError, match="tilt"):
        ClubBuild.model_validate(
            {
                **build.model_dump(),
                "adjustment": SleeveSetting(index=1, rotation_axis=(0, 1, 0)),
            }
        )


def test_stamp_and_strict_v2_exchange() -> None:
    build = synthetic_build("driver")
    override = SyntheticOverride(loft_deg=10, face_angle_deg=2)
    other = ClubBuild.model_validate(
        {**build.model_dump(), "address_convention": "soled", "adjustment": override}
    )
    assert other.hosel == build.head
    assert other.delivery_model == "replay"
    centre = Strike(toe_m=0, high_m=0)

    def solve(*_: object) -> Response:
        return Response(metrics={"speed": 42.0})

    def row(club: ClubBuild) -> ShaftFitRecord:
        return ReplaySweep(solve, build=club).run([{"x": 1.0}], b"arc", centre)[0]

    a, b = row(build), row(other)
    assert ShaftFitRecord.model_validate(a.model_dump()) == a
    assert a.input_hash != b.input_hash
    assert b.setup.adjustment == override and b.setup.address_convention == "soled"
    assert ShaftFitRecord.model_validate_json(b.model_dump_json()) == b
    assert ShaftFitRecord.from_dict(json.loads(b.v2_json())) == b
    old = json.loads(a.v2_json())
    assert "setup" not in old and old["schema_version"] == 2
    assert ShaftFitRecord.from_dict(old).setup.adjustment == SleeveSetting()
    with pytest.raises(ValueError, match="replay"):
        row(
            ClubBuild.model_validate(
                {**build.model_dump(), "delivery_model": "adaptive"}
            )
        )
