from __future__ import annotations

from dataclasses import replace
import math
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.club_fitting import rigid_twin_comparison as rtc

pytestmark = pytest.mark.unit

SLEEVE = rtc.SleeveSetting(0.0, 0.0, 0.0)
CLUB = rtc.ClubBuildSpec(
    club_id="synth_driver_105",
    static_loft_deg=10.5,
    lie_deg=58.0,
    shaft_length_m=1.143,
    head_mass_kg=0.200,
    head_cg_m=(0.03, -0.02, 0.0),
    head_inertia_kg_m2=((2.8e-4, 0, 0), (0, 4.5e-4, 0), (0, 0, 3.2e-4)),
    sleeve=SLEEVE,
    handedness="right",
    address_convention="square_face",
)
BALL = rtc.BallSetupSpec("synth_tour_ball", 0.04593, 0.021335, 0.78)
RIGID = rtc.TwinRunKinematics(
    run_id="rigid_01",
    is_rigid_twin=True,
    grip_history_sha256="a" * 64,
    club_build=CLUB,
    ball_setup=BALL,
    impact_time_s=0.25,
    clubhead_speed_mps=45.0,
    rigid_component_speed_mps=45.0,
    tip_deflection_velocity_mps=0.0,
    static_loft_deg=10.5,
    forward_shaft_lean_deg=0.0,
    dynamic_shaft_lead_deg=0.0,
    closure_deg=0.0,
    droop_deg=0.0,
    delivered_loft_deg=10.5,
)
FLEX = replace(RIGID, run_id="flex_01", is_rigid_twin=False)


@pytest.mark.parametrize(
    ("tip", "lead", "loft"), [(0.0, 0.0, 10.5), (1.4, 1.8, 12.31), (-0.8, -0.9, 9.58)]
)
def test_speed_delta_recoil_and_loft(tip: float, lead: float, loft: float) -> None:
    flex = replace(
        FLEX,
        clubhead_speed_mps=np.float64(45.0 + tip),
        tip_deflection_velocity_mps=tip,
        dynamic_shaft_lead_deg=lead,
        delivered_loft_deg=loft,
    )
    res = rtc.compare_flex_to_rigid_twin(flex, RIGID)
    assert type(flex.clubhead_speed_mps) is float
    assert res.recoil_velocity_contribution_mps == pytest.approx(tip, abs=1e-12)
    assert res.rigid_twin_speed_delta_mps == pytest.approx(tip, abs=1e-12)
    assert res.expected_physical_loft_deg == pytest.approx(10.5 + lead, abs=1e-9)
    assert res.physical_loft_verified is True


@pytest.mark.parametrize(
    ("lean", "lead", "closure", "droop"),
    [(6.0, 1.5, 0.0, 0.0), (0.0, 0.0, 3.0, 0.0), (4.0, 2.0, -5.0, 1.5)],
)
def test_loft_matches_independent_rotation_composition(
    lean: float, lead: float, closure: float, droop: float
) -> None:
    loft, lie = math.radians(11.5), math.radians(58.5)
    bore = np.array([0.0, math.cos(lie), math.sin(lie)])
    normal = (
        Rotation.from_euler("y", lean - lead, degrees=True)
        * Rotation.from_euler("x", droop, degrees=True)
        * Rotation.from_rotvec(math.radians(closure) * bore)
    ).apply([math.cos(loft), 0.0, math.sin(loft)])
    run = replace(
        FLEX,
        club_build=replace(CLUB, sleeve=rtc.SleeveSetting(1.0, 0.5, -2.0)),
        forward_shaft_lean_deg=lean,
        dynamic_shaft_lead_deg=lead,
        closure_deg=closure,
        droop_deg=droop,
    )
    expected = math.degrees(math.asin(normal[2]))
    assert rtc.expected_loft_deg(run) == pytest.approx(expected, abs=1e-9)


def test_forward_lean_and_closure_lower_loft() -> None:
    lofts = [rtc.expected_loft_deg(replace(FLEX, closure_deg=c)) for c in (-0.01, 0.01)]
    slope = (lofts[1] - lofts[0]) / 0.02
    assert slope == pytest.approx(-math.cos(math.radians(58.0)), rel=1e-4)
    leaned = replace(FLEX, forward_shaft_lean_deg=5.0)
    assert rtc.expected_loft_deg(leaned) == pytest.approx(5.5, abs=1e-9)


OTHER_BUILDS = [
    replace(CLUB, head_mass_kg=0.205),
    replace(CLUB, head_cg_m=(0.03, -0.01, 0.0)),
    replace(CLUB, head_inertia_kg_m2=np.diag([2.8e-4, 4.6e-4, 3.2e-4])),
    replace(CLUB, sleeve=replace(SLEEVE, face_angle_delta_deg=1.0)),
    replace(CLUB, handedness="left"),
    replace(CLUB, address_convention="soled"),
]


@pytest.mark.parametrize(
    ("flex", "rigid", "code"),
    [({"club_build": build}, {}, "CLUB_BUILD_MISMATCH") for build in OTHER_BUILDS]
    + [
        ({"grip_history_sha256": "b" * 64}, {}, "GRIP_HISTORY_MISMATCH"),
        ({"ball_setup": replace(BALL, cor=0.8)}, {}, "BALL_SETUP_MISMATCH"),
        ({"is_rigid_twin": True}, {}, "INVALID_TWIN_ROLE"),
        ({}, {"is_rigid_twin": False}, "INVALID_TWIN_ROLE"),
        ({"loft_override_applied": True}, {}, "LOFT_OVERRIDE_FORBIDDEN"),
        ({"delivered_loft_deg": 12.0}, {}, "UNPHYSICAL_LOFT_MISMATCH"),
        ({}, {"delivered_loft_deg": 40.0}, "UNPHYSICAL_LOFT_MISMATCH"),
        ({"static_loft_deg": 12.0}, {}, "CLUB_BUILD_MISMATCH"),
        ({}, {"tip_deflection_velocity_mps": 9.0}, "INVALID_RIGID_TWIN"),
        ({}, {"dynamic_shaft_lead_deg": 5.0}, "INVALID_RIGID_TWIN"),
        ({}, {"droop_deg": 1.0}, "INVALID_RIGID_TWIN"),
        ({}, {"rigid_component_speed_mps": 44.0}, "INVALID_RIGID_TWIN"),
        ({"impact_time_s": 0.251}, {}, "TIMEBASE_OR_RIGID_MISMATCH"),
        ({"forward_shaft_lean_deg": 1.0}, {}, "TIMEBASE_OR_RIGID_MISMATCH"),
        ({"rigid_component_speed_mps": 41.0}, {}, "TIMEBASE_OR_RIGID_MISMATCH"),
        ({"clubhead_speed_mps": 55.0}, {}, "SPEED_BOUND_VIOLATION"),
        ({"clubhead_speed_mps": 35.0}, {}, "SPEED_BOUND_VIOLATION"),
    ],
)
def test_inconsistent_pair_rejected(flex: Any, rigid: Any, code: str) -> None:
    with pytest.raises(rtc.RigidTwinComparisonError) as exc:
        rtc.compare_flex_to_rigid_twin(replace(FLEX, **flex), replace(RIGID, **rigid))
    assert exc.value.code == code


BAD_SPEEDS = [True, np.bool_(True), math.nan, math.inf, 10**400, 1e308, -1.0, "45"]
BAD_TENSORS = [np.diag([-1, 4, 4]), np.diag([1, 1, 4]), np.eye(3) + np.eye(3, k=1) / 9]


@pytest.mark.parametrize(
    ("spec", "field", "value"),
    [(FLEX, "clubhead_speed_mps", bad) for bad in BAD_SPEEDS]
    + [(CLUB, "head_inertia_kg_m2", bad) for bad in [*BAD_TENSORS, np.eye(2), None]]
    + [(BALL, "mass_kg", 1e3), (BALL, "radius_m", 1.0), (BALL, "cor", 0.0)],
)
def test_unphysical_input_rejected_at_construction(
    spec: Any, field: str, value: Any
) -> None:
    with pytest.raises(rtc.RigidTwinComparisonError):
        replace(spec, **{field: value})


@pytest.mark.parametrize("tol", [0.0, -1.0, 0.51, 15.0, math.nan, True, "0.05"])
def test_loft_tolerance_is_bounded(tol: Any) -> None:
    with pytest.raises(rtc.RigidTwinComparisonError) as exc:
        rtc.compare_flex_to_rigid_twin(FLEX, RIGID, loft_tol_deg=tol)
    assert exc.value.code == "INVALID_TOLERANCE"
