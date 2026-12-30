from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.clubfitting.rigid_twin_comparison import (
    BallSetupSpec,
    ClubBuildSpec,
    RigidTwinComparisonError,
    RigidTwinComparisonResult,
    TwinRunKinematics,
    compare_flex_to_rigid_twin,
    validate_payload_graph,
)

pytestmark = pytest.mark.unit

SHA_A = "a" * 64
SHA_B = "b" * 64


def _club(**overrides: Any) -> ClubBuildSpec:
    data: dict[str, Any] = {
        "club_id": "synth_driver_105",
        "static_loft_deg": 10.5,
        "shaft_length_m": 1.143,
        "head_mass_kg": 0.200,
    }
    data.update(overrides)
    return ClubBuildSpec(**data)


def _ball(**overrides: Any) -> BallSetupSpec:
    data: dict[str, Any] = {
        "ball_model": "synth_tour_ball",
        "mass_kg": 0.04593,
        "radius_m": 0.021335,
        "cor": 0.78,
    }
    data.update(overrides)
    return BallSetupSpec(**data)


def _run(*, is_rigid_twin: bool, **overrides: Any) -> TwinRunKinematics:
    club = overrides.pop("club_build", _club())
    ball = overrides.pop("ball_setup", _ball())
    data: dict[str, Any] = {
        "run_id": "rigid_01" if is_rigid_twin else "flex_01",
        "is_rigid_twin": is_rigid_twin,
        "grip_history_sha256": SHA_A,
        "club_build": club,
        "ball_setup": ball,
        "clubhead_speed_mps": 45.0,
        "rigid_component_speed_mps": 45.0,
        "tip_deflection_velocity_mps": 0.0,
        "static_loft_deg": club.static_loft_deg,
        "dynamic_shaft_lead_deg": 0.0,
        "delivered_loft_deg": club.static_loft_deg,
        "loft_override_applied": False,
    }
    data.update(overrides)
    return TwinRunKinematics(**data)


def test_rigid_limit_yields_zero_speed_delta_and_verified_loft() -> None:
    flex = _run(
        is_rigid_twin=False, clubhead_speed_mps=45.0, tip_deflection_velocity_mps=0.0
    )
    rigid = _run(
        is_rigid_twin=True, clubhead_speed_mps=45.0, tip_deflection_velocity_mps=0.0
    )
    res = compare_flex_to_rigid_twin(flex, rigid)
    assert isinstance(res, RigidTwinComparisonResult)
    assert res.grip_history_sha256 == SHA_A
    assert res.rigid_twin_speed_delta_mps == 0.0
    assert math.copysign(1.0, res.rigid_twin_speed_delta_mps) > 0.0
    assert res.recoil_velocity_contribution_mps == 0.0
    assert res.expected_physical_loft_deg == pytest.approx(10.5, abs=1e-12)
    assert res.loft_residual_deg == pytest.approx(0.0, abs=1e-12)
    assert res.physical_loft_verified is True


def test_recoil_velocity_sign_positive_lead_vs_negative_lag() -> None:
    rigid = _run(is_rigid_twin=True, clubhead_speed_mps=45.0)
    lead_flex = _run(
        is_rigid_twin=False,
        clubhead_speed_mps=46.4,
        tip_deflection_velocity_mps=1.4,
        dynamic_shaft_lead_deg=1.8,
        delivered_loft_deg=12.31,
    )
    lag_flex = _run(
        is_rigid_twin=False,
        clubhead_speed_mps=44.2,
        tip_deflection_velocity_mps=-0.8,
        dynamic_shaft_lead_deg=-0.9,
        delivered_loft_deg=9.58,
    )
    res_lead = compare_flex_to_rigid_twin(lead_flex, rigid, loft_tol_deg=0.05)
    res_lag = compare_flex_to_rigid_twin(lag_flex, rigid, loft_tol_deg=0.05)
    assert res_lead.recoil_velocity_contribution_mps == pytest.approx(1.4, abs=1e-12)
    assert res_lead.rigid_twin_speed_delta_mps == pytest.approx(1.4, abs=1e-12)
    assert res_lag.recoil_velocity_contribution_mps == pytest.approx(-0.8, abs=1e-12)
    assert res_lag.rigid_twin_speed_delta_mps == pytest.approx(-0.8, abs=1e-12)


def test_grip_history_sha256_mismatch_raises_typed_error() -> None:
    flex = _run(is_rigid_twin=False, grip_history_sha256=SHA_A)
    rigid = _run(is_rigid_twin=True, grip_history_sha256=SHA_B)
    with pytest.raises(RigidTwinComparisonError) as exc_info:
        compare_flex_to_rigid_twin(flex, rigid)
    assert exc_info.value.code == "GRIP_HISTORY_MISMATCH"


def test_divergent_ball_setup_or_club_build_rejected() -> None:
    flex_bad_ball = _run(is_rigid_twin=False, ball_setup=_ball(cor=0.80))
    rigid = _run(is_rigid_twin=True)
    with pytest.raises(RigidTwinComparisonError) as exc_ball:
        compare_flex_to_rigid_twin(flex_bad_ball, rigid)
    assert exc_ball.value.code == "BALL_SETUP_MISMATCH"

    flex_bad_club = _run(is_rigid_twin=False, club_build=_club(head_mass_kg=0.205))
    with pytest.raises(RigidTwinComparisonError) as exc_club:
        compare_flex_to_rigid_twin(flex_bad_club, rigid)
    assert exc_club.value.code == "CLUB_BUILD_MISMATCH"


def test_wrong_is_rigid_twin_flags_rejected() -> None:
    r1 = _run(is_rigid_twin=True)
    r2 = _run(is_rigid_twin=True)
    f1 = _run(is_rigid_twin=False)
    f2 = _run(is_rigid_twin=False)
    for pair in ((r1, r2), (f1, f2), (r1, f1)):
        with pytest.raises(RigidTwinComparisonError) as exc_info:
            compare_flex_to_rigid_twin(*pair)
        assert exc_info.value.code == "INVALID_TWIN_ROLE"


def test_loft_override_and_unphysical_loft_mismatch_rejected() -> None:
    rigid = _run(is_rigid_twin=True)
    overridden = _run(is_rigid_twin=False, loft_override_applied=True)
    with pytest.raises(RigidTwinComparisonError) as exc_ov:
        compare_flex_to_rigid_twin(overridden, rigid)
    assert exc_ov.value.code == "LOFT_OVERRIDE_FORBIDDEN"

    bad_loft = _run(
        is_rigid_twin=False, dynamic_shaft_lead_deg=1.0, delivered_loft_deg=12.0
    )
    with pytest.raises(RigidTwinComparisonError) as exc_res:
        compare_flex_to_rigid_twin(bad_loft, rigid, loft_tol_deg=0.05)
    assert exc_res.value.code == "UNPHYSICAL_LOFT_MISMATCH"


@pytest.mark.parametrize(
    "bad_val",
    [True, False, float("nan"), float("inf"), float("-inf"), 10**400, "45.0"],
)
def test_bool_nan_inf_and_overflow_rejected_precoercion(bad_val: Any) -> None:
    rigid = _run(is_rigid_twin=True)
    flex = _run(is_rigid_twin=False, clubhead_speed_mps=bad_val)
    with pytest.raises(RigidTwinComparisonError):
        compare_flex_to_rigid_twin(flex, rigid)


def test_cyclic_and_deep_payload_rejected_without_recursion_error() -> None:
    cyclic: dict[str, Any] = {}
    cyclic["self"] = cyclic
    with pytest.raises(RigidTwinComparisonError) as exc_cyc:
        validate_payload_graph(cyclic, max_depth=16)
    assert exc_cyc.value.code == "CYCLIC_PAYLOAD"

    deep: dict[str, Any] = {"leaf": 1.0}
    for _ in range(18):
        deep = {"next": deep}
    with pytest.raises(RigidTwinComparisonError) as exc_deep:
        validate_payload_graph(deep, max_depth=16)
    assert exc_deep.value.code == "MAX_DEPTH_EXCEEDED"


def test_src_module_has_zero_bare_assert_or_print() -> None:
    src = (
        Path(__file__).resolve().parents[3]
        / "src/shared/python/clubfitting/rigid_twin_comparison.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert not any(isinstance(node, ast.Assert) for node in ast.walk(tree))
    print_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "print"
    ]
    assert print_calls == []


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"tip_deflection_velocity_mps": 9.0}, "INVALID_RIGID_TWIN"),
        (
            {"dynamic_shaft_lead_deg": 5.0, "delivered_loft_deg": 15.5},
            "INVALID_RIGID_TWIN",
        ),
        ({"rigid_component_speed_mps": 44.0}, "INVALID_RIGID_TWIN"),
        ({"delivered_loft_deg": 40.0}, "UNPHYSICAL_LOFT_MISMATCH"),
    ],
)
def test_inconsistent_rigid_baseline_rejected(
    changes: dict[str, float], code: str
) -> None:
    with pytest.raises(RigidTwinComparisonError) as exc:
        compare_flex_to_rigid_twin(
            _run(is_rigid_twin=False), _run(is_rigid_twin=True, **changes)
        )
    assert exc.value.code == code
