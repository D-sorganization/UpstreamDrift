"""Failing-first offline TDD suite for SHOW-C7 launch telemetry export gate (Refs #14563)."""

from __future__ import annotations

import dataclasses
import json
import sys

import numpy as np
import pytest

from src.shared.python.physics.showpiece_launch_telemetry_gate import (
    EMPTY_SHA256,
    MPH_TO_MPS,
    YD_TO_M,
    ShowpieceLaunchInputV1,
    ShowpieceSpeedBandError,
    ShowpieceTargetTolerancesV1,
    ShowpieceTelemetryError,
    ToleranceWideningError,
    ZtcfZvcfSeparationError,
    build_showpiece_launch_telemetry,
    verify_overlay_digest,
)


def _valid_input(**overrides: object) -> ShowpieceLaunchInputV1:
    base: dict[str, object] = {
        "shot_id": "show_c7_125mph_01",
        "frame_id": "z_up_rh",
        "units": "SI",
        "club_speed_mps": 125.0 * MPH_TO_MPS,
        "ball_speed_mps": 184.0 * MPH_TO_MPS,
        "face_angle_deg": -0.0,
        "club_path_deg": 0.25,
        "attack_angle_deg": -0.15,
        "carry_m": 275.0 * YD_TO_M,
        "roll_m": 22.0 * YD_TO_M,
        "total_m": 297.0 * YD_TO_M,
        "tau_norm_nm": 18.5,
        "a_ztcf": np.array([1.2, -0.4, -9.80665], dtype=np.float64),
        "a_zvcf": np.array([4.8, 1.1, 0.3], dtype=np.float64),
        "a_full": np.array([6.0, 0.7, -9.50665], dtype=np.float64),
    }
    base.update(overrides)
    return ShowpieceLaunchInputV1(**base)  # type: ignore[arg-type]


def test_tv01_happy_path_rfc8259_determinism_and_display_parity() -> None:
    inp = _valid_input()
    modules_before = set(sys.modules)
    r1 = build_showpiece_launch_telemetry(inp)
    r2 = build_showpiece_launch_telemetry(inp)
    assert r1.overlay_sha256 == r2.overlay_sha256
    assert r1.overlay_sha256 != EMPTY_SHA256 and len(r1.overlay_sha256) == 64
    assert verify_overlay_digest(r1) is True
    assert r1.decomposition_ids == ("ztcf/1", "zvcf/2")
    assert r1.club_speed_mph == pytest.approx(125.0, abs=1e-12)
    assert r1.carry_yd == pytest.approx(275.0, abs=1e-12)
    assert r1.total_yd == pytest.approx(297.0, abs=1e-12)
    raw = r1.to_canonical_json()
    assert "-0.0" not in raw
    parsed = json.loads(raw)
    assert parsed["schema_version"] == "ud.showpiece_launch_telemetry/1"
    new_modules = set(sys.modules) - modules_before
    assert not any(name.startswith("PyQt6") for name in new_modules)


def test_tv02_ztcf_zvcf_affine_closure_and_zero_torque_leakage() -> None:
    bad_affine = _valid_input(a_full=np.array([6.1, 0.7, -9.50665], dtype=np.float64))
    with pytest.raises(ZtcfZvcfSeparationError):
        build_showpiece_launch_telemetry(bad_affine)

    leaked_control = _valid_input(
        tau_norm_nm=0.0,
        a_zvcf=np.array([1e-6, 0.0, 0.0], dtype=np.float64),
        a_full=np.array([1.2 + 1e-6, -0.4, -9.80665], dtype=np.float64),
    )
    with pytest.raises(ZtcfZvcfSeparationError):
        build_showpiece_launch_telemetry(leaked_control)


@pytest.mark.parametrize("speed_mph", [99.9, 125.1])
def test_tv03_clubhead_speed_band_100_to_125_mph_enforced(speed_mph: float) -> None:
    with pytest.raises(ShowpieceSpeedBandError):
        build_showpiece_launch_telemetry(
            _valid_input(club_speed_mps=speed_mph * MPH_TO_MPS)
        )


@pytest.mark.parametrize(
    "field,val",
    [("face_angle_deg", 0.51), ("club_path_deg", -1.51), ("attack_angle_deg", 1.01)],
)
def test_tv04_target_face_path_aoa_tolerances_and_non_widening(
    field: str, val: float
) -> None:
    with pytest.raises(ShowpieceTelemetryError):
        build_showpiece_launch_telemetry(_valid_input(**{field: val}))
    with pytest.raises(ToleranceWideningError):
        ShowpieceTargetTolerancesV1(max_abs_face_deg=0.75)


def test_tv05_carry_roll_total_closure_rejected_on_mismatch() -> None:
    bad = _valid_input(total_m=298.0 * YD_TO_M)
    with pytest.raises(ShowpieceTelemetryError):
        build_showpiece_launch_telemetry(bad)


@pytest.mark.parametrize(
    "field,bad_val",
    [
        ("club_speed_mps", True),
        ("carry_m", np.bool_(True)),
        ("face_angle_deg", float("nan")),
        ("club_path_deg", float("inf")),
        ("attack_angle_deg", float("-inf")),
        ("roll_m", -0.1),
        ("ball_speed_mps", "180.0"),
        ("shot_id", 12345),
        ("a_ztcf", np.array([True, False, True], dtype=np.bool_)),
        ("a_full", np.array([1.0, np.nan, -9.8], dtype=np.float64)),
    ],
)
def test_tv06_pre_coercion_hygiene_bool_nan_inf_oob_wrong_type(
    field: str, bad_val: object
) -> None:
    with pytest.raises(ShowpieceTelemetryError):
        build_showpiece_launch_telemetry(_valid_input(**{field: bad_val}))


def test_tv07_forged_receipt_fails_digest_verification() -> None:
    receipt = build_showpiece_launch_telemetry(_valid_input())
    forged = dataclasses.replace(receipt, carry_m=300.0 * YD_TO_M)
    assert verify_overlay_digest(forged) is False
    forged_sha = dataclasses.replace(receipt, overlay_sha256="0" * 64)
    assert verify_overlay_digest(forged_sha) is False
