"""Failing-first DbC & clean-room validation tests for UpstreamDrift#16344."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.motion_datasets.multisense_adapter import (
    adapt_multisense_to_canonical,
    verify_c3d_force_plate_sync,
)
from src.shared.python.motion_datasets.multisense_contract import (
    ClockSyncDriftError,
    CoordinateFrameOrientationError,
    ForcePlateSyncBridgeSpecV1,
    HeadImuMetaV1,
    InsoleBoundsError,
    MultiSenseEventsV1,
    MultiSenseSchemaError,
    MultiSenseSequenceV1,
    NonFiniteTrajectoryValueError,
    PlantarInsoleMetaV1,
    QuaternionManifoldError,
    UncalibratedModalityError,
    UnitScalePlausibilityError,
    validate_clean_room_mount_path,
)

pytestmark = pytest.mark.unit


def _make_valid_sequence(
    *,
    length_unit: str = "cm",
    scale_factor: float = 100.0,
    z_sign: float = 1.0,
    imu_gap_s: float | None = None,
    cop_u: float = 0.45,
) -> MultiSenseSequenceV1:
    """Build deterministic 12-frame synthetic MultiSenseGolf 7-iron swing."""
    n_pns = 12
    t_pns = np.arange(n_pns, dtype=np.float64) / 96.0
    pos = np.zeros((n_pns, 21, 3), dtype=np.float64)
    # Hips (0) at 0.92 m, Head (6) at 1.68 m, LeftAnkle (16) at 0.08 m
    pos[:, 0, 2] = 0.92 * scale_factor * z_sign
    pos[:, 6, 2] = 1.68 * scale_factor * z_sign
    pos[:, 16, 2] = 0.08 * scale_factor * z_sign
    pos[:, 10, 0] = 0.42 * scale_factor  # RightHand lateral offset

    quats = np.zeros((n_pns, 4), dtype=np.float64)
    for i in range(n_pns):
        theta = 0.02 * i
        quats[i] = [math.cos(theta / 2.0), 0.0, 0.0, math.sin(theta / 2.0)]

    t_imu = np.arange(24, dtype=np.float64) / 200.0
    if imu_gap_s is not None:
        t_imu[10:] += imu_gap_s
    insole = PlantarInsoleMetaV1(
        timestamps_s=np.array([0.0, 0.10, 0.20]),
        lead_cop_uv=np.array([[cop_u, 0.50], [0.48, 0.52], [0.51, 0.55]]),
        trail_cop_uv=np.array([[0.50, 0.48], [0.46, 0.45], [0.42, 0.44]]),
    )
    head_imu = HeadImuMetaV1(
        timestamps_s=t_imu,
        accel_m_s2=np.tile(np.array([0.0, 0.0, -9.80665]), (24, 1)),
        gyro_rad_s=np.zeros((24, 3), dtype=np.float64),
    )
    return MultiSenseSequenceV1(
        participant_id="P01",
        swing_id="P01_7iron_001",
        skill_group="Professional",
        native_frame="z_up_rh",
        native_length_unit=length_unit,
        quat_order="wxyz",
        timestamps_s=t_pns,
        joint_positions=pos,
        root_quat=quats,
        events=MultiSenseEventsV1(
            swing_start_s=float(t_pns[1]),
            impact_s=float(t_pns[8]),
            swing_end_s=float(t_pns[-1]),
        ),
        insole=insole,
        head_imu=head_imu,
    )


def test_tv01_nominal_si_z_up_adaptation_and_immutability() -> None:
    """TV-01: Valid 96 Hz cm sequence adapts to z_up_rh SI float64 read-only trajectory."""
    traj = adapt_multisense_to_canonical(_make_valid_sequence())
    assert traj.frame_id == "z_up_rh"
    assert traj.club_tracking_mode == "absent"
    assert traj.has_calibrated_grf is False
    assert traj.positions_m.dtype == np.float64
    assert traj.positions_m.flags.writeable is False
    assert np.isclose(traj.positions_m[0, 6, 2], 1.68, atol=1e-12)
    assert np.allclose(traj.gravity_m_s2, [0.0, 0.0, -9.80665], atol=1e-12)
    assert len(traj.canonical_sha256()) == 64


def test_tv02_rejects_bool_and_non_finite_before_coercion() -> None:
    """TV-02: Python bool and NaN/Inf fail closed with typed domain exceptions."""
    with pytest.raises(MultiSenseSchemaError):
        MultiSenseEventsV1(swing_start_s=True, impact_s=0.5, swing_end_s=1.2)  # type: ignore[arg-type]
    seq = _make_valid_sequence()
    bad_pos = seq.joint_positions.copy()
    bad_pos[3, 6, 2] = np.nan
    with pytest.raises(NonFiniteTrajectoryValueError):
        replace(seq, swing_id="P01_7iron_nan", joint_positions=bad_pos)


def test_tv03_rejects_unscaled_cm_as_meters_and_inverted_z_axis() -> None:
    """TV-03: Mislabeled cm-as-m reach (>2.5 m) and inverted Z-axis fail closed."""
    with pytest.raises(UnitScalePlausibilityError):
        adapt_multisense_to_canonical(
            _make_valid_sequence(length_unit="m", scale_factor=100.0)
        )
    with pytest.raises(CoordinateFrameOrientationError):
        adapt_multisense_to_canonical(
            _make_valid_sequence(length_unit="m", scale_factor=1.0, z_sign=-1.0)
        )


def test_tv04_rejects_non_unit_quaternion_manifold_drift() -> None:
    """TV-04: Root quaternion norm drift > 1e-3 fails closed."""
    seq = _make_valid_sequence()
    bad_q = seq.root_quat.copy()
    bad_q[4] = np.array([1.08, 0.0, 0.0, 0.0], dtype=np.float64)
    with pytest.raises(QuaternionManifoldError):
        replace(seq, swing_id="P01_7iron_badq", root_quat=bad_q)


def test_tv05_rejects_imu_cable_dropout_and_insole_bounds_violation() -> None:
    """TV-05: 20 ms Pupil IMU gap (>3/200 s) and out-of-bounds insole CoP fail closed."""
    with pytest.raises(ClockSyncDriftError):
        _make_valid_sequence(imu_gap_s=0.020)
    with pytest.raises(InsoleBoundsError):
        _make_valid_sequence(cop_u=1.18)


def test_tv06_forbids_calibrated_grf_extraction_from_uncalibrated_insole() -> None:
    """TV-06: Requesting calibrated Newtons from uncalibrated 12-bit ADC insole fails closed."""
    seq = _make_valid_sequence()
    assert seq.insole is not None
    with pytest.raises(UncalibratedModalityError):
        seq.insole.to_calibrated_vertical_grf_n()


def _bridge(
    impact_offset_s: float, seq: MultiSenseSequenceV1
) -> ForcePlateSyncBridgeSpecV1:
    """Build a 1000 Hz force-plate bridge with a constant 720 N vertical load."""
    return ForcePlateSyncBridgeSpecV1(
        c3d_sample_hz=200.0,
        force_plate_sample_hz=1000.0,
        c3d_impact_time_s=seq.events.impact_s + impact_offset_s,
        fp_timestamps_s=np.linspace(0.0, 0.12, 121, dtype=np.float64),
        fp_vertical_force_n=np.full(121, 720.0, dtype=np.float64),
        fp_cop_xy_m=np.zeros((121, 2), dtype=np.float64),
        plate_bounds_xy_m=((-0.30, 0.30), (-0.45, 0.45)),
    )


def test_tv07_c3d_and_force_plate_synchronization_bridge_contract() -> None:
    """TV-07: C3D/FP sync passes within <=15 ms impact skew and fails on skew or COP escape."""
    seq = _make_valid_sequence()
    receipt = verify_c3d_force_plate_sync(seq, _bridge(0.004, seq))
    assert receipt["sync_status"] == "VERIFIED"
    assert abs(receipt["impact_skew_s"]) <= 0.015
    assert receipt["sampling_ratio"] == 5
    assert receipt["contains_raw_frames"] is False
    with pytest.raises(ClockSyncDriftError):
        verify_c3d_force_plate_sync(seq, _bridge(0.032, seq))


def test_tv08_clean_room_mount_path_blocks_in_repo_and_url_schemes(
    tmp_path: Path,
) -> None:
    """TV-08: Local dataset mount inside REPO_ROOT or with file:// scheme fails closed."""
    repo_root = tmp_path / "UpstreamDrift"
    repo_root.mkdir()
    inside_repo = repo_root / "data" / "multisensegolf"
    inside_repo.mkdir(parents=True)
    outside_repo = tmp_path / "external_datasets" / "multisensegolf"
    outside_repo.mkdir(parents=True)
    with pytest.raises(MultiSenseSchemaError):
        validate_clean_room_mount_path(str(inside_repo), repo_root=repo_root)
    with pytest.raises(MultiSenseSchemaError):
        validate_clean_room_mount_path(
            "file:///tmp/multisensegolf", repo_root=repo_root
        )
    assert (
        validate_clean_room_mount_path(str(outside_repo), repo_root=repo_root)
        == outside_repo.resolve()
    )
