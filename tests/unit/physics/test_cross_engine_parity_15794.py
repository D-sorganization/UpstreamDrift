"""Failing-first zero-mock DbC & parity suite for UpstreamDrift#15794."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from src.shared.python.physics.cross_engine_parity_contract import (
    CanonicalBodyInertiaV1,
    CapabilityMatrixCellV2,
    CrossEngineParityContractError,
    DynamicsQueryProtocol,
    ParityToleranceSpecV1,
    SimulationOutputV1,
    canonicalize_quaternion_wxyz,
    evaluate_cross_engine_parity,
    validate_capability_matrix_v2,
    verify_spatial_inertia_spd,
)


def _tol() -> ParityToleranceSpecV1:
    return ParityToleranceSpecV1(
        tolerance_id="core_four_engine_v1",
        schema_version="parity_tolerances_v1",
        pos_m=1.0e-4,
        ang_rad=1.0e-3,
        rel_l2=1.0e-3,
        torque_floor_nm=1.0e-2,
        grip_closure_m=1.0e-3,
        tip_deflection_m=2.0e-3,
        modal_freq_rel=1.0e-2,
        net_impulse_rel=3.0e-2,
        cop_rms_m=1.0e-2,
        vertical_load_threshold_n=50.0,
    )


def test_tv_15794_01_quaternion_and_inertia_spd_invariants() -> None:
    q = np.array([0.5, 0.5, -0.5, 0.5], dtype=np.float64)
    c_pos, c_neg = canonicalize_quaternion_wxyz(q), canonicalize_quaternion_wxyz(-q)
    np.testing.assert_allclose(c_pos, c_neg, rtol=0.0, atol=1e-15)
    assert c_pos[0] > 0.0
    body = CanonicalBodyInertiaV1(
        body_name="torso",
        mass_kg=12.5,
        com_local_m=np.array([0.0, 0.01, 0.18], dtype=np.float64),
        inertia_com_kgm2=np.diag([0.24, 0.21, 0.09]).astype(np.float64),
    )
    verify_spatial_inertia_spd(body)
    bad = CanonicalBodyInertiaV1(
        body_name="unphysical_link",
        mass_kg=2.0,
        com_local_m=np.zeros(3, dtype=np.float64),
        inertia_com_kgm2=np.diag([0.04, 0.04, 0.20]).astype(np.float64),
    )
    with pytest.raises(CrossEngineParityContractError, match="triangle"):
        verify_spatial_inertia_spd(bad)


def test_tv_15794_02_kinematic_and_id_floor_norm_gates() -> None:
    ref = np.array([0.002, -0.001, 0.0], dtype=np.float64)
    ok = evaluate_cross_engine_parity(
        reference_engine="mujoco",
        candidate_engine="pinocchio",
        tolerances=_tol(),
        pos_err_m=np.array([8e-5, 9e-5], dtype=np.float64),
        ang_err_rad=np.array([8e-4, 9e-4], dtype=np.float64),
        tau_ref_nm=ref,
        tau_cand_nm=np.array([0.002005, -0.001004, 0.0], dtype=np.float64),
    )
    assert ok.passed is True and ok.id_rel_l2_floored <= 1.0e-3
    bad = evaluate_cross_engine_parity(
        reference_engine="mujoco",
        candidate_engine="opensim",
        tolerances=_tol(),
        pos_err_m=np.array([5e-5], dtype=np.float64),
        ang_err_rad=np.array([5e-4], dtype=np.float64),
        tau_ref_nm=ref,
        tau_cand_nm=np.array([0.00202, -0.001, 0.0], dtype=np.float64),
    )
    assert bad.passed is False and "id_rel_l2_floored" in bad.failed_metrics


def test_tv_15794_03_grip_flex_shaft_and_cop_threshold_gates() -> None:
    verdict = evaluate_cross_engine_parity(
        reference_engine="mujoco",
        candidate_engine="drake",
        tolerances=_tol(),
        pos_err_m=np.array([4e-5], dtype=np.float64),
        ang_err_rad=np.array([4e-4], dtype=np.float64),
        tau_ref_nm=np.array([50.0, -30.0], dtype=np.float64),
        tau_cand_nm=np.array([50.02, -30.01], dtype=np.float64),
        grip_closure_err_m=7e-4,
        tip_deflection_err_m=1.5e-3,
        modal_freqs_ref_hz=np.array([4.20, 26.32], dtype=np.float64),
        modal_freqs_cand_hz=np.array([4.23, 26.15], dtype=np.float64),
        dt_s=0.002,
        fz_ref_n=np.array([10.0, 120.0, 350.0], dtype=np.float64),
        fz_cand_n=np.array([10.2, 121.5, 345.0], dtype=np.float64),
        cop_ref_m=np.array([[0.0, 0.0], [0.10, 0.02], [0.12, 0.03]], dtype=np.float64),
        cop_cand_m=np.array(
            [[0.08, 0.0], [0.104, 0.023], [0.125, 0.026]], dtype=np.float64
        ),
    )
    assert verdict.passed is True and verdict.cop_rms_m <= 0.010


def test_tv_15794_04_simulation_output_immutability_and_dynamics_query_split() -> None:
    out = SimulationOutputV1(
        engine_id="pinocchio",
        model_sha256="a" * 64,
        fixture_id="capture_a_driver_v2",
        tolerance_id="core_four_engine_v1",
        frame_id="z_up_rh",
        time_s=np.array([0.0, 0.002], dtype=np.float64),
        qpos=np.zeros((2, 3), dtype=np.float64),
        qvel=np.zeros((2, 3), dtype=np.float64),
        qacc=np.zeros((2, 3), dtype=np.float64),
        tau_applied=np.zeros((2, 3), dtype=np.float64),
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        out.engine_id = "mujoco"  # type: ignore[misc]
    assert not isinstance(out, DynamicsQueryProtocol)


def _cells() -> list[CapabilityMatrixCellV2]:
    return [
        CapabilityMatrixCellV2(
            capability_id="inverse_dynamics_torque",
            engine="mujoco",
            status="verified",
            tolerance_id="core_four_engine_v1",
            fixture_id="capture_a_driver_v2",
            receipt_sha256="b" * 64,
            release_age=0,
        ),
        CapabilityMatrixCellV2(
            capability_id="inverse_dynamics_torque",
            engine="drake",
            status="claimed",
            tolerance_id="core_four_engine_v1",
            fixture_id="capture_a_driver_v2",
            receipt_sha256="",
            release_age=2,
        ),
        CapabilityMatrixCellV2(
            capability_id="inverse_dynamics_torque",
            engine="pinocchio",
            status="verified",
            tolerance_id="core_four_engine_v1",
            fixture_id="capture_a_driver_v2",
            receipt_sha256="c" * 64,
            release_age=0,
        ),
        CapabilityMatrixCellV2(
            capability_id="inverse_dynamics_torque",
            engine="opensim",
            status="unsupported",
            tolerance_id="core_four_engine_v1",
            linked_issue="#15793",
            release_age=0,
        ),
    ]


def test_tv_15794_05_capability_matrix_v2_governance_and_expiry() -> None:
    cells = _cells()
    validate_capability_matrix_v2(cells)
    expired = list(cells)
    expired[1] = dataclasses.replace(expired[1], release_age=3)
    with pytest.raises(CrossEngineParityContractError, match="expired"):
        validate_capability_matrix_v2(expired)


def test_tv_15794_06_capability_matrix_rejects_missing_engine_or_unapproved_downgrade() -> (
    None
):
    incomplete = [
        CapabilityMatrixCellV2(
            capability_id="two_hand_grip_closure",
            engine="mujoco",
            status="verified",
            tolerance_id="core_four_engine_v1",
            fixture_id="capture_a_driver_v2",
            receipt_sha256="d" * 64,
            release_age=0,
        )
    ]
    with pytest.raises(CrossEngineParityContractError, match="opensim"):
        validate_capability_matrix_v2(incomplete)


def test_tv_15794_07_fail_closed_on_bool_and_non_finite_inputs() -> None:
    with pytest.raises(CrossEngineParityContractError):
        CanonicalBodyInertiaV1(
            body_name="bool_mass_body",
            mass_kg=True,  # type: ignore[arg-type]
            com_local_m=np.zeros(3, dtype=np.float64),
            inertia_com_kgm2=np.eye(3, dtype=np.float64),
        )
    with pytest.raises(CrossEngineParityContractError):
        canonicalize_quaternion_wxyz(
            np.array([1.0, np.nan, 0.0, 0.0], dtype=np.float64)
        )
