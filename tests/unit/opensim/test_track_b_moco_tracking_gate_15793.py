"""Failing-first tests for #15793 Slice A6-2: Track B Moco tracking and holdout gates."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.opensim_parity.moco_tracking_gate import (
    HoldoutLeakageError,
    MocoBoundsViolationError,
    MocoNumericContractError,
    MocoTrackingPayloadV1,
    SubjectParameterDriftError,
    UnsupportedMocoSolverError,
    evaluate_track_b_moco_gate,
)

pytestmark = pytest.mark.unit

TRAIN_SUBJ_SHA = "a" * 64


def _make_payload(**overrides: object) -> MocoTrackingPayloadV1:
    n_nodes, n_joints, n_muscles = 41, 6, 80
    base: dict[str, object] = {
        "track_id": "track_b_rajagopal_80m",
        "coordinate_frame": "z_up_rh",
        "regime": "train",
        "swing_id": "swing_train_01",
        "train_swing_id": "swing_train_01",
        "subject_params_sha256": TRAIN_SUBJ_SHA,
        "train_subject_params_sha256": TRAIN_SUBJ_SHA,
        "solver_name": "MocoCasADiSolver",
        "muscle_model": "DeGrooteFregly2016Muscle",
        "converged": True,
        "excitations": np.full((n_nodes, n_muscles), 0.25, dtype=np.float64),
        "activations": np.full((n_nodes, n_muscles), 0.20, dtype=np.float64),
        "implicit_tendon_residuals": np.full(
            (n_nodes, n_muscles), 5.0e-7, dtype=np.float64
        ),
        "reserve_torques_nm": np.full((n_nodes, n_joints), 1.5, dtype=np.float64),
        "id_target_torques_nm": np.full((n_nodes, n_joints), 60.0, dtype=np.float64),
        "pelvis_residual_force_n": np.full((n_nodes, 3), 3.0, dtype=np.float64),
        "pelvis_residual_moment_nm": np.full((n_nodes, 3), 1.5, dtype=np.float64),
        "joint_angle_error_rad": np.full((n_nodes, n_joints), 0.015, dtype=np.float64),
        "clubhead_pos_error_m": np.full((n_nodes, 3), 0.004, dtype=np.float64),
    }
    base.update(overrides)
    return MocoTrackingPayloadV1(**base)  # type: ignore[arg-type]


def test_tv01_train_moco_gate_passes_and_emits_deterministic_receipt() -> None:
    payload = _make_payload()
    exc_before = payload.excitations.copy()
    r1 = evaluate_track_b_moco_gate(payload)
    r2 = evaluate_track_b_moco_gate(payload)

    assert r1.passed is True
    assert r1.failure_reasons == ()
    assert len(r1.receipt_sha256) == 64
    assert r1.receipt_sha256 == r2.receipt_sha256
    assert r1.max_implicit_residual == pytest.approx(5.0e-7, rel=0.0, abs=1e-12)
    assert r1.joint_angle_rms_rad == pytest.approx(0.015, rel=0.0, abs=1e-12)
    assert r1.clubhead_rms_m == pytest.approx(np.sqrt(3.0) * 0.004, rel=0.0, abs=1e-12)
    assert r1.pelvis_force_rms_n == pytest.approx(
        np.sqrt(3.0) * 3.0, rel=0.0, abs=1e-12
    )
    np.testing.assert_array_equal(payload.excitations, exc_before)


def test_tv02_rejects_removed_tropter_solver_and_non_80_muscle_inventory() -> None:
    with pytest.raises(UnsupportedMocoSolverError):
        evaluate_track_b_moco_gate(_make_payload(solver_name="MocoTropterSolver"))

    bad_exc = np.full((41, 79), 0.2, dtype=np.float64)
    with pytest.raises(MocoNumericContractError):
        evaluate_track_b_moco_gate(_make_payload(excitations=bad_exc))


def test_tv03_fails_closed_on_implicit_tendon_and_activation_bounds() -> None:
    bad_imp = np.full((41, 80), 2.5e-6, dtype=np.float64)
    with pytest.raises(MocoBoundsViolationError):
        evaluate_track_b_moco_gate(_make_payload(implicit_tendon_residuals=bad_imp))

    bad_act = np.full((41, 80), 0.005, dtype=np.float64)
    with pytest.raises(MocoBoundsViolationError):
        evaluate_track_b_moco_gate(_make_payload(activations=bad_act))


def test_tv04_train_gate_flags_reserve_residual_and_tracking_breaches() -> None:
    breach = _make_payload(
        reserve_torques_nm=np.full((41, 6), 11.0, dtype=np.float64),
        pelvis_residual_force_n=np.full((41, 3), 7.0, dtype=np.float64),
        joint_angle_error_rad=np.full((41, 6), 0.040, dtype=np.float64),
        clubhead_pos_error_m=np.full((41, 3), 0.008, dtype=np.float64),
    )
    receipt = evaluate_track_b_moco_gate(breach)
    assert receipt.passed is False
    joined = " ".join(receipt.failure_reasons)
    assert "reserve_peak" in joined
    assert "pelvis_force_rms" in joined
    assert "joint_angle_rms" in joined
    assert "clubhead_rms" in joined


def test_tv05_holdout_gate_enforces_frozen_subject_and_unseen_swing() -> None:
    valid_holdout = _make_payload(
        regime="holdout",
        swing_id="swing_holdout_02",
        joint_angle_error_rad=np.full((41, 6), 0.045, dtype=np.float64),
        pelvis_residual_force_n=np.full((41, 3), 7.5, dtype=np.float64),
    )
    assert evaluate_track_b_moco_gate(valid_holdout).passed is True

    with pytest.raises(SubjectParameterDriftError):
        evaluate_track_b_moco_gate(
            _make_payload(
                regime="holdout",
                swing_id="swing_holdout_02",
                subject_params_sha256="b" * 64,
            )
        )

    with pytest.raises(HoldoutLeakageError):
        evaluate_track_b_moco_gate(
            _make_payload(regime="holdout", swing_id="swing_train_01")
        )


def test_tv06_pre_coercion_rejects_bool_nan_inf_and_wrong_frame() -> None:
    bool_exc = np.ones((41, 80), dtype=np.bool_)
    with pytest.raises(MocoNumericContractError):
        evaluate_track_b_moco_gate(_make_payload(excitations=bool_exc))

    nan_err = np.zeros((41, 6), dtype=np.float64)
    nan_err[0, 0] = np.nan
    with pytest.raises(MocoNumericContractError):
        evaluate_track_b_moco_gate(_make_payload(joint_angle_error_rad=nan_err))

    with pytest.raises(MocoNumericContractError):
        evaluate_track_b_moco_gate(_make_payload(coordinate_frame="y_up_rh"))
