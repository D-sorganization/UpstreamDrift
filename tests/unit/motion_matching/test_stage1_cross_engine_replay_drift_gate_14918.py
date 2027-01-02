"""Failing-first offline zero-mock TDD suite for Stage 1 cross-engine replay drift (Refs #14918)."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from src.shared.python.motion_matching.stage1_cross_engine_replay_drift_gate import (
    EMPTY_SHA256,
    CrossEngineContextMismatchError,
    CrossEngineContractError,
    CrossEngineDriftBudgetsV1,
    DriftToleranceWideningError,
    EngineRolloutTraceV1,
    OpenLoopIsolationViolationError,
    evaluate_cross_engine_replay_drift,
    verify_cross_engine_drift_receipt,
)

pytestmark = pytest.mark.unit

MODEL_SHA = "a" * 64
CAPTURE_SHA = "b" * 64


def _require_test(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _base_trace(engine_id: str = "mujoco") -> EngineRolloutTraceV1:
    t_s = np.linspace(0.0, 0.20, 21, dtype=np.float64)
    q = np.column_stack([0.5 * t_s, -0.3 * t_s]).astype(np.float64)
    v = np.column_stack([np.full(21, 0.5), np.full(21, -0.3)]).astype(np.float64)
    pos = np.zeros((21, 2, 3), dtype=np.float64)
    pos[:, 0, 0] = 0.40 + 0.10 * t_s
    pos[:, 1, 2] = 1.10 - 0.05 * t_s
    mask = np.ones((21, 2), dtype=np.bool_)
    energy = np.full(21, 42.0, dtype=np.float64)
    return EngineRolloutTraceV1(
        capture_id="swing_stage1_001",
        engine_id=engine_id,
        frame_id="z_up_rh",
        gravity_m_s2=(0.0, 0.0, -9.80665),
        model_sha256=MODEL_SHA,
        capture_sha256=CAPTURE_SHA,
        timestamps_s=t_s,
        q=q,
        v=v,
        marker_pos_m=pos,
        valid_marker_mask=mask,
        total_energy_j=energy,
        kp_max=0.0,
        kd_max=0.0,
        state_reset_count=0,
    )


def test_ac01_ac03_ac06_admits_bounded_cross_engine_replay_and_seals_digest() -> None:
    anc = _base_trace("mujoco")
    q_rep = anc.q.copy()
    q_rep[1:, :] += 1.0e-3
    v_rep = anc.v.copy()
    v_rep[1:, :] -= 1.0e-2
    pos_rep = anc.marker_pos_m.copy()
    pos_rep[1:, :, 2] += 1.0e-3
    e_rep = anc.total_energy_j.copy()
    e_rep[1:] += 0.012
    q_orig = anc.q.copy()

    rep = replace(
        anc,
        engine_id="pinocchio",
        q=q_rep,
        v=v_rep,
        marker_pos_m=pos_rep,
        total_energy_j=e_rep,
    )
    rec = evaluate_cross_engine_replay_drift(anc, rep)
    expected_whole_rms = math.sqrt(40.0 / 42.0) * 1.0e-3

    _require_test(
        rec.admitted is True and rec.rejection_reasons == (), "Expected admitted"
    )
    _require_test(
        abs(rec.pos_rms_m - expected_whole_rms) <= 1e-15, "Whole RMS mismatch"
    )
    _require_test(
        abs(rec.terminal_pos_rms_m - 1.0e-3) <= 1e-15, "Terminal RMS mismatch"
    )
    _require_test(abs(rec.pos_peak_m - 1.0e-3) <= 1e-15, "Peak drift mismatch")
    _require_test(abs(rec.q_max_drift_rad - 1.0e-3) <= 1e-15, "q drift mismatch")
    _require_test(abs(rec.v_max_drift_rad_s - 1.0e-2) <= 1e-15, "v drift mismatch")
    _require_test(abs(rec.energy_max_drift_j - 0.012) <= 1e-14, "Energy drift mismatch")
    _require_test(np.array_equal(anc.q, q_orig), "Input array mutated")
    _require_test(
        rec.receipt_sha256 != EMPTY_SHA256 and verify_cross_engine_drift_receipt(rec),
        "Bad seal",
    )
    _require_test(
        not verify_cross_engine_drift_receipt(replace(rec, admitted=False)),
        "Tamper undetected",
    )


def test_ac03_ac04_rejects_terminal_phase_spike_masked_by_low_whole_rms() -> None:
    anc = _base_trace("mujoco")
    pos_rep = anc.marker_pos_m.copy()
    pos_rep[19:, :, 2] += (
        6.0e-3  # Last 2 frames spike 6 mm; whole-horizon RMS ~1.852 mm < 2.0 mm
    )
    rep = replace(anc, engine_id="drake", marker_pos_m=pos_rep)

    rec = evaluate_cross_engine_replay_drift(anc, rep)
    _require_test(rec.pos_rms_m < 2.0e-3, "Fixture must satisfy whole-horizon RMS")
    _require_test(
        abs(rec.terminal_pos_rms_m - 6.0e-3 * math.sqrt(4.0 / 10.0)) <= 1e-15,
        "Bad terminal math",
    )
    _require_test(rec.admitted is False, "Must fail closed on terminal spike")
    _require_test(
        "TERMINAL_POS_RMS_DRIFT_EXCEEDED" in rec.rejection_reasons,
        "Missing terminal code",
    )
    _require_test(
        "POS_PEAK_DRIFT_EXCEEDED" in rec.rejection_reasons, "Missing peak code"
    )


def test_ac01_rejects_same_engine_clock_mask_frame_and_sha_mismatches() -> None:
    anc = _base_trace("mujoco")
    bad_clock = anc.timestamps_s.copy()
    bad_clock[10] += 1.0e-4
    bad_mask = anc.valid_marker_mask.copy()
    bad_mask[3, 0] = False

    cases = [
        replace(anc, engine_id="mujoco"),
        replace(anc, engine_id="pinocchio", frame_id="y_up_rh"),
        replace(anc, engine_id="pinocchio", gravity_m_s2=(0.0, -9.80665, 0.0)),
        replace(anc, engine_id="pinocchio", capture_sha256="c" * 64),
        replace(anc, engine_id="pinocchio", model_sha256=EMPTY_SHA256),
        replace(anc, engine_id="pinocchio", timestamps_s=bad_clock),
        replace(anc, engine_id="pinocchio", valid_marker_mask=bad_mask),
    ]
    for bad_rep in cases:
        with pytest.raises(CrossEngineContextMismatchError):
            evaluate_cross_engine_replay_drift(anc, bad_rep)

    empty_mask = np.zeros_like(anc.valid_marker_mask)
    with pytest.raises(CrossEngineContextMismatchError):
        evaluate_cross_engine_replay_drift(
            replace(anc, valid_marker_mask=empty_mask),
            replace(anc, engine_id="pinocchio", valid_marker_mask=empty_mask),
        )


def test_ac02_rejects_feedback_leakage_state_resets_and_frame0_offset() -> None:
    anc = _base_trace("mujoco")
    q_bad0 = anc.q.copy()
    q_bad0[0, 0] += 1.0e-5
    for bad_rep in (
        replace(anc, engine_id="pinocchio", kp_max=2.5),
        replace(anc, engine_id="pinocchio", kd_max=0.1),
        replace(anc, engine_id="pinocchio", state_reset_count=1),
        replace(anc, engine_id="pinocchio", q=q_bad0),
    ):
        with pytest.raises(OpenLoopIsolationViolationError):
            evaluate_cross_engine_replay_drift(anc, bad_rep)


def test_ac04_ac05_rejects_tolerance_widening_and_bool_nan_inf_pre_coercion() -> None:
    with pytest.raises(DriftToleranceWideningError):
        CrossEngineDriftBudgetsV1(max_pos_rms_m=3.0e-3)

    anc = _base_trace("mujoco")
    with pytest.raises(CrossEngineContractError):
        evaluate_cross_engine_replay_drift(
            anc, replace(anc, engine_id="pinocchio", kp_max=True)
        )  # type: ignore[arg-type]

    nan_pos = anc.marker_pos_m.copy()
    nan_pos[2, 0, 1] = np.nan
    with pytest.raises(CrossEngineContractError):
        evaluate_cross_engine_replay_drift(
            anc, replace(anc, engine_id="pinocchio", marker_pos_m=nan_pos)
        )

    bool_q = np.ones_like(anc.q, dtype=np.bool_)
    with pytest.raises(CrossEngineContractError):
        evaluate_cross_engine_replay_drift(
            anc, replace(anc, engine_id="pinocchio", q=bool_q)
        )
