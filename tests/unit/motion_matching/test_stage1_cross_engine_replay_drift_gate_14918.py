"""Failing-first offline zero-mock TDD suite for Stage 1 cross-engine replay drift (Refs #14918)."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from src.shared.python.motion_matching import stage1_cross_engine_replay_drift_gate as g

pytestmark = pytest.mark.unit

MODEL_SHA, CAPTURE_SHA, EMPTY = "a" * 64, "b" * 64, g.EMPTY_SHA256
ev, vr, r = (
    g.evaluate_cross_engine_replay_drift,
    g.verify_cross_engine_drift_receipt,
    replace,
)


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _base_trace(engine_id: str = "mujoco") -> g.EngineRolloutTraceV1:
    t_s = np.linspace(0.0, 0.20, 21)
    q = np.column_stack([0.5 * t_s, -0.3 * t_s])
    v = np.column_stack([np.full(21, 0.5), np.full(21, -0.3)])
    pos = np.zeros((21, 2, 3))
    pos[:, 0, 0], pos[:, 1, 2] = 0.40 + 0.10 * t_s, 1.10 - 0.05 * t_s
    msk, ene = np.ones((21, 2), dtype=np.bool_), np.full(21, 42.0)
    return g.EngineRolloutTraceV1(
        "swing_stage1_001",
        engine_id,
        "z_up_rh",
        g.CANONICAL_GRAVITY_M_S2,
        MODEL_SHA,
        CAPTURE_SHA,
        t_s,
        q,
        v,
        pos,
        msk,
        ene,
    )


def test_ac01_ac03_ac06_admits_bounded_cross_engine_replay_and_seals_digest() -> None:
    anc = _base_trace("mujoco")
    q_r, v_r = anc.q.copy(), anc.v.copy()
    p_r, e_r = anc.marker_pos_m.copy(), anc.total_energy_j.copy()
    q_r[1:] += 1.0e-3
    v_r[1:] -= 1.0e-2
    p_r[1:, :, 2] += 1.0e-3
    e_r[1:] += 0.012
    q_orig = anc.q.copy()
    rep = r(
        anc, engine_id="pinocchio", q=q_r, v=v_r, marker_pos_m=p_r, total_energy_j=e_r
    )
    rec = ev(anc, rep)
    _req(rec.admitted is True and rec.rejection_reasons == (), "Expected admitted")
    _req(abs(rec.pos_rms_m - math.sqrt(40.0 / 42.0) * 1.0e-3) <= 1e-15, "Whole RMS")
    _req(abs(rec.terminal_pos_rms_m - 1.0e-3) <= 1e-15, "Terminal RMS")
    _req(abs(rec.pos_peak_m - 1.0e-3) <= 1e-15, "Peak drift")
    _req(abs(rec.q_max_drift_rad - 1.0e-3) <= 1e-15, "q drift")
    _req(abs(rec.v_max_drift_rad_s - 1.0e-2) <= 1e-15, "v drift")
    _req(abs(rec.energy_max_drift_j - 0.012) <= 1e-14, "Energy drift")
    _req(np.array_equal(anc.q, q_orig) and rec.receipt_sha256 != EMPTY, "Immut")
    _req(vr(rec) and not vr(r(rec, admitted=False)), "Seal")


def test_ac03_ac04_rejects_terminal_phase_spike_masked_by_low_whole_rms() -> None:
    anc = _base_trace("mujoco")
    pos_rep = anc.marker_pos_m.copy()
    pos_rep[19:, :, 2] += 6.0e-3
    rec = ev(anc, r(anc, engine_id="drake", marker_pos_m=pos_rep))
    _req(rec.pos_rms_m < 2.0e-3, "Fixture must satisfy whole-horizon RMS")
    _req(abs(rec.terminal_pos_rms_m - 6e-3 * math.sqrt(0.4)) <= 1e-15, "Terminal")
    _req(rec.admitted is False, "Must fail closed on terminal spike")
    _req("TERMINAL_POS_RMS_DRIFT_EXCEEDED" in rec.rejection_reasons, "Terminal code")
    _req("POS_PEAK_DRIFT_EXCEEDED" in rec.rejection_reasons, "Missing peak code")


def test_ac01_rejects_same_engine_clock_mask_frame_and_sha_mismatches() -> None:
    anc = _base_trace("mujoco")
    rep = r(anc, engine_id="pinocchio")
    bad_clock, bad_mask = anc.timestamps_s.copy(), anc.valid_marker_mask.copy()
    bad_clock[10] += 1.0e-4
    bad_mask[3, 0] = False
    with pytest.raises(g.CrossEngineContextMismatchError):
        ev(anc, anc)
    for k, val in (
        ("frame_id", "y_up_rh"),
        ("gravity_m_s2", (0.0, g.CANONICAL_GRAVITY_M_S2[2], 0.0)),
        ("capture_sha256", "c" * 64),
        ("model_sha256", g.EMPTY_SHA256),
        ("timestamps_s", bad_clock),
        ("valid_marker_mask", bad_mask),
    ):
        with pytest.raises(g.CrossEngineContextMismatchError):
            ev(anc, r(rep, **{k: val}))  # type: ignore[arg-type]
    em = np.zeros_like(anc.valid_marker_mask)
    with pytest.raises(g.CrossEngineContextMismatchError):
        ev(r(anc, valid_marker_mask=em), r(rep, valid_marker_mask=em))


def test_ac02_rejects_feedback_leakage_state_resets_and_frame0_offset() -> None:
    anc = _base_trace("mujoco")
    q_bad0 = anc.q.copy()
    q_bad0[0, 0] += 1.0e-5
    for k, val in (
        ("kp_max", 2.5),
        ("kd_max", 0.1),
        ("state_reset_count", 1),
        ("q", q_bad0),
    ):
        with pytest.raises(g.OpenLoopIsolationViolationError):
            ev(anc, r(anc, engine_id="pinocchio", **{k: val}))  # type: ignore[arg-type]


def test_ac04_ac05_rejects_tolerance_widening_and_bool_nan_inf_pre_coercion() -> None:
    with pytest.raises(g.DriftToleranceWideningError):
        g.CrossEngineDriftBudgetsV1(max_pos_rms_m=3.0e-3)
    anc = _base_trace("mujoco")
    nan_pos = anc.marker_pos_m.copy()
    nan_pos[2, 0, 1] = np.nan
    bq = np.ones_like(anc.q, dtype=np.bool_)
    for k, val in (("kp_max", True), ("marker_pos_m", nan_pos), ("q", bq)):
        with pytest.raises(g.CrossEngineContractError):
            ev(anc, r(anc, engine_id="pinocchio", **{k: val}))  # type: ignore[arg-type]


def test_verifier_returns_false_never_raises_on_tampered_receipts() -> None:
    anc = _base_trace("mujoco")
    rec = ev(anc, r(anc, engine_id="pinocchio"))
    _req(vr(rec), "Valid receipt must verify")
    tampered = (
        {"pos_rms_m": float("nan")},
        {"energy_max_drift_j": float("inf")},
        {"q_max_drift_rad": float("-inf")},
        {"pos_rms_m": True},
        {"receipt_sha256": None},
        {"receipt_sha256": 123},
        {"receipt_sha256": b"0" * 64},
    )
    for fields in tampered:
        _req(
            vr(r(rec, **fields)) is False,
            f"Tampered receipt must fail closed: {fields}",
        )  # type: ignore[arg-type]
    _req(vr(None) is False, "Non-receipt must fail closed")  # type: ignore[arg-type]


def test_ac02_rejects_frame0_velocity_only_offset() -> None:
    anc = _base_trace("mujoco")
    v_bad0 = anc.v.copy()
    v_bad0[0, 1] += 1.0e-5
    with pytest.raises(g.OpenLoopIsolationViolationError):
        ev(anc, r(anc, engine_id="pinocchio", v=v_bad0))


def test_ac03_ac04_rejects_each_drift_reason_code_in_isolation() -> None:
    anc = _base_trace("mujoco")
    q_bad, v_bad, e_bad = anc.q.copy(), anc.v.copy(), anc.total_energy_j.copy()
    q_bad[1:] += 6.0e-3
    v_bad[1:] += 6.0e-2
    e_bad[1:] += 6.0e-2
    for field, val, code in (
        ("q", q_bad, "Q_DRIFT_EXCEEDED"),
        ("v", v_bad, "V_DRIFT_EXCEEDED"),
        ("total_energy_j", e_bad, "ENERGY_DRIFT_EXCEEDED"),
    ):
        rec = ev(anc, r(anc, engine_id="pinocchio", **{field: val}))  # type: ignore[arg-type]
        _req(rec.admitted is False, f"{code}: must reject")
        _req(rec.rejection_reasons == (code,), f"{code}: got {rec.rejection_reasons}")


def test_ac01_rejects_non_monotonic_clock_shared_by_both_traces() -> None:
    anc = _base_trace("mujoco")
    bad = anc.timestamps_s.copy()
    bad[10] = bad[9]
    both = r(anc, timestamps_s=bad)
    with pytest.raises(g.CrossEngineContextMismatchError):
        ev(both, r(both, engine_id="pinocchio"))


def test_ac01_rejects_empty_sha256_on_both_traces() -> None:
    anc = _base_trace("mujoco")
    for sha_field in ("model_sha256", "capture_sha256"):
        with pytest.raises(g.CrossEngineContextMismatchError):
            ev(
                r(anc, **{sha_field: EMPTY}),  # type: ignore[arg-type]
                r(anc, engine_id="pinocchio", **{sha_field: EMPTY}),  # type: ignore[arg-type]
            )


def test_ac05_rejects_bool_kp_max_false_before_coercion() -> None:
    anc = _base_trace("mujoco")
    with pytest.raises(g.CrossEngineContractError) as exc:
        ev(anc, r(anc, engine_id="pinocchio", kp_max=False))  # type: ignore[arg-type]
    _req(
        not isinstance(exc.value, g.OpenLoopIsolationViolationError),
        "False must be rejected as a bool, not coerced to 0.0",
    )


def test_ac01_normalizes_engine_and_capture_ids_and_requires_str() -> None:
    anc = _base_trace("mujoco")
    with pytest.raises(g.CrossEngineContextMismatchError):
        ev(anc, r(anc, engine_id="MuJoCo"))
    padded = ev(anc, r(anc, engine_id=" Pinocchio ", capture_id="swing_stage1_001 "))
    _req(padded.admitted is True, "Padded ids must normalize, not mismatch")
    for field in ("engine_id", "capture_id"):
        ids: dict[str, object] = {"engine_id": "pinocchio", field: 7}
        with pytest.raises(g.CrossEngineContractError):
            ev(anc, r(anc, **ids))  # type: ignore[arg-type]


def test_verify_rejects_forged_admission_and_reason_tuple_with_valid_seal() -> None:
    anc = _base_trace("mujoco")
    q_bad = anc.q.copy()
    q_bad[1:] += 6.0e-3
    rec = ev(anc, r(anc, engine_id="pinocchio", q=q_bad))
    _req(
        rec.admitted is False and rec.rejection_reasons == ("Q_DRIFT_EXCEEDED",),
        "Fixture must be rejected for q drift",
    )
    for fields in (
        {"admitted": True, "rejection_reasons": ()},
        {"rejection_reasons": ()},
    ):
        forged = r(rec, **fields, receipt_sha256="")  # type: ignore[arg-type]
        sealed = r(forged, receipt_sha256=g._canonical_sha256(forged))
        _req(vr(sealed) is False, f"Re-sealed forgery must fail: {fields}")


def test_verify_rejects_receipt_with_widened_sealed_budget() -> None:
    anc = _base_trace("mujoco")
    rec = ev(anc, r(anc, engine_id="pinocchio"))
    wide = rec.applied_budgets[:2] + (9.0e-3,) + rec.applied_budgets[3:]
    forged = r(rec, applied_budgets=wide, receipt_sha256="")
    sealed = r(forged, receipt_sha256=g._canonical_sha256(forged))
    _req(vr(sealed) is False, "Widened applied budget must fail closed")


def test_receipt_binds_applied_budgets_frame_and_gravity() -> None:
    budgets = g.CrossEngineDriftBudgetsV1(max_pos_rms_m=1.0e-3)
    anc = _base_trace("mujoco")
    rec = ev(anc, r(anc, engine_id="pinocchio"), budgets)
    _req(rec.frame_id == "z_up_rh", "Receipt must bind frame")
    _req(rec.gravity_m_s2 == g.CANONICAL_GRAVITY_M_S2, "Receipt must bind gravity")
    _req(rec.applied_budgets[2] == 1.0e-3, "Receipt must bind applied budgets")
    _req(vr(r(rec, frame_id="y_up_rh")) is False, "Frame tamper must fail seal")
    _req(
        vr(r(rec, applied_budgets=(0.0,) * 6)) is False, "Budget tamper must fail seal"
    )
