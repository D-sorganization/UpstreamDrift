"""Failing-first offline zero-mock TDD suite for Stage 1 cross-engine replay drift (Refs #14918)."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, cast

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


def _drifted(**arrays: np.ndarray) -> g.CrossEngineDriftReceiptV1:
    anc = _base_trace("mujoco")
    return ev(anc, r(anc, engine_id="pinocchio", **arrays))


def test_ac03_each_drift_code_fires_alone_on_its_own_fixture() -> None:
    anc = _base_trace("mujoco")
    q_r, v_r, e_r = anc.q.copy(), anc.v.copy(), anc.total_energy_j.copy()
    q_r[1:] += 1.0e-2
    v_r[1:] += 1.0e-1
    e_r[1:] += 1.0e-1
    for kw, code in (
        ({"q": q_r}, "Q_DRIFT_EXCEEDED"),
        ({"v": v_r}, "V_DRIFT_EXCEEDED"),
        ({"total_energy_j": e_r}, "ENERGY_DRIFT_EXCEEDED"),
    ):
        rec = _drifted(**kw)
        _req(rec.admitted is False and rec.rejection_reasons == (code,), code)


def test_ac02_ac05_rejects_v0_only_offset_clock_empty_sha_and_bool_gain() -> None:
    anc = _base_trace("mujoco")
    rep = r(anc, engine_id="pinocchio")
    v_bad0 = anc.v.copy()
    v_bad0[0, 1] += 1.0e-5
    with pytest.raises(g.OpenLoopIsolationViolationError):
        ev(anc, r(rep, v=v_bad0))
    clock = anc.timestamps_s.copy()
    clock[[5, 6]] = clock[[6, 5]]
    with pytest.raises(g.CrossEngineContextMismatchError):
        ev(r(anc, timestamps_s=clock), r(rep, timestamps_s=clock))
    for k in ("model_sha256", "capture_sha256"):
        with pytest.raises(g.CrossEngineContextMismatchError):
            ev(r(anc, **{k: EMPTY}), r(rep, **{k: EMPTY}))
    with pytest.raises(g.CrossEngineContractError):
        ev(anc, r(rep, kp_max=cast(Any, False)))


def test_verifier_rejects_forged_admission_with_recomputed_seal() -> None:
    q_r = _base_trace("mujoco").q.copy()
    q_r[1:] += 1.0e-2
    rec = _drifted(q=q_r)
    _req(vr(rec) and rec.admitted is False, "Rejected receipt must verify as-is")
    forged = r(rec, admitted=True, rejection_reasons=())
    forged = r(forged, receipt_sha256=g._canonical_sha256(forged))
    _req(vr(forged) is False, "Re-sealed forged admission must not verify")
    widened = r(rec, applied_budgets=(1.0,) * 6, admitted=True, rejection_reasons=())
    widened = r(widened, receipt_sha256=g._canonical_sha256(widened))
    _req(vr(widened) is False, "Re-sealed widened budgets must not verify")
    legacy = r(rec, applied_budgets=())
    legacy = r(legacy, receipt_sha256=g._canonical_sha256(legacy))
    _req(vr(legacy) is False, "Receipt without bound budgets must not verify")


def test_verifier_rejects_resealed_frame_gravity_schema_and_negative_metric() -> None:
    anc = _base_trace("mujoco")
    rec = ev(anc, r(anc, engine_id="pinocchio"))
    _req(vr(rec), "Valid receipt must verify")
    for fields in (
        {"frame_id": "y_up_rh"},
        {"gravity_m_s2": (0.0, 0.0, 1.0)},
        {"schema_id": "bogus"},
        {"pos_rms_m": -1.0},
        {"gravity_m_s2": [1]},
        {"frame_id": None},
    ):
        forged = r(rec, **fields)  # type: ignore[arg-type]
        forged = r(forged, receipt_sha256=g._canonical_sha256(forged))
        _req(vr(forged) is False, f"Re-sealed forged receipt must not verify: {fields}")


def test_ac01_engine_and_capture_ids_are_typed_and_case_normalised() -> None:
    anc = _base_trace("mujoco")
    with pytest.raises(g.CrossEngineContextMismatchError):
        ev(anc, r(anc, engine_id="MuJoCo"))
    with pytest.raises(g.CrossEngineContextMismatchError):
        ev(anc, r(anc, engine_id=" mujoco "))
    for a_id, r_id in ((1, 2), ("mujoco", 2), ("", "pinocchio")):
        with pytest.raises(g.CrossEngineContractError):
            ev(r(anc, engine_id=cast(Any, a_id)), r(anc, engine_id=cast(Any, r_id)))
    with pytest.raises(g.CrossEngineContractError):
        ev(
            r(anc, capture_id=cast(Any, 7)),
            r(anc, engine_id="drake", capture_id=cast(Any, 7)),
        )


def test_extreme_finite_traces_raise_the_contract_error_not_a_raw_value_error() -> None:
    """Finite inputs whose derived drift overflows must fail closed with the gate's error."""
    anc = _base_trace("mujoco")
    q_a, q_r = anc.q.copy(), anc.q.copy()
    q_a[3, 0], q_r[3, 0] = -1e308, 1e308
    with pytest.raises(g.CrossEngineContractError):
        ev(r(anc, q=q_a), r(anc, engine_id="drake", q=q_r))
    pos = anc.marker_pos_m.copy()
    pos[5, 0, 0] = 1e200
    with pytest.raises(g.CrossEngineContractError):
        ev(anc, r(anc, engine_id="drake", marker_pos_m=pos))


def test_verifier_returns_false_for_an_out_of_range_integer_metric() -> None:
    anc = _base_trace("mujoco")
    rec = ev(anc, r(anc, engine_id="pinocchio"))
    for field in ("q_max_drift_rad", "pos_rms_m", "energy_max_drift_j"):
        _req(vr(r(rec, **{field: 10**400})) is False, f"huge int in {field}")


_HUGE_INT = 10**400  # a Python int too large for float()


def test_huge_int_budget_raises_the_contract_error() -> None:
    with pytest.raises(g.CrossEngineContractError):
        g.CrossEngineDriftBudgetsV1(max_q_drift_rad=_HUGE_INT)


@pytest.mark.parametrize(
    "fields",
    [{"kp_max": _HUGE_INT}, {"gravity_m_s2": (0, 0, _HUGE_INT)}],
    ids=["kp_max", "gravity_m_s2"],
)
def test_huge_int_trace_scalar_raises_the_contract_error(
    fields: dict[str, Any],
) -> None:
    anc = _base_trace("mujoco")
    with pytest.raises(g.CrossEngineContractError):
        ev(r(anc, **fields), anc)


def test_alignment_tolerances_scale_with_magnitude_not_bare_absolute() -> None:
    anc = _base_trace("mujoco")
    rep = r(anc, engine_id="pinocchio")
    gz = g.CANONICAL_GRAVITY_M_S2[2]
    near_gravity = (0.0, 0.0, gz * (1.0 + 5e-13))
    rec = ev(anc, r(rep, gravity_m_s2=near_gravity))
    _req(rec.admitted is True, "gravity within relative tolerance must admit")
    with pytest.raises(g.CrossEngineContextMismatchError):
        ev(anc, r(rep, gravity_m_s2=(0.0, 0.0, gz * (1.0 + 1e-9))))
    t_big = 1e6 + anc.timestamps_s
    t_near = t_big.copy()
    t_near[-1] += 5e-7
    rec2 = ev(r(anc, timestamps_s=t_big), r(rep, timestamps_s=t_near))
    _req(rec2.admitted is True, "clock within relative tolerance must admit")
    t_far = t_big.copy()
    t_far[-1] += 5e-5
    with pytest.raises(g.CrossEngineContextMismatchError):
        ev(r(anc, timestamps_s=t_big), r(rep, timestamps_s=t_far))


def test_verifier_rejects_resealed_forged_provenance() -> None:
    anc = _base_trace("mujoco")
    rec = ev(anc, r(anc, engine_id="pinocchio"))
    _req(vr(rec), "Valid receipt must verify")
    for fields in (
        {"replay_engine_id": "MuJoCo"},
        {"replay_engine_id": " mujoco "},
        {"replay_engine_id": ""},
        {"anchor_engine_id": 7},
        {"capture_id": ""},
        {"capture_id": 7},
        {"model_sha256": EMPTY},
        {"model_sha256": "A" * 64},
        {"capture_sha256": "xyz"},
        {"capture_sha256": None},
    ):
        forged = r(rec, **fields)  # type: ignore[arg-type]
        forged = r(forged, receipt_sha256=g._canonical_sha256(forged))
        _req(
            vr(forged) is False,
            f"Re-sealed forged provenance must not verify: {fields}",
        )


def test_verifier_returns_false_for_a_huge_int_applied_budget() -> None:
    anc = _base_trace("mujoco")
    rec = ev(anc, r(anc, engine_id="pinocchio"))
    bud = (_HUGE_INT,) + tuple(rec.applied_budgets[1:])
    _req(vr(r(rec, applied_budgets=bud)) is False, "huge int applied budget")


def test_verifier_returns_false_never_raises_on_array_typed_fields() -> None:
    """Array-typed receipt fields must fail closed, not raise from ``__eq__``."""
    anc = _base_trace("mujoco")
    rec = ev(anc, r(anc, engine_id="pinocchio"))
    _req(vr(rec), "Valid receipt must verify")
    for fields in (
        {"rejection_reasons": np.array([], dtype=object)},
        {"rejection_reasons": np.array(["Q_DRIFT_EXCEEDED"])},
        {"rejection_reasons": np.array(["Q_DRIFT_EXCEEDED", "V_DRIFT_EXCEEDED"])},
        {"rejection_reasons": ["Q_DRIFT_EXCEEDED"]},
        {"schema_id": np.array([g.SCHEMA_ID, "extra"])},
        {"frame_id": np.array(["z_up_rh", "extra"])},
    ):
        _req(
            vr(r(rec, **fields)) is False,  # type: ignore[arg-type]
            f"Array-typed receipt field must fail closed: {fields}",
        )


def test_evaluate_rejects_array_typed_frame_id_with_contract_error() -> None:
    """Array-typed trace frame_id must fail closed, not leak bool/JSON errors."""
    anc = _base_trace("mujoco")
    rep = _base_trace("pinocchio")
    for bad_frame in (
        np.array(["z_up_rh"]),
        np.array(["z_up_rh", "extra"]),
    ):
        with pytest.raises(g.CrossEngineContextMismatchError):
            ev(r(anc, frame_id=bad_frame), rep)  # type: ignore[arg-type]
