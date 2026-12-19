"""Failing-first audit tests for stage1_cross_engine_replay_drift_gate (PR #16883)."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from src.shared.python.motion_matching.stage1_cross_engine_replay_drift_gate import (
    CANONICAL_GRAVITY_M_S2,
    CrossEngineContextMismatchError,
    CrossEngineContractError,
    CrossEngineDriftBudgetsV1,
    EngineRolloutTraceV1,
    OpenLoopIsolationViolationError,
    evaluate_cross_engine_replay_drift,
)

pytestmark = pytest.mark.unit

MODEL_SHA = "a" * 64
CAPTURE_SHA = "b" * 64


def _trace(engine_id: str = "mujoco") -> EngineRolloutTraceV1:
    t_s = np.linspace(0.0, 0.20, 21, dtype=np.float64)
    q = np.zeros((21, 4), dtype=np.float64)
    q[:, 0] = 1.0
    v = np.zeros((21, 4), dtype=np.float64)
    pos = np.zeros((21, 1, 3), dtype=np.float64)
    mask = np.ones((21, 1), dtype=np.bool_)
    energy = np.full(21, 42.0, dtype=np.float64)
    return EngineRolloutTraceV1(
        capture_id="audit_001",
        engine_id=engine_id,
        frame_id="z_up_rh",
        gravity_m_s2=CANONICAL_GRAVITY_M_S2,
        model_sha256=MODEL_SHA,
        capture_sha256=CAPTURE_SHA,
        timestamps_s=t_s,
        q=q,
        v=v,
        marker_pos_m=pos,
        valid_marker_mask=mask,
        total_energy_j=energy,
    )


def test_p0_1_quaternion_antipodal_and_geodesic_error() -> None:
    anc = _trace("mujoco")
    rep_flip = replace(anc, engine_id="pinocchio", q=-anc.q)
    rec = evaluate_cross_engine_replay_drift(anc, rep_flip)
    assert rec.admitted is True and rec.q_max_drift_rad <= 1e-12

    theta = 0.015
    axis = np.array([1.0, 1.0, 1.0], dtype=np.float64) / math.sqrt(3.0)
    u_rot = np.array([math.cos(theta / 2.0), *(axis * math.sin(theta / 2.0))])
    q_rot = np.tile(u_rot, (21, 1))
    rec_rot = evaluate_cross_engine_replay_drift(
        anc, replace(anc, engine_id="drake", q=q_rot)
    )
    assert rec_rot.admitted is False and "Q_DRIFT_EXCEEDED" in rec_rot.rejection_reasons
    assert abs(rec_rot.q_max_drift_rad - theta) <= 1e-12


def test_p0_2_translational_q_columns_not_pooled_into_rad_metric() -> None:
    # Explicit floating-base layout: [x,y,z] metres, [qw,qx,qy,qz], angles.
    anc0 = _trace("mujoco")
    q_a = np.column_stack([np.zeros((21, 3)), anc0.q, np.zeros((21, 1))])
    v_a = np.zeros((21, 8), dtype=np.float64)
    anc = replace(
        anc0,
        q=q_a,
        v=v_a,
        quat_wxyz_slices=((3, 7),),
        trans_slices=((0, 3),),
    )
    q_r = q_a.copy()
    q_r[1:, 0] = 4.0e-3  # 4 mm root drift, zero angular error
    rec = evaluate_cross_engine_replay_drift(
        anc, replace(anc, engine_id="pinocchio", q=q_r)
    )
    assert rec.q_max_drift_rad <= 1e-12
    assert rec.admitted is False
    assert "Q_TRANS_DRIFT_EXCEEDED" in rec.rejection_reasons


def test_p0_2_translational_v_columns_not_pooled_into_rad_s_metric() -> None:
    anc0 = _trace("mujoco")
    q_a = np.column_stack([np.zeros((21, 3)), anc0.q, np.zeros((21, 1))])
    v_a = np.zeros((21, 8), dtype=np.float64)
    anc = replace(
        anc0,
        q=q_a,
        v=v_a,
        quat_wxyz_slices=((3, 7),),
        trans_slices=((0, 3),),
    )
    v_r = v_a.copy()
    v_r[1:, 1] = 0.1  # 0.1 m/s linear drift, zero angular velocity error
    rec = evaluate_cross_engine_replay_drift(
        anc, replace(anc, engine_id="pinocchio", v=v_r)
    )
    assert rec.v_max_drift_rad_s <= 1e-12
    assert rec.admitted is False
    assert "V_TRANS_DRIFT_EXCEEDED" in rec.rejection_reasons


def test_p1_1_rejects_extreme_dt_jump() -> None:
    t_bad = np.array([0.0, 0.001, 0.002, 0.003, 10.0], dtype=np.float64)
    anc = replace(
        _trace("mujoco"),
        timestamps_s=t_bad,
        q=np.zeros((5, 2)),
        v=np.zeros((5, 2)),
        marker_pos_m=np.zeros((5, 1, 3)),
        valid_marker_mask=np.ones((5, 1), dtype=np.bool_),
        total_energy_j=np.full(5, 10.0),
    )
    with pytest.raises(CrossEngineContextMismatchError):
        evaluate_cross_engine_replay_drift(anc, replace(anc, engine_id="pinocchio"))


def test_p1_2_rejects_int64_above_2_pow_53() -> None:
    anc = _trace("mujoco")
    q_a = np.full((21, 4), 2**53, dtype=np.int64)
    q_r = np.full((21, 4), 2**53 + 1, dtype=np.int64)
    with pytest.raises(CrossEngineContractError):
        evaluate_cross_engine_replay_drift(
            replace(anc, q=q_a), replace(anc, engine_id="pinocchio", q=q_r)
        )


def test_p2_1_rejects_initial_energy_mismatch() -> None:
    anc = _trace("mujoco")
    rep = replace(anc, engine_id="pinocchio", total_energy_j=np.full(21, 420.0))
    rec = evaluate_cross_engine_replay_drift(anc, rep)
    assert rec.admitted is False and "ENERGY_DRIFT_EXCEEDED" in rec.rejection_reasons


def test_p2_2_rejects_frame0_offset_masked_by_later_scale() -> None:
    # Explicitly declare no quaternion slices so q stays an angular vector;
    # a later-frame magnitude must not widen the frame-0 tolerance.
    anc = replace(_trace("mujoco"), quat_wxyz_slices=(), trans_slices=())
    q_a = anc.q.copy()
    q_a[10, 0] = 1.0e10
    q_r = q_a.copy()
    q_r[0, 0] += 1.0e-2
    with pytest.raises(OpenLoopIsolationViolationError):
        evaluate_cross_engine_replay_drift(
            replace(anc, q=q_a), replace(anc, engine_id="pinocchio", q=q_r)
        )


def test_p0_1_rejects_non_unit_quaternion() -> None:
    anc = _trace("mujoco")
    q_bad = anc.q.copy()
    q_bad[5, 0] = 2.0
    with pytest.raises(CrossEngineContractError):
        evaluate_cross_engine_replay_drift(
            replace(anc, q=q_bad), replace(anc, engine_id="pinocchio")
        )


@pytest.mark.parametrize(
    "bad_val", [True, False, float("nan"), float("inf"), -1.0, "0.001"]
)
def test_numeric_hygiene_budgets(bad_val: object) -> None:
    with pytest.raises(CrossEngineContractError):
        CrossEngineDriftBudgetsV1(max_pos_rms_m=bad_val)  # type: ignore[arg-type]
