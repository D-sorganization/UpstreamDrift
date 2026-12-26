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
    q_rot[0] = anc.q[0]  # Frame-0 is the locked initial pose, not horizon motion.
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


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_p0_3_quaternion_geodesic_normalizes_within_unit_tol() -> None:
    """Valid near-unit quaternions must neither hide a rotation nor fabricate drift."""
    anc0 = _trace("mujoco")
    # Norm 1 + 9e-7 passes _QUAT_NORM_TOL (1e-6); a 5.5 mrad rotation exceeds the
    # 5.0 mrad ceiling and must be rejected rather than masked by unnormalized dot.
    theta = 5.5e-3
    scale_hi = 1.0 + 9.0e-7
    q_a = anc0.q * scale_hi
    u_rot = np.array([math.cos(theta / 2.0), math.sin(theta / 2.0), 0.0, 0.0])
    q_r = np.tile(u_rot * scale_hi, (21, 1))
    q_r[0] = q_a[0]  # Frame-0 is the locked initial pose, not horizon motion.
    rec = evaluate_cross_engine_replay_drift(
        replace(anc0, q=q_a), replace(anc0, engine_id="pinocchio", q=q_r)
    )
    _req(
        rec.admitted is False and "Q_DRIFT_EXCEEDED" in rec.rejection_reasons,
        "Near-unit norm slack must not hide >5 mrad quaternion drift",
    )
    _req(
        abs(rec.q_max_drift_rad - theta) <= 1e-12,
        f"Expected {theta}, got {rec.q_max_drift_rad}",
    )

    # Identical quaternions with norm 1 - 9e-7 must report zero geodesic drift.
    q_lo = anc0.q * (1.0 - 9.0e-7)
    rec_same = evaluate_cross_engine_replay_drift(
        replace(anc0, q=q_lo), replace(anc0, engine_id="drake", q=q_lo.copy())
    )
    _req(
        rec_same.admitted is True and rec_same.q_max_drift_rad <= 1e-12,
        f"Identical near-unit quats fabricated drift {rec_same.q_max_drift_rad}",
    )

    # Orthogonal unit quaternions represent a pi rad 3D rotation.
    q_orth = np.zeros_like(anc0.q)
    q_orth[:, 1] = 1.0
    q_orth[0] = anc0.q[0]  # Frame-0 is the locked initial pose, not horizon motion.
    rec_pi = evaluate_cross_engine_replay_drift(
        anc0, replace(anc0, engine_id="drake", q=q_orth)
    )
    _req(
        rec_pi.admitted is False and abs(rec_pi.q_max_drift_rad - math.pi) <= 1e-12,
        f"Expected pi, got {rec_pi.q_max_drift_rad}",
    )


def test_p0_4_frame0_isolation_enforced_on_translational_q_and_v() -> None:
    """Sub-budget Frame-0 translational q/v offsets must raise isolation error."""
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
    q_bad0 = q_a.copy()
    q_bad0[0, 0] = 1.0e-3  # below max_q_trans_drift_m (2e-3)
    with pytest.raises(OpenLoopIsolationViolationError):
        evaluate_cross_engine_replay_drift(
            anc, replace(anc, engine_id="pinocchio", q=q_bad0)
        )
    v_bad0 = v_a.copy()
    v_bad0[0, 1] = 1.0e-2  # below max_v_trans_drift_m_s (2e-2)
    with pytest.raises(OpenLoopIsolationViolationError):
        evaluate_cross_engine_replay_drift(
            anc, replace(anc, engine_id="pinocchio", v=v_bad0)
        )


@pytest.mark.parametrize("bad_slices", [False, 0, "", []])
def test_p1_3_rejects_falsy_non_tuple_layout_slices(bad_slices: object) -> None:
    anc = _trace("mujoco")
    with pytest.raises(CrossEngineContractError):
        evaluate_cross_engine_replay_drift(
            replace(
                anc,
                quat_wxyz_slices=bad_slices,  # type: ignore[arg-type]
                trans_slices=(),
            ),
            replace(anc, engine_id="pinocchio", quat_wxyz_slices=(), trans_slices=()),
        )
    with pytest.raises(CrossEngineContractError):
        evaluate_cross_engine_replay_drift(
            replace(
                anc,
                quat_wxyz_slices=(),
                trans_slices=bad_slices,  # type: ignore[arg-type]
            ),
            replace(anc, engine_id="pinocchio", quat_wxyz_slices=(), trans_slices=()),
        )


def test_p1_4_rejects_masked_arrays() -> None:
    anc = _trace("mujoco")
    q_masked = np.ma.masked_array(anc.q.copy(), mask=np.zeros_like(anc.q, dtype=bool))
    with pytest.raises(CrossEngineContractError):
        evaluate_cross_engine_replay_drift(
            replace(anc, q=q_masked), replace(anc, engine_id="pinocchio")
        )
    m_masked = np.ma.masked_array(
        anc.valid_marker_mask.copy(),
        mask=np.zeros_like(anc.valid_marker_mask, dtype=bool),
    )
    with pytest.raises(CrossEngineContractError):
        evaluate_cross_engine_replay_drift(
            replace(anc, valid_marker_mask=m_masked),
            replace(anc, engine_id="pinocchio"),
        )


def test_terminal_window_requires_two_valid_frames() -> None:
    """Terminal RMS over a single frame is not an interval claim; fail closed."""
    t_s = np.array([0.0, 0.2, 0.4, 0.6, 0.79, 1.0], dtype=np.float64)
    anc = replace(
        _trace("mujoco"),
        timestamps_s=t_s,
        q=np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (6, 1)),
        v=np.zeros((6, 4)),
        marker_pos_m=np.zeros((6, 1, 3)),
        valid_marker_mask=np.ones((6, 1), dtype=np.bool_),
        total_energy_j=np.full(6, 42.0),
    )
    with pytest.raises(CrossEngineContextMismatchError):
        evaluate_cross_engine_replay_drift(anc, replace(anc, engine_id="pinocchio"))
    # Two terminal frames on the clock, but only one carries a valid marker.
    anc21 = _trace("mujoco")
    mask = np.ones((21, 1), dtype=np.bool_)
    mask[:-1, 0] = False
    masked = replace(anc21, valid_marker_mask=mask)
    with pytest.raises(CrossEngineContextMismatchError):
        evaluate_cross_engine_replay_drift(
            masked, replace(masked, engine_id="pinocchio")
        )


def _rotated_q(theta: float) -> np.ndarray:
    """Unit wxyz quaternion for a rotation of ``theta`` rad about z."""
    half = 0.5 * theta
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def test_frame0_antipodal_quaternion_is_the_same_pose_not_motion() -> None:
    """q and -q are the same rotation: Frame-0 must compare equal, not as motion."""
    anc = _trace("mujoco")
    rec = evaluate_cross_engine_replay_drift(
        anc, replace(anc, engine_id="pinocchio", q=-anc.q)
    )
    _req(rec.admitted is True, "Antipodal Frame-0 pose must be admitted")
    _req(
        rec.q_max_drift_rad <= 1e-12,
        f"Antipodal Frame-0 pose counted as motion: {rec.q_max_drift_rad}",
    )


def test_frame0_genuine_initial_rotation_rejected_as_initial_pose() -> None:
    """A real initial rotation is a bad initial pose, not horizon drift."""
    anc = _trace("mujoco")
    # 1 mrad sits well below max_q_drift_rad (5 mrad): the horizon budget
    # would silently admit it if Frame-0 were not locked separately.
    q_r = np.tile(_rotated_q(1.0e-3), (21, 1))
    with pytest.raises(OpenLoopIsolationViolationError) as excinfo:
        evaluate_cross_engine_replay_drift(
            anc, replace(anc, engine_id="pinocchio", q=q_r)
        )
    _req(
        "initial pose" in str(excinfo.value).lower(),
        f"Error must name the initial pose, got: {excinfo.value}",
    )


def test_frame0_initial_pose_mismatch_never_routed_to_horizon_budget() -> None:
    """Inert check: a mismatch under the horizon ceiling must still never be routed there."""
    anc = _trace("mujoco")
    # 4.9 mrad is just under max_q_drift_rad: if Frame-0 were routed to the
    # whole-horizon budget it would be admitted as bounded drift.
    q_r = np.tile(_rotated_q(4.9e-3), (21, 1))
    routed = False
    try:
        rec = evaluate_cross_engine_replay_drift(
            anc, replace(anc, engine_id="pinocchio", q=q_r)
        )
    except OpenLoopIsolationViolationError as exc:
        _req("initial pose" in str(exc).lower(), "Must name the initial pose")
    else:
        routed = bool(rec.admitted or "Q_DRIFT_EXCEEDED" in rec.rejection_reasons)
    # Explicit raise (not ``assert``) so ``python -O`` cannot strip the check.
    _req(not routed, "Initial-pose mismatch was routed to the horizon drift budget")


def test_clock_alignment_is_absolute_not_rebased_to_first_sample() -> None:
    """Timestamps are declared absolute clocks; a stream is never rebased on its first sample."""
    anc = _trace("mujoco")
    offset = 0.05
    anc_off = replace(anc, timestamps_s=anc.timestamps_s + offset)
    rec = evaluate_cross_engine_replay_drift(
        anc_off, replace(anc_off, engine_id="pinocchio")
    )
    _req(rec.admitted is True, "Identical declared clocks must admit despite offset")
    with pytest.raises(CrossEngineContextMismatchError):
        evaluate_cross_engine_replay_drift(anc_off, replace(anc, engine_id="pinocchio"))
