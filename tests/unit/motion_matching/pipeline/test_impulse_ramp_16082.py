"""#16082 Option B: exact impulse-ramp smoothing through the ball impact.

The ball impulse ``p`` steps the generalized velocity by ``dv = P J^T p``
(``P`` the constrained inverse inertia). The tracking reference subtracts the
ramp ``dv (t - t_i) H(t - t_i)``, low-passes the swing continuously and adds the
ramp back, so every coordinate jumps by exactly its physical ``dv`` and by
nothing else. Without a usable impulse the swing is smoothed continuously (no
split) and the receipt states why.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.shared.python.motion_matching.impact_force import (
    ImpactForce,
    impulse_velocity_jump,
)
from src.shared.python.motion_matching.pipeline import reference as ref

pytestmark = pytest.mark.unit

RATE = 360.0
N = 721
T_I = 1.0013  # impact between samples 360 and 361
NORMAL = np.array([0.0, 1.0, 0.0])
#: face position = A @ q: coordinate 0 drives the face, 1 a little, 2 not at all
A = np.array([[0.2, 0.05, 0.0], [-1.1, -0.3, 0.0], [0.0, 0.1, 0.0]])
#: constrained inverse inertia; coordinate 2 (a "foot") has no mobility
MINV = np.array([[4.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 0.0]])


def _poses(q):  # noqa: ANN001, ANN202
    pose = np.eye(4)
    pose[:3, 3] = A @ np.asarray(q, dtype=float)
    return {"face": pose}


def _accel(q, v, f):  # noqa: ANN001, ANN202
    """Linear in ``f``; the velocity-dependent part cancels in differences."""
    return MINV @ np.asarray(f, dtype=float) + 0.3 * np.asarray(v) ** 2


SIM = SimpleNamespace(frame_poses=_poses, applied_force_acceleration=_accel)


def _plan() -> ImpactForce:
    return ImpactForce(
        frame="face",
        point_in_frame=np.zeros(3),
        axis_in_frame=NORMAL,
        t_start_s=T_I,
        swing_span_s=(0.0, (N - 1) / RATE),
    )


def _times() -> np.ndarray:
    return np.arange(N) / RATE


def _lane(plan: ImpactForce | None, *, enabled: bool = True) -> SimpleNamespace:
    """A tracking lane impacting at ``T_I``; ``enabled`` is the ramp opt-in."""
    return SimpleNamespace(
        rate_hz=RATE,
        impact_index=360,
        impact_time_s=T_I,
        ball_impact=plan,
        pre_contact_cutoff_hz=None,
        impulse_ramp_enabled=enabled,
    )


def test_jump_is_the_constrained_inverse_inertia_times_the_ball_impulse() -> None:
    q, v = np.array([0.1, 0.2, 0.3]), np.array([-30.0, 2.0, 1.0])
    dv, hit = impulse_velocity_jump(_plan(), q, v, _poses, _accel)
    np.testing.assert_allclose(dv, MINV @ A.T @ hit.impulse_on_club_n_s, atol=1e-6)
    assert dv[2] == 0.0  # no mobility, no jump
    assert hit.approach_speed_mps == pytest.approx(NORMAL @ A @ v, rel=1e-6)


def test_ramp_smoothing_steps_each_coordinate_by_exactly_its_dv() -> None:
    t = _times()
    smooth = np.c_[np.sin(2 * t), 0.5 * np.cos(3 * t), 0.2 * t**2]
    dv = np.array([-14.0, 3.0, 0.0])
    ramp = ref.ImpulseRamp(time_s=T_I, dv=dv)
    out = ref.smooth_reference(smooth + ramp.of(t), RATE, 12.0, impulse_ramp=ramp)
    k = int(np.searchsorted(t, T_I)) - 1  # last pre-contact sample
    vel = np.diff(out, axis=0) * RATE
    jump = vel[k + 1] - vel[k - 1]  # across the sample interval holding t_i
    np.testing.assert_allclose(jump, dv, atol=0.05)  # smooth part moves < 0.05
    assert abs(jump[2]) < 0.05  # zero dv: continuous, no seam artifact
    np.testing.assert_allclose(out - ramp.of(t), smooth, atol=2e-3)  # no ringing


def test_finite_contact_ramp_is_the_exact_constant_force_displacement() -> None:
    ramp = ref.ImpulseRamp(time_s=1.0, dv=np.array([2.0]), duration_s=0.5)
    t = np.array([0.5, 1.0, 1.25, 1.5, 2.0])
    np.testing.assert_allclose(ramp.of(t)[:, 0], [0.0, 0.0, 0.125, 0.5, 1.5])


def test_ramp_is_the_fixed_point_of_the_smoothed_pre_impact_state() -> None:
    t = _times()
    q = np.c_[-30.0 * t, 2.0 * t, 1.0 * t] + 0.01 * np.sin(5 * t)[:, None]
    ramp = ref.impulse_ramp(q, RATE, 12.0, impact_time_s=T_I, plan=_plan(), sim=SIM)
    smooth_free = ref.smooth_reference(q, RATE, 12.0, impulse_ramp=ramp) - ramp.of(t)
    q_i = np.array([np.interp(T_I, t, c) for c in smooth_free.T])
    v_minus = np.array(
        [np.interp(T_I, t, c) for c in np.gradient(smooth_free, t, axis=0).T]
    )
    expected, _ = impulse_velocity_jump(_plan(), q_i, v_minus, _poses, _accel)
    np.testing.assert_allclose(
        ramp.dv, expected, rtol=10 * ref.RAMP_FIXED_POINT_RTOL, atol=0.0
    )
    assert ramp.dv[2] == 0.0 and ramp.dv[0] > 0.0  # brakes the -30 rad/s swing
    record = ramp.record()
    assert record["time_s"] == T_I and record["impulse_on_club_n_s"] is not None


def test_lane_without_a_usable_impulse_is_smoothed_continuously_with_a_reason() -> None:
    t = _times()
    q = np.c_[np.sin(2 * t), np.cos(t), t]
    lane = _lane(None)
    out = ref.smooth_lane(q, lane, 12.0, sim=SIM)
    np.testing.assert_allclose(out, ref.smooth_reference(q, RATE, 12.0))
    assert lane.impulse_ramp_report == {
        "applied": False,
        "reason": "no ball impact plan: impulse ramp unavailable, smoothed without a split",
    }


def test_lane_with_an_impulse_gets_the_ramp_and_its_record() -> None:
    t = _times()
    q = np.c_[-30.0 * t, 2.0 * t, 1.0 * t]
    lane = _lane(_plan())
    out = ref.smooth_lane(q, lane, 12.0, sim=SIM)
    ramp = ref.impulse_ramp(q, RATE, 12.0, impact_time_s=T_I, plan=_plan(), sim=SIM)
    np.testing.assert_allclose(
        out, ref.smooth_reference(q, RATE, 12.0, impulse_ramp=ramp)
    )
    assert lane.impulse_ramp_report["applied"] is True
    np.testing.assert_allclose(lane.impulse_ramp_report["dv"], ramp.dv)


def test_rtol_is_tied_to_the_face_jacobian_step() -> None:
    from src.shared.python.motion_matching.impact_force import JACOBIAN_FD_STEP

    floor = np.finfo(float).eps / JACOBIAN_FD_STEP
    np.testing.assert_allclose(ref.RAMP_FIXED_POINT_RTOL, 10.0 * floor)


def test_ramp_and_split_exclude_each_other() -> None:
    q = np.zeros((N, 3))
    with pytest.raises(ValueError, match="impact_index or impulse_ramp"):
        ref.smooth_reference(
            q,
            RATE,
            12.0,
            impact_index=360,
            impulse_ramp=ref.ImpulseRamp(time_s=T_I, dv=np.zeros(3)),
        )


def test_tracking_smoothing_refreshes_the_receipt_impact_split() -> None:
    """The receipt carries the ramp decided at tracking time, after IK."""
    t = _times()
    lane = _lane(None)
    lane.impact_split_report = lambda: {"impulse_ramp": lane.impulse_ramp_report}
    ik_report = {"impact_split": {"source": "built before tracking"}}
    q = np.c_[np.sin(2 * t), np.cos(t), t]
    out = ref.smooth_lane_into_receipt(q, lane, 12.0, sim=SIM, ik_report=ik_report)
    np.testing.assert_allclose(out, ref.smooth_reference(q, RATE, 12.0))
    assert ik_report["impact_split"]["impulse_ramp"]["applied"] is False


def test_tracking_ramp_is_opt_in_and_off_keeps_the_capture_split() -> None:
    """#16131: the ramp leads the plant latch ~7.5 ms, so it is opt-in."""
    t = _times()
    q = np.c_[-30.0 * t, 2.0 * t, 1.0 * t]
    lane = _lane(_plan(), enabled=False)
    out = ref.smooth_lane(q, lane, 12.0, sim=SIM)
    np.testing.assert_allclose(out, ref.smooth_lane(q, lane, 12.0))
    assert lane.impulse_ramp_report == {"applied": False, "reason": ref.RAMP_OFF_REASON}
