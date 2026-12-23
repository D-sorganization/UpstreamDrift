from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.impact_optimization.warm_start_telemetry_gate import (
    MPH_TO_MPS,
    ContinuationStepCandidate,
    JointLimits,
    WarmStartScheduleError,
    WarmStartTelemetryContractError,
    build_speed_schedule_mps,
    build_step_schedule_telemetry_report,
    evaluate_binding_joint_margins,
    interpolate_warm_start_guess,
    verify_telemetry_receipt_sha256,
)

pytestmark = pytest.mark.unit

J = ("lead_wrist", "lumbar_rot")
QMIN, QMAX = np.array([-1.0, -0.8]), np.array([1.0, 0.8])
TMIN, TMAX = np.array([-40.0, -120.0]), np.array([40.0, 120.0])
FIT = np.array([10.0, 50.0])


def _cand(
    i: int,
    t: float,
    a: float,
    q: np.ndarray,
    tau: np.ndarray,
    th: np.ndarray,
    **kw: object,
) -> ContinuationStepCandidate:
    zt = kw.pop("a_ztcf", np.array([1.2, -0.8]))  # type: ignore[arg-type]
    zv = kw.pop("a_zvcf", np.array([3.8, 2.3]))  # type: ignore[arg-type]
    full = kw.pop("a_full", zt + zv)  # type: ignore[operator]
    errs = {"face_err_deg": 0.2, "path_err_deg": 0.5, "aoa_err_deg": 0.3}
    errs.update(kw)  # type: ignore[arg-type]
    return ContinuationStepCandidate(
        step_index=i,
        target_speed_mps=t * MPH_TO_MPS,
        achieved_speed_mps=a * MPH_TO_MPS,
        theta_opt_nm=th,
        q_traj_rad=q,
        tau_traj_nm=tau,
        a_ztcf_rad_s2=zt,
        a_zvcf_rad_s2=zv,
        a_full_rad_s2=full,
        **errs,
    )  # type: ignore[arg-type]


def test_ac01_speed_schedule_si_parity_and_monotonicity() -> None:
    assert build_speed_schedule_mps((100.0, 112.5, 125.0)) == pytest.approx(
        (44.704, 50.292, 55.88), abs=1e-12
    )
    assert build_speed_schedule_mps() == pytest.approx(
        (44.704, 46.9392, 49.1744, 51.4096, 53.6448, 55.88), abs=1e-12
    )
    for bad in [
        (100.0, 110.0, 110.0),
        (99.9, 110.0),
        (100.0, 125.1),
        (),
        (110.0, 100.0),
    ]:
        with pytest.raises(WarmStartScheduleError):
            build_speed_schedule_mps(bad)


def test_ac02_warm_start_interpolation_clamps_box_and_trust_region() -> None:
    th0, th1 = np.array([10.0, 20.0]), np.array([16.0, 28.0])
    lo, hi = np.array([0.0, 0.0]), np.array([25.0, 32.0])
    c0, c1 = th0.copy(), th1.copy()
    g0 = interpolate_warm_start_guess(
        theta_prev_nm=th0,
        v_prev_mps=44.704,
        v_next_mps=46.9392,
        tau_min_nm=lo,
        tau_max_nm=hi,
        trust_radius_nm=5.0,
    )
    assert np.allclose(g0, th0, atol=1e-12)
    g1 = interpolate_warm_start_guess(
        theta_prev_nm=th1,
        v_prev_mps=46.9392,
        v_next_mps=49.1744,
        tau_min_nm=lo,
        tau_max_nm=hi,
        trust_radius_nm=5.0,
        theta_prev2_nm=th0,
        v_prev2_mps=44.704,
    )
    assert np.linalg.norm(g1 - th1) == pytest.approx(5.0, abs=1e-12)
    assert np.all(g1 >= lo) and np.all(g1 <= hi)
    assert np.array_equal(th0, c0) and np.array_equal(th1, c1)


def test_ac03_and_ac04_binding_margins_and_ztcf_zvcf_telemetry() -> None:
    q_ok = np.array([[0.2, 0.79995], [0.5, 0.4]])
    tau_ok = np.array([[39.99992, 80.0], [20.0, 95.0]])
    res = evaluate_binding_joint_margins(
        joint_names=J,
        q_traj_rad=q_ok,
        tau_traj_nm=tau_ok,
        q_min_rad=QMIN,
        q_max_rad=QMAX,
        tau_min_nm=TMIN,
        tau_max_nm=TMAX,
        binding_tol=1e-4,
    )
    assert res.is_feasible is True
    assert [
        (b.joint_name, b.constraint_kind, b.bound_side) for b in res.binding_joints
    ] == [
        ("lead_wrist", "actuator_torque", "upper"),
        ("lumbar_rot", "joint_rom", "upper"),
    ]
    assert res.binding_joints[0].min_clearance == pytest.approx(8e-5, abs=1e-12)
    bad = evaluate_binding_joint_margins(
        joint_names=J,
        q_traj_rad=np.array([[0.2, 0.805]]),
        tau_traj_nm=tau_ok[:1],
        q_min_rad=QMIN,
        q_max_rad=QMAX,
        tau_min_nm=TMIN,
        tau_max_nm=TMAX,
    )
    assert bad.is_feasible is False
    assert bad.violated_joints[0].min_clearance == pytest.approx(-0.005, abs=1e-12)


def _report(cands: tuple[ContinuationStepCandidate, ...], **kw: object):  # type: ignore[no-untyped-def]
    return build_step_schedule_telemetry_report(
        run_id="show_c5_test_01",
        joint_names=J,
        theta_fit_nm=FIT,
        limits=JointLimits(QMIN, QMAX, TMIN, TMAX),
        candidates=cands,
        **kw,
    )  # type: ignore[arg-type]


def test_ac05_max_feasible_early_stop_names_binding_joints_and_seals_receipt() -> None:
    c0 = _cand(
        0,
        100.0,
        100.0,
        np.array([[0.1, 0.2]]),
        np.array([[15.0, 60.0]]),
        np.array([13.0, 54.0]),
    )
    c1 = _cand(
        1,
        110.0,
        110.0,
        np.array([[0.3, 0.79995]]),
        np.array([[30.0, 90.0]]),
        np.array([16.0, 58.0]),
    )
    c2 = _cand(
        2,
        125.0,
        125.0,
        np.array([[0.4, 0.75]]),
        np.array([[42.5, 110.0]]),
        np.array([25.0, 70.0]),
    )
    report = _report((c0, c1, c2))
    assert report.reached_target_125_mph is False and len(report.accepted_steps) == 2
    assert report.max_feasible_speed_mph == pytest.approx(110.0, abs=1e-12)
    assert report.max_feasible_speed_mps == pytest.approx(110.0 * MPH_TO_MPS, abs=1e-12)
    assert report.accepted_steps[0].deviation_norm_nm == pytest.approx(5.0, abs=1e-12)
    assert report.accepted_steps[0].decomposition_contract == ("ztcf/1", "zvcf/2")
    assert report.stopping_reason == "TORQUE_OR_ROM_VIOLATION"
    assert report.stopping_binding_joints[0].joint_name == "lead_wrist"
    assert verify_telemetry_receipt_sha256(report) is True
    assert (
        verify_telemetry_receipt_sha256(replace(report, receipt_sha256="0" * 64))
        is False
    )
    assert (
        verify_telemetry_receipt_sha256(replace(report, max_feasible_speed_mph=125.0))
        is False
    )


@pytest.mark.parametrize(
    "bad_val",
    [
        True,
        np.bool_(False),
        float("nan"),
        float("inf"),
        float("-inf"),
        -1.0,
        0.0,
        "5.0",
        None,
    ],
)
def test_ac06_pre_coercion_rejects_bool_nan_inf_out_of_range_and_wrong_type(
    bad_val: object,
) -> None:
    with pytest.raises((WarmStartTelemetryContractError, TypeError)):
        interpolate_warm_start_guess(
            theta_prev_nm=np.array([10.0, 20.0]),
            v_prev_mps=44.704,
            v_next_mps=46.9392,
            tau_min_nm=np.array([0.0, 0.0]),
            tau_max_nm=np.array([40.0, 40.0]),
            trust_radius_nm=bad_val,
        )  # type: ignore[arg-type]


def test_ac06_rejects_ztcf_zvcf_closure_breach_and_wrong_frame() -> None:
    bad_cand = _cand(
        0,
        100.0,
        100.0,
        np.array([[0.1, 0.2]]),
        np.array([[15.0, 60.0]]),
        FIT.copy(),
        a_full=np.array([99.0, 99.0]),
    )
    with pytest.raises(WarmStartTelemetryContractError):
        _report((bad_cand,))
    with pytest.raises(WarmStartTelemetryContractError):
        _report((), frame_id="y_up_rh")
