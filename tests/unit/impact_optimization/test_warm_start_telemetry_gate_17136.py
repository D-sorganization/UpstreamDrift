"""Verifier recompute and scale/overflow hardening for the SHOW-C5 gate (#17136)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.impact_optimization import (
    warm_start_telemetry_gate as telemetry_gate,
)
from src.shared.python.impact_optimization.warm_start_telemetry_gate import (
    BindingJointMargin,
    ContinuationStepCandidate,
    GateTolerances,
    JointLimits,
    WarmStartTelemetryContractError,
    build_speed_schedule_mps,
    build_step_schedule_telemetry_report,
    interpolate_warm_start_guess,
    verify_telemetry_receipt_sha256,
)

pytestmark = pytest.mark.unit

J = ("lead_wrist", "lumbar_rot")
QMIN, QMAX = np.array([-1.0, -0.8]), np.array([1.0, 0.8])
TMIN, TMAX = np.array([-40.0, -120.0]), np.array([40.0, 120.0])
FIT = np.array([10.0, 50.0])
LO, HI = np.array([0.0, 0.0]), np.array([40.0, 40.0])
CLEAN_Q = np.array([[0.1, 0.2]])
CLEAN_TAU = np.array([[15.0, 60.0]])


def _cand(
    i: int,
    target_mph: float,
    achieved_mph: float | None = None,
    *,
    q: np.ndarray | None = None,
    tau: np.ndarray | None = None,
    **errs: float,
) -> ContinuationStepCandidate:
    zt = np.array([1.2, -0.8])
    zv = np.array([3.8, 2.3])
    errors: dict[str, float] = {
        "face_err_deg": 0.2,
        "path_err_deg": 0.5,
        "aoa_err_deg": 0.3,
    }
    errors.update(errs)
    return ContinuationStepCandidate(
        step_index=i,
        target_speed_mps=target_mph * telemetry_gate.MPH_TO_MPS,
        achieved_speed_mps=(target_mph if achieved_mph is None else achieved_mph)
        * telemetry_gate.MPH_TO_MPS,
        theta_opt_nm=FIT + 1.0,
        q_traj_rad=CLEAN_Q if q is None else q,
        tau_traj_nm=CLEAN_TAU if tau is None else tau,
        a_ztcf_rad_s2=zt,
        a_zvcf_rad_s2=zv,
        a_full_rad_s2=zt + zv,
        **errors,
    )


def _report(*cands: ContinuationStepCandidate):  # type: ignore[no-untyped-def]
    return build_step_schedule_telemetry_report(
        run_id="show_c5_17136",
        joint_names=J,
        theta_fit_nm=FIT,
        limits=JointLimits(QMIN, QMAX, TMIN, TMAX),
        candidates=cands,
    )


def _resealed(report, **changes: object):  # type: ignore[no-untyped-def]
    """Rebuild the receipt so a forgery carries a self-consistent digest."""
    draft = replace(report, receipt_sha256=telemetry_gate.EMPTY_SHA256, **changes)
    forged = replace(
        draft, receipt_sha256=telemetry_gate._canon(telemetry_gate._payload(draft))
    )
    assert forged.receipt_sha256 == telemetry_gate._canon(
        telemetry_gate._payload(forged)
    )
    return forged


def _ladder(*targets_mph: float) -> tuple[ContinuationStepCandidate, ...]:
    return tuple(_cand(i, t) for i, t in enumerate(targets_mph))


def test_d2_a_resealed_step_with_breaching_errors_never_verifies() -> None:
    report = _report(*_ladder(100.0, 125.0))
    assert verify_telemetry_receipt_sha256(report) is True
    forged_step = replace(
        report.accepted_steps[0],
        face_err_deg=99.0,
        path_err_deg=99.0,
        aoa_err_deg=99.0,
    )
    forged = _resealed(
        report,
        accepted_steps=(forged_step,),
        reached_target_125_mph=True,
        stopping_reason=None,
        max_feasible_speed_mps=None,
        max_feasible_speed_mph=None,
    )
    assert verify_telemetry_receipt_sha256(forged) is False


def test_d2_a_resealed_reached_flag_without_a_125_rung_never_verifies() -> None:
    report = _report(*_ladder(100.0))
    assert report.stopping_reason == "SCHEDULE_EXHAUSTED_BELOW_TARGET"
    forged = _resealed(report, reached_target_125_mph=True, stopping_reason=None)
    assert verify_telemetry_receipt_sha256(forged) is False


def test_d2_a_resealed_max_feasible_speed_must_match_the_accepted_ladder() -> None:
    report = _report(*_ladder(100.0, 105.0))
    forged = _resealed(
        report,
        max_feasible_speed_mph=125.0,
        max_feasible_speed_mps=125.0 * telemetry_gate.MPH_TO_MPS,
    )
    assert verify_telemetry_receipt_sha256(forged) is False


def test_d2_a_resealed_torque_stop_needs_a_violated_clearance() -> None:
    report = _report(
        _cand(0, 100.0),
        _cand(1, 125.0, tau=np.array([[42.5, 110.0]])),
    )
    assert report.stopping_reason == "TORQUE_OR_ROM_VIOLATION"
    assert report.stopping_binding_joints[0].min_clearance < 0.0
    laundered = replace(report.stopping_binding_joints[0], min_clearance=1e-9)
    forged = _resealed(report, stopping_binding_joints=(laundered,))
    assert verify_telemetry_receipt_sha256(forged) is False


def test_d2_a_resealed_accepted_step_must_stay_inside_its_speed_tolerance() -> None:
    report = _report(*_ladder(100.0, 125.0))
    step = report.accepted_steps[0]
    missed = float(step.target_speed_mps) + 1.0
    forged_step = replace(
        step,
        achieved_speed_mps=missed,
        achieved_speed_mph=missed / telemetry_gate.MPH_TO_MPS,
    )
    forged = _resealed(report, accepted_steps=(forged_step, report.accepted_steps[1]))
    assert verify_telemetry_receipt_sha256(forged) is False


def test_d2_a_resealed_binding_margin_must_be_binding() -> None:
    report = _report(*_ladder(100.0, 125.0))
    step = report.accepted_steps[0]
    negative = BindingJointMargin(
        constraint_kind="joint_rom",
        joint_name="lumbar_rot",
        bound_side="upper",
        min_clearance=-0.5,
        is_binding=True,
    )
    forged = _resealed(
        report,
        accepted_steps=(replace(step, binding_joints=(negative,)),)
        + report.accepted_steps[1:],
    )
    assert verify_telemetry_receipt_sha256(forged) is False


def test_d2_a_resealed_exhausted_stop_needs_in_tolerance_clearances() -> None:
    report = _report(*_ladder(100.0))
    assert report.stopping_reason == "SCHEDULE_EXHAUSTED_BELOW_TARGET"
    violated = BindingJointMargin(
        constraint_kind="joint_rom",
        joint_name="lumbar_rot",
        bound_side="upper",
        min_clearance=-0.5,
        is_binding=True,
    )
    forged = _resealed(report, stopping_binding_joints=(violated,))
    assert verify_telemetry_receipt_sha256(forged) is False


def test_d2_a_resealed_exhausted_stop_without_steps_names_no_joints() -> None:
    report = _report(*_ladder(100.0))
    assert report.stopping_reason == "SCHEDULE_EXHAUSTED_BELOW_TARGET"
    in_tolerance = BindingJointMargin(
        constraint_kind="actuator_torque",
        joint_name="lead_wrist",
        bound_side="upper",
        min_clearance=5e-5,
        is_binding=True,
    )
    forged = _resealed(
        report,
        accepted_steps=(),
        max_feasible_speed_mps=None,
        max_feasible_speed_mph=None,
        stopping_binding_joints=(in_tolerance,),
    )
    assert verify_telemetry_receipt_sha256(forged) is False


def test_d2_a_resealed_reached_report_may_not_name_stopping_joints() -> None:
    report = _report(*_ladder(100.0, 125.0))
    stray = BindingJointMargin(
        constraint_kind="actuator_torque",
        joint_name="lead_wrist",
        bound_side="upper",
        min_clearance=5e-5,
        is_binding=True,
    )
    forged = _resealed(report, stopping_binding_joints=(stray,))
    assert verify_telemetry_receipt_sha256(forged) is False


def test_d2_a_resealed_unknown_stop_reason_never_verifies() -> None:
    report = _report(*_ladder(100.0))
    forged = _resealed(report, stopping_reason="LOOKS_FINE_TO_ME")
    assert verify_telemetry_receipt_sha256(forged) is False


@pytest.mark.parametrize(
    "cands",
    [
        _ladder(100.0, 125.0),
        _ladder(100.0, 110.0),
        (_cand(0, 100.0, 130.0),),
        (_cand(0, 100.0), _cand(1, 125.0, tau=np.array([[42.5, 110.0]]))),
    ],
    ids=["reached", "exhausted", "speed-miss", "torque-stop"],
)
def test_d2_legitimate_reports_verify_in_every_stop_mode(
    cands: tuple[ContinuationStepCandidate, ...],
) -> None:
    report = _report(*cands)
    assert verify_telemetry_receipt_sha256(report) is True
    assert verify_telemetry_receipt_sha256(_resealed(report)) is True


@pytest.mark.parametrize("scale", [5.0, 1e3, 1e6])
def test_d3_closure_tolerance_follows_the_acceleration_scale(scale: float) -> None:
    zt = np.array([scale / 2.0, -scale / 3.0])
    zv = np.array([scale - zt[0], -scale - zt[1]])
    full = zt + zv
    full[0] = np.nextafter(full[0], np.inf)
    cand = ContinuationStepCandidate(
        step_index=0,
        target_speed_mps=100.0 * telemetry_gate.MPH_TO_MPS,
        achieved_speed_mps=100.0 * telemetry_gate.MPH_TO_MPS,
        theta_opt_nm=FIT,
        q_traj_rad=CLEAN_Q,
        tau_traj_nm=CLEAN_TAU,
        a_ztcf_rad_s2=zt,
        a_zvcf_rad_s2=zv,
        a_full_rad_s2=full,
        face_err_deg=0.2,
        path_err_deg=0.5,
        aoa_err_deg=0.3,
    )
    report = _report(cand)
    assert verify_telemetry_receipt_sha256(report) is True


@pytest.mark.parametrize("scale", [5.0, 1e6])
def test_d3_a_real_closure_breach_still_fails_at_every_scale(scale: float) -> None:
    zt = np.array([scale / 2.0, -scale / 3.0])
    zv = np.array([scale - zt[0], -scale - zt[1]])
    full = zt + zv
    full[0] = full[0] + 1e-2
    cand = ContinuationStepCandidate(
        step_index=0,
        target_speed_mps=100.0 * telemetry_gate.MPH_TO_MPS,
        achieved_speed_mps=100.0 * telemetry_gate.MPH_TO_MPS,
        theta_opt_nm=FIT,
        q_traj_rad=CLEAN_Q,
        tau_traj_nm=CLEAN_TAU,
        a_ztcf_rad_s2=zt,
        a_zvcf_rad_s2=zv,
        a_full_rad_s2=full,
        face_err_deg=0.2,
        path_err_deg=0.5,
        aoa_err_deg=0.3,
    )
    with pytest.raises(WarmStartTelemetryContractError):
        _report(cand)


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(
            lambda: interpolate_warm_start_guess(
                theta_prev_nm=np.array([10.0, 20.0]),
                v_prev_mps=44.704,
                v_next_mps=46.9392,
                tau_min_nm=LO,
                tau_max_nm=HI,
                trust_radius_nm=10**400,
            ),
            id="trust-radius",
        ),
        pytest.param(
            lambda: interpolate_warm_start_guess(
                theta_prev_nm=np.array([10.0, 20.0]),
                v_prev_mps=10**400,
                v_next_mps=46.9392,
                tau_min_nm=LO,
                tau_max_nm=HI,
                trust_radius_nm=1.0,
            ),
            id="v-prev",
        ),
        pytest.param(lambda: build_speed_schedule_mps((10**400,)), id="speed"),
    ],
)
def test_d4_an_int_beyond_float_range_is_a_contract_error(call) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(WarmStartTelemetryContractError):
        call()


@pytest.mark.parametrize(
    "v_prev2_mps", [1e-308, -1e308], ids=["overflowing-slope", "infinite-slope"]
)
def test_d5_a_non_finite_interpolant_is_refused(v_prev2_mps: float) -> None:
    with pytest.raises(WarmStartTelemetryContractError, match="finite"):
        interpolate_warm_start_guess(
            theta_prev_nm=np.array([10.0, 20.0]),
            v_prev_mps=1e308,
            v_next_mps=-1e308,
            tau_min_nm=LO,
            tau_max_nm=HI,
            trust_radius_nm=1e6,
            theta_prev2_nm=np.array([0.0, 0.0]),
            v_prev2_mps=v_prev2_mps,
        )


def test_d5_a_finite_interpolant_still_extrapolates_within_the_trust_region() -> None:
    guess = interpolate_warm_start_guess(
        theta_prev_nm=np.array([10.0, 20.0]),
        v_prev_mps=46.9392,
        v_next_mps=49.1744,
        tau_min_nm=LO,
        tau_max_nm=HI,
        trust_radius_nm=3.0,
        theta_prev2_nm=np.array([8.0, 16.0]),
        v_prev2_mps=44.704,
    )
    assert np.linalg.norm(guess - np.array([10.0, 20.0])) == pytest.approx(
        3.0, abs=1e-12
    )
    assert np.all(guess >= LO) and np.all(guess <= HI)


def test_d2_recompute_leaves_the_receipt_contract_untouched() -> None:
    report = _report(*_ladder(100.0, 125.0))
    assert report.tolerances == GateTolerances()
    assert (
        verify_telemetry_receipt_sha256(replace(report, receipt_sha256="0" * 64))
        is False
    )


_OVER_TORQUE = np.array([[42.5, 110.0]])
_EXHAUSTED = "SCHEDULE_EXHAUSTED_BELOW_TARGET"


def test_d2_a_torque_stop_relabelled_exhausted_with_laundered_joints_fails() -> None:
    report = _report(_cand(0, 100.0), _cand(1, 125.0, tau=_OVER_TORQUE))
    assert report.stopping_reason == "TORQUE_OR_ROM_VIOLATION"
    laundered = tuple(
        replace(m, min_clearance=5e-5) for m in report.stopping_binding_joints
    )
    forged = _resealed(
        report, stopping_reason=_EXHAUSTED, stopping_binding_joints=laundered
    )
    assert verify_telemetry_receipt_sha256(forged) is False


def test_d2_a_first_rung_torque_stop_relabelled_exhausted_never_verifies() -> None:
    report = _report(_cand(0, 100.0, tau=_OVER_TORQUE))
    assert report.stopping_reason == "TORQUE_OR_ROM_VIOLATION"
    assert report.accepted_steps == ()
    forged = _resealed(report, stopping_reason=_EXHAUSTED, stopping_binding_joints=())
    assert verify_telemetry_receipt_sha256(forged) is False


def test_d2_an_exhausted_stop_repeats_the_last_rung_binding_joints() -> None:
    report = _report(_cand(0, 100.0, tau=np.array([[40.0, 60.0]])))
    assert report.stopping_reason == _EXHAUSTED
    assert report.stopping_binding_joints == report.accepted_steps[-1].binding_joints
    assert report.stopping_binding_joints
    assert verify_telemetry_receipt_sha256(report) is True
    forged = _resealed(report, stopping_binding_joints=())
    assert verify_telemetry_receipt_sha256(forged) is False


def test_d2_a_reached_ladder_relabelled_exhausted_never_verifies() -> None:
    report = _report(*_ladder(100.0, 125.0))
    forged = _resealed(report, reached_target_125_mph=False, stopping_reason=_EXHAUSTED)
    assert verify_telemetry_receipt_sha256(forged) is False
