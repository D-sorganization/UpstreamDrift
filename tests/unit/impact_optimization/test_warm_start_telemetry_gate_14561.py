from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from scripts.ci import check_dry_duplication_gate as dry_gate
from src.shared.python.impact_optimization import pareto_rollback_closure
from src.shared.python.impact_optimization import (
    warm_start_telemetry_gate as telemetry_gate,
)
from src.shared.python.impact_optimization.warm_start_telemetry_gate import (
    MPH_TO_MPS,
    ContinuationStepCandidate,
    GateTolerances,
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


def _clean_cand(
    i: int, target_mph: float, achieved_mph: float | None = None
) -> ContinuationStepCandidate:
    """A candidate whose clearances and impact errors are all inside tolerance."""
    return _cand(
        i,
        target_mph,
        target_mph if achieved_mph is None else achieved_mph,
        np.array([[0.1, 0.2]]),
        np.array([[15.0, 60.0]]),
        np.array([13.0, 54.0]),
    )


def _ladder(*targets_mph: float) -> tuple[ContinuationStepCandidate, ...]:
    """An all-clean speed ladder at the given strictly increasing mph targets."""
    return tuple(_clean_cand(i, t) for i, t in enumerate(targets_mph))


def test_blocker1_speed_tolerance_rejects_undershooting_rung() -> None:
    report = _report((_clean_cand(0, 100.0), _clean_cand(1, 125.0, 104.0)))
    assert len(report.accepted_steps) == 1
    assert report.accepted_steps[0].achieved_speed_mph == pytest.approx(100.0)
    assert report.stopping_reason == "SPEED_TARGET_MISS"
    assert report.reached_target_125_mph is False
    assert report.max_feasible_speed_mph == pytest.approx(100.0)
    assert verify_telemetry_receipt_sha256(report) is True


def test_blocker1_speed_tolerance_rejects_overshooting_rung() -> None:
    report = _report((_clean_cand(0, 100.0, 130.0),))
    assert report.accepted_steps == ()
    assert report.stopping_reason == "SPEED_TARGET_MISS"
    assert report.reached_target_125_mph is False
    assert report.max_feasible_speed_mps is None
    assert report.max_feasible_speed_mph is None
    assert verify_telemetry_receipt_sha256(report) is True


def test_blocker1_within_speed_tolerance_is_accepted() -> None:
    report = _report((_clean_cand(0, 100.0, 100.671),))
    assert len(report.accepted_steps) == 1
    assert report.stopping_reason == "SCHEDULE_EXHAUSTED_BELOW_TARGET"
    assert report.reached_target_125_mph is False


def test_blocker2_empty_candidate_sequence_fails_closed() -> None:
    with pytest.raises(WarmStartTelemetryContractError):
        _report(())


def test_blocker2_accept_all_ladder_reaches_target() -> None:
    report = _report(_ladder(100.0, 105.0, 110.0, 115.0, 120.0, 125.0))
    assert len(report.accepted_steps) == 6
    assert report.reached_target_125_mph is True
    assert report.stopping_reason is None
    assert report.max_feasible_speed_mph == pytest.approx(125.0, abs=1e-9)
    assert verify_telemetry_receipt_sha256(report) is True


def test_blocker2_truncated_ladder_records_explicit_stop() -> None:
    report = _report(_ladder(100.0, 105.0, 110.0, 115.0, 120.0))
    assert len(report.accepted_steps) == 5
    assert report.reached_target_125_mph is False
    assert report.stopping_reason == "SCHEDULE_EXHAUSTED_BELOW_TARGET"
    assert verify_telemetry_receipt_sha256(report) is True


def test_blocker3_nan_report_cannot_be_constructed_and_never_verifies() -> None:
    report = _report(_ladder(100.0, 125.0))
    assert verify_telemetry_receipt_sha256(report) is True
    with pytest.raises(WarmStartTelemetryContractError):
        replace(report, max_feasible_speed_mph=float("nan"))
    with pytest.raises(WarmStartTelemetryContractError):
        replace(report, max_feasible_speed_mps=float("inf"))
    nan_report = replace(report)
    object.__setattr__(nan_report, "max_feasible_speed_mph", float("nan"))
    assert verify_telemetry_receipt_sha256(nan_report) is False


def test_blocker3_nan_step_telemetry_cannot_be_constructed() -> None:
    step = _report(_ladder(125.0)).accepted_steps[0]
    with pytest.raises(WarmStartTelemetryContractError):
        replace(step, deviation_norm_nm=float("nan"))


def test_blocker3_receipt_canonicalizer_reuses_package_primitive() -> None:
    assert telemetry_gate._canon is pareto_rollback_closure._canonical_sha256
    with pytest.raises(ValueError):
        telemetry_gate._canon({"value": float("nan")})


def test_module_shares_one_step_index_validation_and_passes_dry_gate() -> None:
    """The step-index guard is defined once, so the DRY gate sees no duplicate."""
    repo_root = Path(__file__).resolve().parents[3]
    config = json.loads(
        (repo_root / dry_gate.DEFAULT_CONFIG_PATH).read_text(encoding="utf-8")
    )
    module = Path(telemetry_gate.__file__).resolve()

    findings = dry_gate.collect_findings(
        repo_root=repo_root,
        paths=[module],
        config=config,
        baseline={"entries": {}},
        quarantine={},
    )

    assert findings == []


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


@pytest.mark.parametrize(
    ("target_mph", "achieved_mph", "speed_tol_mps"),
    [(100.0, 100.0, 12.0), (123.9, 122.8, 0.5)],
)
def test_reached_flag_requires_a_125_mph_target_whatever_the_speed_tolerance(
    target_mph: float, achieved_mph: float, speed_tol_mps: float
) -> None:
    report = _report(
        (_clean_cand(0, target_mph, achieved_mph),),
        tolerances=GateTolerances(speed_tol_mps=speed_tol_mps),
    )
    assert len(report.accepted_steps) == 1
    assert report.reached_target_125_mph is False
    assert report.stopping_reason == "SCHEDULE_EXHAUSTED_BELOW_TARGET"


def _criteria_receipt(**overrides: object) -> str:
    """Receipt for a run with no accepted step, so only the criteria can differ."""
    kwargs: dict[str, object] = {
        "run_id": "show_c5_criteria",
        "joint_names": J,
        "theta_fit_nm": FIT,
        "limits": JointLimits(QMIN, QMAX, TMIN, TMAX),
        "candidates": (_clean_cand(0, 100.0, 130.0),),
    }
    kwargs.update(overrides)
    report = build_step_schedule_telemetry_report(**kwargs)  # type: ignore[arg-type]
    assert report.accepted_steps == ()
    assert verify_telemetry_receipt_sha256(report) is True
    return report.receipt_sha256


@pytest.mark.parametrize(
    "overrides",
    [
        {"tolerances": GateTolerances(binding_tol=2e-4)},
        {"tolerances": GateTolerances(face_tol_deg=90.0)},
        {"tolerances": GateTolerances(path_tol_deg=2.0)},
        {"tolerances": GateTolerances(aoa_tol_deg=2.0)},
        {"tolerances": GateTolerances(speed_tol_mps=0.4)},
        {"limits": JointLimits(QMIN - 0.1, QMAX, TMIN, TMAX)},
        {"limits": JointLimits(QMIN, QMAX + 0.1, TMIN, TMAX)},
        {"limits": JointLimits(QMIN, QMAX, TMIN - 1.0, TMAX)},
        {"limits": JointLimits(QMIN, QMAX, TMIN, TMAX + 1.0)},
        {"theta_fit_nm": FIT + 1.0},
    ],
)
def test_receipt_changes_when_any_gate_criterion_changes(
    overrides: dict[str, object],
) -> None:
    assert _criteria_receipt(**overrides) != _criteria_receipt()


def test_report_carries_read_only_copies_of_the_gate_criteria() -> None:
    qmax, theta_fit = QMAX.copy(), FIT.copy()
    report = build_step_schedule_telemetry_report(
        run_id="show_c5_criteria",
        joint_names=J,
        theta_fit_nm=theta_fit,
        limits=JointLimits(QMIN, qmax, TMIN, TMAX),
        candidates=_ladder(125.0),
    )
    qmax += 1.0
    theta_fit += 1.0
    assert report.tolerances == GateTolerances()
    assert np.array_equal(report.limits.q_max_rad, QMAX)
    assert np.array_equal(report.theta_fit_nm, FIT)
    assert not report.limits.q_max_rad.flags.writeable
    assert not report.theta_fit_nm.flags.writeable
    assert report == replace(report)
    tampered = replace(report, tolerances=GateTolerances(face_tol_deg=90.0))
    assert verify_telemetry_receipt_sha256(tampered) is False
    with pytest.raises(WarmStartTelemetryContractError):
        replace(report, theta_fit_nm=np.array([np.nan, 0.0]))


@pytest.mark.parametrize("length", [1, 7])
def test_ztcf_zvcf_arrays_must_match_the_joint_count(length: int) -> None:
    cand = _cand(
        0,
        125.0,
        125.0,
        np.array([[0.1, 0.2]]),
        np.array([[15.0, 60.0]]),
        np.array([13.0, 54.0]),
        a_ztcf=np.zeros(length),
        a_zvcf=np.zeros(length),
    )
    with pytest.raises(WarmStartTelemetryContractError):
        _report((cand,))


# --- #17111: the sealed receipt must name the joints it judged -----------------
# Every pair below differs only in `joint_names`; the limits, trajectories,
# errors, tolerances and steps are byte-identical, so a receipt that ignores the
# names cannot tell the two runs apart.

J3 = ("hip", "knee", "ankle")
QMIN3, QMAX3 = (
    np.array([-1.0, -0.8, -0.6]),
    np.array([1.0, 0.8, 0.6]),
)
TMIN3, TMAX3 = (
    np.array([-40.0, -120.0, -90.0]),
    np.array([40.0, 120.0, 90.0]),
)
FIT3 = np.array([10.0, 50.0, 30.0])


def _cand3(i: int, target_mph: float) -> ContinuationStepCandidate:
    """A 3-DOF candidate whose clearances and impact errors are inside tolerance."""
    return _cand(
        i,
        target_mph,
        target_mph,
        np.array([[0.1, 0.2, 0.3]]),
        np.array([[15.0, 60.0, 45.0]]),
        np.array([13.0, 54.0, 32.0]),
        a_ztcf=np.array([1.2, -0.8, 0.4]),
        a_zvcf=np.array([3.8, 2.3, -1.1]),
    )


def _report3(names: object):  # type: ignore[no-untyped-def]
    """Seal a reaching run for the given joint names with otherwise fixed inputs."""
    return build_step_schedule_telemetry_report(
        run_id="show_c5_joint_names",
        joint_names=names,  # type: ignore[arg-type]
        theta_fit_nm=FIT3,
        limits=JointLimits(QMIN3, QMAX3, TMIN3, TMAX3),
        candidates=(_cand3(0, 100.0), _cand3(1, 125.0)),
    )


def test_receipt_changes_when_one_joint_is_renamed() -> None:
    """AC-02: a rename must be visible in the sealed digest."""
    assert (
        _report3(J3).receipt_sha256 != _report3(("hip", "KNEE", "ankle")).receipt_sha256
    )


def test_receipt_changes_when_adjacent_joints_swap() -> None:
    """AC-02: swapping two adjacent names re-assigns every limit box."""
    assert (
        _report3(J3).receipt_sha256 != _report3(("knee", "hip", "ankle")).receipt_sha256
    )


def test_receipt_changes_when_three_joints_reorder() -> None:
    """Beyond the tracker ACs: order is identity, not presentation (INV-17111-01)."""
    assert (
        _report3(J3).receipt_sha256 != _report3(("ankle", "knee", "hip")).receipt_sha256
    )


def test_verify_rejects_report_whose_names_were_changed_after_sealing() -> None:
    """AC-03: altering the names of a sealed report breaks verification."""
    sealed = _report3(J3)
    assert verify_telemetry_receipt_sha256(sealed) is True
    forged = replace(sealed, joint_names=("hip", "knee", "wrist"))
    assert verify_telemetry_receipt_sha256(forged) is False


def test_payload_carries_joint_names_in_caller_order() -> None:
    """AC-01: the payload seals the names as given, in order, as a tuple."""
    sealed = _report3(("ankle", "hip", "knee"))
    assert sealed.joint_names == ("ankle", "hip", "knee")
    assert telemetry_gate._payload(sealed)["joint_names"] == ["ankle", "hip", "knee"]


def test_name_permutation_changes_no_other_payload_key() -> None:
    """The rename/reorder receipts differ *because of the names* and nothing else."""
    first, second = (
        dict(telemetry_gate._payload(_report3(J3))),
        dict(telemetry_gate._payload(_report3(("ankle", "hip", "knee")))),
    )
    assert first.pop("joint_names") == ["hip", "knee", "ankle"]
    assert second.pop("joint_names") == ["ankle", "hip", "knee"]
    assert first == second


@pytest.mark.parametrize(
    "bad_names",
    [
        "hip",
        b"hip",
        None,
        42,
        {"hip": 1},
        [],
        ["hip", "hip"],
        ["hip", 3],
        ["hip", ""],
        ["hip", None],
        ["hip", True],
        (name for name in ("hip", "knee", "ankle")),
    ],
)
def test_sealing_a_report_rejects_malformed_joint_names(bad_names: object) -> None:
    """PRE-17111-01/02: the seal reuses the existing `_joints` guard unchanged."""
    with pytest.raises((WarmStartTelemetryContractError, TypeError)):
        _report3(bad_names)


def test_direct_report_construction_validates_joint_names() -> None:
    """A report built outside the builder still fails closed on bad names."""
    sealed = _report3(J3)
    with pytest.raises((WarmStartTelemetryContractError, TypeError)):
        replace(sealed, joint_names=("hip", "hip"))
    with pytest.raises((WarmStartTelemetryContractError, TypeError)):
        replace(sealed, joint_names="hip")
    with pytest.raises(WarmStartTelemetryContractError):
        replace(sealed, joint_names=("hip", "knee"))


def test_recursive_joint_name_sequence_fails_closed_never_recurses() -> None:
    """A hostile Sequence must raise the typed contract error, never RecursionError."""

    class _RecursiveNames(list):
        def __iter__(self) -> object:
            return iter(self)

    with pytest.raises((WarmStartTelemetryContractError, TypeError)):
        _report3(_RecursiveNames(["hip", "knee", "ankle"]))
