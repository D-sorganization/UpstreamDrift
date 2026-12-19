from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from src.shared.python.impact_optimization.target_deviation_ledger import (
    EMPTY_SHA256,
    DeliveryState,
    TargetDeliverySpec,
    TargetDeviationContractError,
    TorqueBoundSpec,
    evaluate_target_deviation_ledger,
    verify_ledger_sha256,
)

pytestmark = pytest.mark.unit


def _baseline_fixture() -> tuple[DeliveryState, TargetDeliverySpec, TorqueBoundSpec]:
    matched = DeliveryState(
        face_deg=2.2, path_deg=3.5, aoa_deg=-3.2, clubhead_speed_mps=46.5
    )
    target = TargetDeliverySpec(
        face_deg=0.0,
        path_deg=1.0,
        aoa_deg=-2.0,
        face_atol_deg=0.5,
        path_atol_deg=1.5,
        aoa_atol_deg=1.0,
        speed_atol_mps=0.5,
    )
    bounds = TorqueBoundSpec(
        tau_min_nm=np.array([-120.0, -90.0, -60.0], dtype=np.float64),
        tau_max_nm=np.array([120.0, 90.0, 60.0], dtype=np.float64),
        trust_region_radius_nm=5.0,
        bound_atol_nm=1e-9,
    )
    return matched, target, bounds


def test_ac01_ac02_feasible_interior_targets_met() -> None:
    matched, target, bounds = _baseline_fixture()
    cand = DeliveryState(
        face_deg=0.35, path_deg=2.10, aoa_deg=-2.75, clubhead_speed_mps=46.25
    )
    tau_fit = np.array([10.0, -20.0, 15.0], dtype=np.float64)
    tau_opt_interior = np.array([11.5, -18.0, 15.0], dtype=np.float64)  # L2 = 2.5

    ledger = evaluate_target_deviation_ledger(
        matched=matched,
        candidate=cand,
        target=target,
        tau_fit_nm=tau_fit,
        tau_opt_nm=tau_opt_interior,
        bounds=bounds,
        seed=14559,
    )
    assert ledger.targets_met is True
    assert ledger.face_err_deg == pytest.approx(0.35, abs=1e-12)
    assert ledger.path_err_deg == pytest.approx(1.10, abs=1e-12)
    assert ledger.aoa_err_deg == pytest.approx(-0.75, abs=1e-12)
    assert ledger.speed_delta_mps == pytest.approx(-0.25, abs=1e-12)
    assert ledger.deviation_l2_nm == pytest.approx(2.5, abs=1e-12)
    assert ledger.active_torque_bounds == ()
    assert ledger.trust_region_active is False
    assert verify_ledger_sha256(ledger) is True
    assert ledger.ledger_sha256 != EMPTY_SHA256


def test_ac01_speed_drift_or_face_miss_fails_targets_met() -> None:
    matched, target, bounds = _baseline_fixture()
    tau_fit = np.array([10.0, -20.0, 15.0], dtype=np.float64)
    tau_opt = np.array([10.5, -20.0, 15.0], dtype=np.float64)

    bad_speed = DeliveryState(
        face_deg=0.1, path_deg=1.0, aoa_deg=-2.0, clubhead_speed_mps=45.8
    )
    bad_face = DeliveryState(
        face_deg=0.51, path_deg=1.0, aoa_deg=-2.0, clubhead_speed_mps=46.5
    )
    l_speed = evaluate_target_deviation_ledger(
        matched=matched,
        candidate=bad_speed,
        target=target,
        tau_fit_nm=tau_fit,
        tau_opt_nm=tau_opt,
        bounds=bounds,
        seed=7,
    )
    l_face = evaluate_target_deviation_ledger(
        matched=matched,
        candidate=bad_face,
        target=target,
        tau_fit_nm=tau_fit,
        tau_opt_nm=tau_opt,
        bounds=bounds,
        seed=7,
    )
    assert l_speed.targets_met is False
    assert l_face.targets_met is False


def test_ac03_active_torque_bounds_and_trust_region_classification() -> None:
    matched, target, bounds = _baseline_fixture()
    cand = DeliveryState(
        face_deg=0.0, path_deg=1.0, aoa_deg=-2.0, clubhead_speed_mps=46.5
    )
    tau_fit = np.array([117.0, -86.0, 0.0], dtype=np.float64)
    tau_opt = np.array(
        [120.0, -90.0, 0.0], dtype=np.float64
    )  # L2 = 5.0, idx 0 upper, idx 1 lower

    ledger = evaluate_target_deviation_ledger(
        matched=matched,
        candidate=cand,
        target=target,
        tau_fit_nm=tau_fit,
        tau_opt_nm=tau_opt,
        bounds=bounds,
        seed=42,
    )
    assert ledger.deviation_l2_nm == pytest.approx(5.0, abs=1e-12)
    assert ledger.trust_region_active is True
    assert ledger.active_torque_bounds == (("upper", 0), ("lower", 1))


def test_ac03_rejects_trust_region_or_box_violation() -> None:
    matched, target, bounds = _baseline_fixture()
    cand = DeliveryState(
        face_deg=0.0, path_deg=1.0, aoa_deg=-2.0, clubhead_speed_mps=46.5
    )
    tau_fit = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    with pytest.raises(TargetDeviationContractError):
        evaluate_target_deviation_ledger(
            matched=matched,
            candidate=cand,
            target=target,
            tau_fit_nm=tau_fit,
            tau_opt_nm=np.array([6.0, 0.0, 0.0], dtype=np.float64),
            bounds=bounds,
            seed=1,
        )


def test_ac04_ac06_deterministic_sha256_and_immutability() -> None:
    matched, target, bounds = _baseline_fixture()
    cand = DeliveryState(
        face_deg=-0.0, path_deg=1.0, aoa_deg=-2.0, clubhead_speed_mps=46.5
    )
    tau_fit = np.array([10.0, -20.0, 15.0], dtype=np.float64)
    tau_opt = np.array([10.0, -20.0, 15.0], dtype=np.float64)
    fit_snap = tau_fit.copy()

    l1 = evaluate_target_deviation_ledger(
        matched=matched,
        candidate=cand,
        target=target,
        tau_fit_nm=tau_fit,
        tau_opt_nm=tau_opt,
        bounds=bounds,
        seed=99,
    )
    l2 = evaluate_target_deviation_ledger(
        matched=matched,
        candidate=cand,
        target=target,
        tau_fit_nm=tau_fit,
        tau_opt_nm=tau_opt,
        bounds=bounds,
        seed=99,
    )
    assert l1.ledger_sha256 == l2.ledger_sha256
    assert np.array_equal(tau_fit, fit_snap)
    with pytest.raises(dataclasses.FrozenInstanceError):
        l1.targets_met = False  # type: ignore[misc]


@pytest.mark.parametrize("bad_val", [True, np.bool_(False), float("nan"), float("inf")])
def test_ac05_pre_coercion_bool_nan_inf_rejected(bad_val: object) -> None:
    with pytest.raises((TypeError, TargetDeviationContractError)):
        DeliveryState(
            face_deg=bad_val,  # type: ignore[arg-type]
            path_deg=0.0,
            aoa_deg=0.0,
            clubhead_speed_mps=45.0,
        )
