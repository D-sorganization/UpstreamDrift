from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import warnings

import numpy as np
import pytest

from src.shared.python.impact_optimization import (
    EMPTY_SHA256,
    DeliveryState,
    ImpactTarget,
    ImpactTolerance,
    TargetDeliverySpec,
    TargetDeviationContractError,
    TargetDeviationLedger,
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


@pytest.mark.parametrize(
    ("kwargs",),
    [
        ({"face_atol_deg": 0.51},),
        ({"path_atol_deg": 1.51},),
        ({"aoa_atol_deg": 1.01},),
        ({"speed_atol_mps": 0.51},),
        ({"face_atol_deg": 0.0},),
    ],
)
def test_ac01_target_spec_rejects_widening_and_bridges_facade(
    kwargs: dict[str, float],
) -> None:
    with pytest.raises(TargetDeviationContractError):
        TargetDeliverySpec(face_deg=0.0, path_deg=0.0, aoa_deg=0.0, **kwargs)
    spec = TargetDeliverySpec(face_deg=0.1, path_deg=1.0, aoa_deg=-2.0)
    assert spec.to_impact_target() == ImpactTarget(
        face_deg=0.1, path_deg=1.0, aoa_deg=-2.0
    )
    assert spec.to_impact_tolerance() == ImpactTolerance(
        face_deg=0.5, path_deg=1.5, aoa_deg=1.0
    )


def test_ac03_active_torque_bounds_and_trust_region_classification() -> None:
    matched, target, bounds = _baseline_fixture()
    cand = DeliveryState(
        face_deg=0.0, path_deg=1.0, aoa_deg=-2.0, clubhead_speed_mps=46.5
    )
    tau_fit = np.array([117.0, -86.0, 0.0], dtype=np.float64)
    tau_opt = np.array([120.0, -90.0, 0.0], dtype=np.float64)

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


def test_ac03_rejects_trust_region_and_box_violations() -> None:
    matched, target, bounds = _baseline_fixture()
    cand = DeliveryState(
        face_deg=0.0, path_deg=1.0, aoa_deg=-2.0, clubhead_speed_mps=46.5
    )
    with pytest.raises(TargetDeviationContractError):
        evaluate_target_deviation_ledger(
            matched=matched,
            candidate=cand,
            target=target,
            tau_fit_nm=np.array([0.0, 0.0, 0.0], dtype=np.float64),
            tau_opt_nm=np.array([6.0, 0.0, 0.0], dtype=np.float64),
            bounds=bounds,
            seed=1,
        )
    # Inside trust region (L2=2.0 <= 5.0) but violates upper box bound (121 > 120)
    with pytest.raises(TargetDeviationContractError):
        evaluate_target_deviation_ledger(
            matched=matched,
            candidate=cand,
            target=target,
            tau_fit_nm=np.array([119.0, 0.0, 0.0], dtype=np.float64),
            tau_opt_nm=np.array([121.0, 0.0, 0.0], dtype=np.float64),
            bounds=bounds,
            seed=1,
        )


def test_ac03_caps_bound_atol_and_separates_trust_region_atol() -> None:
    lo = np.array([-1.0], dtype=np.float64)
    hi = np.array([1.0], dtype=np.float64)
    with pytest.raises(TargetDeviationContractError):
        TorqueBoundSpec(lo, hi, trust_region_radius_nm=5.0, bound_atol_nm=10.0)
    with pytest.raises(TargetDeviationContractError):
        TorqueBoundSpec(
            np.array([-1e-7], dtype=np.float64),
            np.array([1e-7], dtype=np.float64),
            trust_region_radius_nm=5.0,
            bound_atol_nm=1e-7,
        )
    with pytest.raises(TargetDeviationContractError):
        TorqueBoundSpec(lo, hi, trust_region_radius_nm=5.0, trust_region_atol_nm=10.0)
    with pytest.raises(TargetDeviationContractError):
        TorqueBoundSpec(lo, hi, trust_region_radius_nm=1e-7, trust_region_atol_nm=1e-7)
    # Loose box tolerance (1e-6) must not shift trust_region_active when tr_atol is 1e-9
    matched, target, _ = _baseline_fixture()
    cand = DeliveryState(
        face_deg=0.0, path_deg=1.0, aoa_deg=-2.0, clubhead_speed_mps=46.5
    )
    sep_bounds = TorqueBoundSpec(
        np.array([-10.0], dtype=np.float64),
        np.array([10.0], dtype=np.float64),
        trust_region_radius_nm=5.0,
        bound_atol_nm=1e-6,
        trust_region_atol_nm=1e-9,
    )
    ledger = evaluate_target_deviation_ledger(
        matched=matched,
        candidate=cand,
        target=target,
        tau_fit_nm=np.array([0.0]),
        tau_opt_nm=np.array([5.0 - 5e-7]),
        bounds=sep_bounds,
        seed=3,
    )
    assert ledger.trust_region_active is False


def test_ac04_ac06_signed_zero_tamper_and_immutability() -> None:
    matched, target, _ = _baseline_fixture()
    raw_min = np.array([-120.0, -90.0, -60.0], dtype=np.float64)
    raw_max = np.array([120.0, 90.0, 60.0], dtype=np.float64)
    bounds = TorqueBoundSpec(raw_min, raw_max, trust_region_radius_nm=5.0)
    assert bounds.tau_min_nm.flags.writeable is False
    assert bounds.tau_max_nm.flags.writeable is False
    raw_min[0] = -999.0
    raw_max[0] = 999.0
    assert bounds.tau_min_nm[0] == -120.0
    assert bounds.tau_max_nm[0] == 120.0

    cand_neg = DeliveryState(
        face_deg=-0.0, path_deg=1.0, aoa_deg=-2.0, clubhead_speed_mps=46.5
    )
    cand_pos = DeliveryState(
        face_deg=+0.0, path_deg=1.0, aoa_deg=-2.0, clubhead_speed_mps=46.5
    )
    tau_neg = np.array([-0.0, -20.0, 15.0], dtype=np.float64)
    tau_pos = np.array([+0.0, -20.0, 15.0], dtype=np.float64)
    fit_snap = tau_neg.copy()

    l1 = evaluate_target_deviation_ledger(
        matched=matched,
        candidate=cand_neg,
        target=target,
        tau_fit_nm=tau_neg,
        tau_opt_nm=tau_neg,
        bounds=bounds,
        seed=99,
    )
    l2 = evaluate_target_deviation_ledger(
        matched=matched,
        candidate=cand_pos,
        target=target,
        tau_fit_nm=tau_pos,
        tau_opt_nm=tau_pos,
        bounds=bounds,
        seed=99,
    )
    assert l1.ledger_sha256 == l2.ledger_sha256
    assert np.array_equal(tau_neg, fit_snap)
    with pytest.raises(dataclasses.FrozenInstanceError):
        l1.targets_met = False  # type: ignore[misc]
    # Tamper detection returns False
    tampered_metric = dataclasses.replace(l1, face_err_deg=0.25)
    tampered_hash = dataclasses.replace(l1, ledger_sha256="f" * 64)
    assert verify_ledger_sha256(tampered_metric) is False
    assert verify_ledger_sha256(tampered_hash) is False


def test_ac04_ledger_invariants_and_fail_closed_verify() -> None:
    with pytest.raises(TargetDeviationContractError):
        TargetDeviationLedger(
            seed=1,
            frame_id="z_up_rh",
            face_err_deg=float("nan"),
            path_err_deg=0.0,
            aoa_err_deg=0.0,
            speed_delta_mps=0.0,
            targets_met=True,
            deviation_l2_nm=0.0,
            active_torque_bounds=(),
            trust_region_active=False,
            ledger_sha256="a" * 64,
        )
    with pytest.raises(TargetDeviationContractError):
        TargetDeviationLedger(
            seed=1,
            frame_id="z_up_rh",
            face_err_deg=0.0,
            path_err_deg=0.0,
            aoa_err_deg=0.0,
            speed_delta_mps=0.0,
            targets_met=True,
            deviation_l2_nm=0.0,
            active_torque_bounds=(),
            trust_region_active=False,
            ledger_sha256=None,  # type: ignore[arg-type]
        )
    # Bypassed malformed ledger must fail closed (return False, never raise)
    for bad_fields in (
        {"face_err_deg": float("nan"), "ledger_sha256": "a" * 64},
        {"face_err_deg": 0.0, "ledger_sha256": None},
    ):
        corrupt = object.__new__(TargetDeviationLedger)
        defaults = {
            "seed": 1,
            "frame_id": "z_up_rh",
            "face_err_deg": 0.0,
            "path_err_deg": 0.0,
            "aoa_err_deg": 0.0,
            "speed_delta_mps": 0.0,
            "targets_met": True,
            "deviation_l2_nm": 0.0,
            "active_torque_bounds": (),
            "trust_region_active": False,
            "ledger_sha256": "a" * 64,
            **bad_fields,
        }
        for key, val in defaults.items():
            object.__setattr__(corrupt, key, val)
        assert verify_ledger_sha256(corrupt) is False


@pytest.mark.parametrize(
    "bad_bounds",
    [
        (("lower", 0), ("upper", 0)),
        (("lower", 0), ("lower", 0)),
        (("upper", 1), ("lower", 0)),
        (("lower", True),),
        (("lower", -1),),
        ((np.array(["lower"]), 0),),
        ((np.array(["upper", "lower"]), 0),),
    ],
)
def test_ac04_ledger_rejects_duplicate_or_unordered_active_bounds(
    bad_bounds: object,
) -> None:
    with pytest.raises(TargetDeviationContractError):
        TargetDeviationLedger(
            seed=1,
            frame_id="z_up_rh",
            face_err_deg=0.0,
            path_err_deg=0.0,
            aoa_err_deg=0.0,
            speed_delta_mps=0.0,
            targets_met=True,
            deviation_l2_nm=0.0,
            active_torque_bounds=bad_bounds,  # type: ignore[arg-type]
            trust_region_active=False,
            ledger_sha256="a" * 64,
        )
    corrupt = object.__new__(TargetDeviationLedger)
    defaults = {
        "seed": 1,
        "frame_id": "z_up_rh",
        "face_err_deg": 0.0,
        "path_err_deg": 0.0,
        "aoa_err_deg": 0.0,
        "speed_delta_mps": 0.0,
        "targets_met": True,
        "deviation_l2_nm": 0.0,
        "active_torque_bounds": bad_bounds,
        "trust_region_active": False,
        "ledger_sha256": "a" * 64,
    }
    for key, val in defaults.items():
        object.__setattr__(corrupt, key, val)
    assert verify_ledger_sha256(corrupt) is False


@pytest.mark.parametrize(
    "bad_val", [True, np.bool_(False), float("nan"), float("inf"), 10**400]
)
def test_ac05_pre_coercion_scalar_rejected(bad_val: object) -> None:
    with pytest.raises(TargetDeviationContractError):
        DeliveryState(
            face_deg=bad_val,  # type: ignore[arg-type]
            path_deg=0.0,
            aoa_deg=0.0,
            clubhead_speed_mps=45.0,
        )


@pytest.mark.parametrize(
    "bad_vec",
    [
        (x for x in [10.0, -20.0, 15.0]),
        {0.0: 1.0, 1.0: 2.0, 2.0: 3.0},
        {1.0, 2.0, 3.0},
        frozenset([1.0, 2.0, 3.0]),
        [10**400, 0.0, 0.0],
        np.ma.array([10.0, -20.0, 15.0], mask=[True, False, False]),
        np.array([1, 2, 3], dtype=object),
        np.array([True, False, True], dtype=np.bool_),
        np.zeros((1, 3), dtype=np.float64),
        np.array([1.0, 2.0], dtype=np.float64),
    ],
)
def test_ac05_vector_container_dtype_and_shape_rejected(bad_vec: object) -> None:
    matched, target, bounds = _baseline_fixture()
    cand = DeliveryState(
        face_deg=0.0, path_deg=1.0, aoa_deg=-2.0, clubhead_speed_mps=46.5
    )
    with pytest.raises(TargetDeviationContractError):
        evaluate_target_deviation_ledger(
            matched=matched,
            candidate=cand,
            target=target,
            tau_fit_nm=bad_vec,  # type: ignore[arg-type]
            tau_opt_nm=np.array([10.0, -20.0, 15.0], dtype=np.float64),
            bounds=bounds,
            seed=1,
        )


@pytest.mark.parametrize(
    ("seed", "frame_id"),
    [(True, "z_up_rh"), (-1, "z_up_rh"), (2**63, "z_up_rh"), (1, "y_up_lh")],
)
def test_ac05_bad_seed_and_frame_id_rejected(seed: object, frame_id: str) -> None:
    matched, target, bounds = _baseline_fixture()
    cand = DeliveryState(
        face_deg=0.0, path_deg=1.0, aoa_deg=-2.0, clubhead_speed_mps=46.5
    )
    tau = np.array([10.0, -20.0, 15.0], dtype=np.float64)
    with pytest.raises(TargetDeviationContractError):
        evaluate_target_deviation_ledger(
            matched=matched,
            candidate=cand,
            target=target,
            tau_fit_nm=tau,
            tau_opt_nm=tau,
            bounds=bounds,
            seed=seed,  # type: ignore[arg-type]
            frame_id=frame_id,
        )


@pytest.mark.parametrize(
    "forged_overrides",
    [
        {"face_err_deg": 0.51, "targets_met": True},
        {"path_err_deg": -1.51, "targets_met": True},
        {"aoa_err_deg": 1.01, "targets_met": True},
        {"speed_delta_mps": -0.51, "targets_met": True},
        {"deviation_l2_nm": 0.0, "trust_region_active": True},
    ],
)
def test_ac04_forged_resealed_ledger_inconsistent_verdicts_rejected(
    forged_overrides: dict[str, object],
) -> None:
    fields: dict[str, object] = {
        "seed": 1,
        "frame_id": "z_up_rh",
        "face_err_deg": 0.0,
        "path_err_deg": 0.0,
        "aoa_err_deg": 0.0,
        "speed_delta_mps": 0.0,
        "targets_met": False,
        "deviation_l2_nm": 0.0,
        "active_torque_bounds": (),
        "trust_region_active": False,
        **forged_overrides,
    }
    payload = {
        **fields,
        "active_torque_bounds": [],
    }
    forged_sha = hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()
    fields["ledger_sha256"] = forged_sha

    with pytest.raises(TargetDeviationContractError):
        TargetDeviationLedger(**fields)  # type: ignore[arg-type]

    forged = object.__new__(TargetDeviationLedger)
    for key, val in fields.items():
        object.__setattr__(forged, key, val)
    assert verify_ledger_sha256(forged) is False


@pytest.mark.parametrize(
    ("cand_kwargs", "target_kwargs"),
    [
        (
            {"face_deg": 1e308, "path_deg": 0.0, "aoa_deg": 0.0},
            {"face_deg": -1e308, "path_deg": 0.0, "aoa_deg": 0.0},
        ),
        (
            {"face_deg": 0.0, "path_deg": 1e308, "aoa_deg": 0.0},
            {"face_deg": 0.0, "path_deg": -1e308, "aoa_deg": 0.0},
        ),
        (
            {"face_deg": 0.0, "path_deg": 0.0, "aoa_deg": -1e308},
            {"face_deg": 0.0, "path_deg": 0.0, "aoa_deg": 1e308},
        ),
    ],
)
def test_ac05_delivery_error_overflow_raises_contract_error(
    cand_kwargs: dict[str, float],
    target_kwargs: dict[str, float],
) -> None:
    matched, _, bounds = _baseline_fixture()
    cand = DeliveryState(clubhead_speed_mps=46.5, **cand_kwargs)
    target = TargetDeliverySpec(**target_kwargs)
    tau = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    with pytest.raises(TargetDeviationContractError):
        evaluate_target_deviation_ledger(
            matched=matched,
            candidate=cand,
            target=target,
            tau_fit_nm=tau,
            tau_opt_nm=tau,
            bounds=bounds,
            seed=1,
        )


def test_ac02_scaled_l2_norm_avoids_overflow_for_finite_deviation() -> None:
    matched, target, _ = _baseline_fixture()
    cand = DeliveryState(
        face_deg=0.0, path_deg=1.0, aoa_deg=-2.0, clubhead_speed_mps=46.5
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        bounds = TorqueBoundSpec(
            tau_min_nm=np.array([-1e308, -1e308], dtype=np.float64),
            tau_max_nm=np.array([1e308, 1e308], dtype=np.float64),
            trust_region_radius_nm=1.5e308,
        )
        ledger = evaluate_target_deviation_ledger(
            matched=matched,
            candidate=cand,
            target=target,
            tau_fit_nm=np.array([0.0, 0.0], dtype=np.float64),
            tau_opt_nm=np.array([1e308, 1e308], dtype=np.float64),
            bounds=bounds,
            seed=1,
        )
    assert ledger.deviation_l2_nm == pytest.approx(math.sqrt(2.0) * 1e308, rel=1e-12)
    assert verify_ledger_sha256(ledger) is True


def test_ac05_unrepresentable_deviation_raises_contract_error_without_warning() -> None:
    matched, target, _ = _baseline_fixture()
    cand = DeliveryState(
        face_deg=0.0, path_deg=1.0, aoa_deg=-2.0, clubhead_speed_mps=46.5
    )
    bounds = TorqueBoundSpec(
        tau_min_nm=np.array([-1e308], dtype=np.float64),
        tau_max_nm=np.array([1e308], dtype=np.float64),
        trust_region_radius_nm=1.5e308,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(TargetDeviationContractError):
            evaluate_target_deviation_ledger(
                matched=matched,
                candidate=cand,
                target=target,
                tau_fit_nm=np.array([-1e308], dtype=np.float64),
                tau_opt_nm=np.array([1e308], dtype=np.float64),
                bounds=bounds,
                seed=1,
            )


def test_ac05_speed_conversion_overflow_raises_contract_error() -> None:
    _, target, bounds = _baseline_fixture()
    huge = DeliveryState(
        face_deg=0.0, path_deg=1.0, aoa_deg=-2.0, clubhead_speed_mps=1e308
    )
    tau = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    with pytest.raises(TargetDeviationContractError):
        evaluate_target_deviation_ledger(
            matched=huge,
            candidate=huge,
            target=target,
            tau_fit_nm=tau,
            tau_opt_nm=tau,
            bounds=bounds,
            seed=1,
        )
