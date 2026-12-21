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
    ledger_input_sha256,
    verify_ledger_inputs,
    verify_ledger_sha256,
)
from src.shared.python.impact_optimization import target_deviation_ledger as tdl
from src.shared.python.impact_optimization import trust_region_acceptance as tra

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
            input_sha256="b" * 64,
            face_atol_deg=0.5,
            path_atol_deg=1.5,
            aoa_atol_deg=1.0,
            speed_atol_mps=0.5,
            trust_region_radius_nm=5.0,
            trust_region_atol_nm=1e-9,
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
            input_sha256="b" * 64,
            face_atol_deg=0.5,
            path_atol_deg=1.5,
            aoa_atol_deg=1.0,
            speed_atol_mps=0.5,
            trust_region_radius_nm=5.0,
            trust_region_atol_nm=1e-9,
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
            "input_sha256": "b" * 64,
            "face_atol_deg": 0.5,
            "path_atol_deg": 1.5,
            "aoa_atol_deg": 1.0,
            "speed_atol_mps": 0.5,
            "trust_region_radius_nm": 5.0,
            "trust_region_atol_nm": 1e-9,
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
            input_sha256="b" * 64,
            face_atol_deg=0.5,
            path_atol_deg=1.5,
            aoa_atol_deg=1.0,
            speed_atol_mps=0.5,
            trust_region_radius_nm=5.0,
            trust_region_atol_nm=1e-9,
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
        "input_sha256": "b" * 64,
        "face_atol_deg": 0.5,
        "path_atol_deg": 1.5,
        "aoa_atol_deg": 1.0,
        "speed_atol_mps": 0.5,
        "trust_region_radius_nm": 5.0,
        "trust_region_atol_nm": 1e-9,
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
        "input_sha256": "b" * 64,
        "face_atol_deg": 0.5,
        "path_atol_deg": 1.5,
        "aoa_atol_deg": 1.0,
        "speed_atol_mps": 0.5,
        "trust_region_radius_nm": 5.0,
        "trust_region_atol_nm": 1e-9,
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


def _eval_interior(
    target: TargetDeliverySpec | None = None,
    tau_fit: list[float] | None = None,
    tau_opt: list[float] | None = None,
) -> tuple[TargetDeviationLedger, dict[str, object]]:
    matched, default_target, bounds = _baseline_fixture()
    inputs: dict[str, object] = {
        "matched": matched,
        "candidate": DeliveryState(
            face_deg=0.3, path_deg=1.0, aoa_deg=-2.0, clubhead_speed_mps=46.5
        ),
        "target": target if target is not None else default_target,
        "tau_fit_nm": np.array(tau_fit or [0.0, 0.0, 0.0], dtype=np.float64),
        "tau_opt_nm": np.array(tau_opt or [3.0, 0.0, 0.0], dtype=np.float64),
        "bounds": bounds,
    }
    ledger = evaluate_target_deviation_ledger(**inputs, seed=5)  # type: ignore[arg-type]
    return ledger, inputs


def _reseal(ledger: TargetDeviationLedger, **overrides: object) -> dict[str, object]:
    fields = {f.name: getattr(ledger, f.name) for f in dataclasses.fields(ledger)}
    fields.update(overrides)
    fields["ledger_sha256"] = tdl._canonical_ledger_sha256(tdl._ledger_payload(fields))
    return fields


def _bypass(fields: dict[str, object]) -> TargetDeviationLedger:
    forged = object.__new__(TargetDeviationLedger)
    for key, val in fields.items():
        object.__setattr__(forged, key, val)
    return forged


def test_ac04_digest_binds_torque_inputs_not_only_outputs() -> None:
    """Same deviation from different (tau_fit, tau_opt) pairs must not collide."""
    l_a, in_a = _eval_interior(tau_fit=[0.0, 0.0, 0.0], tau_opt=[3.0, 4.0, 0.0])
    l_b, in_b = _eval_interior(tau_fit=[10.0, 20.0, 0.0], tau_opt=[13.0, 24.0, 0.0])
    assert l_a.deviation_l2_nm == l_b.deviation_l2_nm == pytest.approx(5.0)
    assert l_a.input_sha256 != l_b.input_sha256
    assert l_a.ledger_sha256 != l_b.ledger_sha256
    assert l_a.input_sha256 == ledger_input_sha256(**in_a)  # type: ignore[arg-type]
    assert verify_ledger_inputs(l_a, **in_a) is True  # type: ignore[arg-type]
    assert verify_ledger_inputs(l_a, **in_b) is False  # type: ignore[arg-type]


def test_ac04_ledger_records_applied_tolerances_and_trust_radius() -> None:
    tight = TargetDeliverySpec(
        face_deg=0.0, path_deg=1.0, aoa_deg=-2.0, face_atol_deg=0.1
    )
    ledger, inputs = _eval_interior(target=tight)
    assert ledger.targets_met is False
    assert ledger.face_atol_deg == pytest.approx(0.1, abs=1e-15)
    assert ledger.path_atol_deg == pytest.approx(1.5, abs=1e-15)
    assert ledger.aoa_atol_deg == pytest.approx(1.0, abs=1e-15)
    assert ledger.speed_atol_mps == pytest.approx(0.5, abs=1e-15)
    assert ledger.trust_region_radius_nm == pytest.approx(5.0, abs=1e-15)
    assert ledger.trust_region_atol_nm == pytest.approx(1e-9, abs=1e-24)
    loose = dataclasses.replace(tight, face_atol_deg=0.5)
    assert verify_ledger_inputs(ledger, **{**inputs, "target": loose}) is False  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "overrides",
    [
        {"targets_met": True},
        {"targets_met": True, "face_atol_deg": 0.5},
        {"trust_region_active": True},
    ],
)
def test_ac04_resealed_verdict_flip_under_applied_spec_fails(
    overrides: dict[str, object],
) -> None:
    """A verdict flip resealed with the public digest helper must not verify."""
    tight = TargetDeliverySpec(
        face_deg=0.0, path_deg=1.0, aoa_deg=-2.0, face_atol_deg=0.1
    )
    ledger, inputs = _eval_interior(target=tight)
    assert verify_ledger_sha256(ledger) is True
    assert verify_ledger_inputs(ledger, **inputs) is True  # type: ignore[arg-type]
    fields = _reseal(ledger, **overrides)
    forged = _bypass(fields)
    if "face_atol_deg" in overrides:
        # Self-consistent record, but no longer the inputs it claims.
        assert verify_ledger_sha256(forged) is True
    else:
        with pytest.raises(TargetDeviationContractError):
            TargetDeviationLedger(**fields)  # type: ignore[arg-type]
        assert verify_ledger_sha256(forged) is False
    assert verify_ledger_inputs(forged, **inputs) is False  # type: ignore[arg-type]


def test_ac04_verify_ledger_inputs_fails_closed_on_bad_inputs() -> None:
    ledger, inputs = _eval_interior()
    assert verify_ledger_inputs(ledger, **{**inputs, "tau_opt_nm": "x"}) is False  # type: ignore[arg-type]
    assert verify_ledger_inputs(object(), **inputs) is False  # type: ignore[arg-type]


def test_ac03_binding_classification_reuses_trust_region_acceptance() -> None:
    """DRY (#14559): one box/trust-region binding definition across SHOW-C3."""
    assert not hasattr(tdl, "_classify_active_bounds")
    assert tdl.box_bound_bindings is tra.box_bound_bindings
    assert tdl.trust_region_binding is tra.trust_region_binding
    lb = np.array([-1.0, -1.0, -np.inf])
    ub = np.array([1.0, 1.0, np.inf])
    assert tra.box_bound_bindings(np.array([-1.0, 1.0, 5.0]), lb, ub, 1e-9) == (
        ("lower", 0),
        ("upper", 1),
    )
    assert tra.trust_region_binding(5.0, 5.0, 1e-9) is True
    assert tra.trust_region_binding(4.0, 5.0, 1e-9) is False


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("matched", "matched must be DeliveryState"),
        ("candidate", "candidate must be DeliveryState"),
        ("target", "target must be TargetDeliverySpec"),
        ("bounds", "bounds must be TorqueBoundSpec"),
    ],
)
def test_ac05_shared_input_type_guard_rejects_each_wrong_type(
    field: str, message: str
) -> None:
    matched, target, bounds = _baseline_fixture()
    args = {
        "matched": matched,
        "candidate": matched,
        "target": target,
        "bounds": bounds,
    }
    args[field] = object()
    with pytest.raises(TargetDeviationContractError, match=message):
        tdl._require_ledger_input_types(**args)


def test_dry_gate_finds_no_duplicated_window_inside_the_ledger_module() -> None:
    from pathlib import Path

    from scripts.ci import check_dry_duplication_gate as gate

    repo_root = Path(gate.__file__).resolve().parents[2]
    config = gate._load_json(repo_root, gate.DEFAULT_CONFIG_PATH)
    module = Path(tdl.__file__).resolve()
    occurrences = gate._iter_occurrences(
        repo_root=repo_root, paths=[module], config=config
    )
    duplicated = {
        fp: [o.format(repo_root) for o in occ]
        for fp, occ in occurrences.items()
        if len(occ) > 1
    }
    assert duplicated == {}


@pytest.mark.parametrize("tau_fit_bad", [[104.0, 0.0], [-104.0, 0.0]])
def test_ac03_rejects_infeasible_tau_fit_outside_box_bounds(
    tau_fit_bad: list[float],
) -> None:
    """P0-1 (ESCALATE-HUMAN @4d370f21): tau_fit must lie inside the torque box."""
    matched, target, _ = _baseline_fixture()
    bounds = TorqueBoundSpec(
        tau_min_nm=np.array([-100.0, -100.0], dtype=np.float64),
        tau_max_nm=np.array([100.0, 100.0], dtype=np.float64),
        trust_region_radius_nm=5.0,
    )
    cand = DeliveryState(
        face_deg=0.0, path_deg=1.0, aoa_deg=-2.0, clubhead_speed_mps=46.5
    )
    with pytest.raises(TargetDeviationContractError):
        evaluate_target_deviation_ledger(
            matched=matched,
            candidate=cand,
            target=target,
            tau_fit_nm=np.array(tau_fit_bad, dtype=np.float64),
            tau_opt_nm=np.array([100.0 if tau_fit_bad[0] > 0 else -100.0, 0.0]),
            bounds=bounds,
            seed=1,
        )


@pytest.mark.parametrize("field", ["face_deg", "path_deg", "aoa_deg"])
def test_ac01_rejects_angle_whose_ulp_exceeds_applied_atol(field: str) -> None:
    """P0-2 (ESCALATE-HUMAN @4d370f21): cancellation must not fake a within-tol miss.

    ``1e16 + 0.6 == 1e16`` in float64 (ulp = 2.0), so a 0.6 deg face miss
    against a 0.5 deg atol previously produced ``targets_met=True``.
    """
    _, _, bounds = _baseline_fixture()
    matched = DeliveryState(
        face_deg=0.0, path_deg=1.0, aoa_deg=-2.0, clubhead_speed_mps=46.5
    )
    cand_kwargs: dict[str, float] = {
        "face_deg": 0.0,
        "path_deg": 1.0,
        "aoa_deg": -2.0,
        "clubhead_speed_mps": 46.5,
    }
    target_kwargs: dict[str, float] = {
        "face_deg": 0.0,
        "path_deg": 1.0,
        "aoa_deg": -2.0,
    }
    cand_kwargs[field] = 1e16 + 0.6
    target_kwargs[field] = 1e16
    cand = DeliveryState(**cand_kwargs)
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


def test_ledger_reuses_shared_mps_to_mph_constant() -> None:
    """The ledger must reuse the canonical conversion, not a local copy."""
    from src.shared.python.impact_parameters.extract import MPS_TO_MPH

    assert tdl._MPS_TO_MPH is MPS_TO_MPH


def test_ac05_str_subclass_frame_id_rejected() -> None:
    """A str subclass overriding __eq__ cannot spoof the canonical frame_id."""

    class _AlwaysEqualStr(str):
        def __eq__(self, other: object) -> bool:
            return True

        def __ne__(self, other: object) -> bool:
            return False

        def __hash__(self) -> int:
            return super().__hash__()

    spoofed = _AlwaysEqualStr("bogus")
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
            seed=1,
            frame_id=spoofed,
        )

    fields: dict[str, object] = {
        "seed": 1,
        "frame_id": spoofed,
        "face_err_deg": 0.0,
        "path_err_deg": 0.0,
        "aoa_err_deg": 0.0,
        "speed_delta_mps": 0.0,
        "targets_met": True,
        "deviation_l2_nm": 0.0,
        "active_torque_bounds": (),
        "trust_region_active": False,
        "input_sha256": "b" * 64,
        "face_atol_deg": 0.5,
        "path_atol_deg": 1.5,
        "aoa_atol_deg": 1.0,
        "speed_atol_mps": 0.5,
        "trust_region_radius_nm": 5.0,
        "trust_region_atol_nm": 1e-9,
    }
    payload = {**fields, "active_torque_bounds": []}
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
