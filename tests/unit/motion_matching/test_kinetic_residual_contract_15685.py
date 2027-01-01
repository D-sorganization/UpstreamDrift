"""Failing-first tests for the kinetic-match residual tolerance contract (#15685)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.shared.python.motion_matching.kinetic_residual_contract import (
    CANONICAL_CEILINGS,
    KineticResidualContractError,
    KineticResidualSeries,
    KineticResidualToleranceContract,
    ResidualHygieneError,
    ToleranceWideningError,
    evaluate_kinetic_residuals,
)

pytestmark = pytest.mark.unit

_KINETIC_MATCH_JSON = (
    Path(__file__).resolve().parents[3] / "src" / "config" / "kinetic_match.json"
)


def _clean_series(**overrides: object) -> KineticResidualSeries:
    t = np.linspace(0.0, 0.9, 10, dtype=np.float64)
    root_f = np.full((10, 3), np.array([10.0, 8.0, 12.0]), dtype=np.float64)
    root_f[6] = np.array([100.0, 40.0, 50.0])  # inside impact window -> exempted
    root_m = np.full((10, 3), np.array([6.0, 5.0, 8.0]), dtype=np.float64)
    root_m[6] = np.array([60.0, 20.0, 10.0])
    grf = np.full((10, 3), np.array([30.0, 20.0, 400.0]), dtype=np.float64)
    grf[8:] = 0.0  # unloaded follow-through
    base: dict[str, object] = {
        "timestamps_s": t,
        "newton_euler_residual_nm": np.full((10, 12), 1e-12, dtype=np.float64),
        "root_force_residual_n": root_f,
        "root_moment_residual_nm": root_m,
        "joint_torques_nm": np.full((10, 6), 180.0, dtype=np.float64),
        "grip_force_n": np.full(
            (10, 3), np.array([200.0, 150.0, 300.0]), dtype=np.float64
        ),
        "ground_reaction_force_n": grf,
        "contact_admitted": np.array([True] * 8 + [False, False], dtype=bool),
        "impact_window_mask": np.array([i == 6 for i in range(10)], dtype=bool),
        "engine_id": "mujoco",
    }
    base.update(overrides)
    return KineticResidualSeries(**base)  # type: ignore[arg-type]


def test_tv01_admits_clean_kinetic_match_and_seals_deterministic_digest() -> None:
    series = _clean_series()
    before_bytes = series.joint_torques_nm.tobytes()
    v1 = evaluate_kinetic_residuals(series)
    v2 = evaluate_kinetic_residuals(series)

    assert v1.verdict == "PASS"
    assert v1.reasons == ()
    assert v1.peak_root_force_outside_impact_n == pytest.approx(
        np.linalg.norm([10.0, 8.0, 12.0]), abs=1e-12
    )
    assert v1.peak_joint_torque_nm == pytest.approx(180.0, abs=1e-12)
    assert v1.max_newton_euler_residual_nm == pytest.approx(1e-12, abs=1e-15)
    assert len(v1.receipt_sha256) == 64 and v1.receipt_sha256 == v2.receipt_sha256
    assert series.joint_torques_nm.tobytes() == before_bytes


def test_default_ceilings_mirror_committed_kinetic_match_config() -> None:
    config = json.loads(_KINETIC_MATCH_JSON.read_text(encoding="utf-8"))
    contract = KineticResidualToleranceContract()
    assert contract.root_force_limit_n == config["root_residual_limit_n"]
    assert contract.max_joint_torque_nm == config["max_joint_torque_n_m"]
    assert contract.max_grip_force_n == config["max_grip_force_n"]


_WIDEN = ToleranceWideningError
_BAD = KineticResidualContractError


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"root_force_limit_n": 50.01}, _WIDEN),
        ({"root_moment_limit_nm": 35.1}, _WIDEN),
        ({"max_joint_torque_nm": 501.0}, _WIDEN),
        ({"max_grip_force_n": 1501.0}, _WIDEN),
        ({"newton_euler_closure_nm": 1e-8}, _WIDEN),
        ({"friction_cone_tol_n": 1e-9}, _WIDEN),
        ({"unloaded_contact_tol_n": 1e-6}, _WIDEN),
        ({"root_force_limit_n": 0.0}, _BAD),
        ({"max_grip_force_n": -1.0}, _BAD),
        ({"max_joint_torque_nm": True}, _BAD),
        ({"newton_euler_closure_nm": float("nan")}, _BAD),
        ({"friction_coeff": 2.5}, _BAD),
    ],
)
def test_tv02_rejects_widened_or_invalid_tolerances_fail_closed(
    kwargs: dict[str, object], error: type[Exception]
) -> None:
    with pytest.raises(error):
        KineticResidualToleranceContract(**kwargs)  # type: ignore[arg-type]
    tighter = KineticResidualToleranceContract(root_force_limit_n=25.0)
    assert tighter.root_force_limit_n == pytest.approx(25.0, abs=1e-12)


def test_tv03_flags_outside_impact_root_wrench_and_torque_grip_breaches() -> None:
    series = _clean_series()
    series.root_force_residual_n[2] = np.array([62.5, 0.0, 0.0])
    series.root_moment_residual_nm[2] = np.array([0.0, 41.0, 0.0])
    series.joint_torques_nm[3, 0] = -540.0
    series.grip_force_n[4] = np.array([1620.0, 0.0, 0.0])

    verdict = evaluate_kinetic_residuals(series, strict=False)
    assert verdict.verdict == "FAIL"
    assert set(verdict.reasons) >= {
        "ROOT_FORCE_EXCEEDED",
        "ROOT_MOMENT_EXCEEDED",
        "JOINT_TORQUE_EXCEEDED",
        "GRIP_FORCE_EXCEEDED",
    }
    with pytest.raises(KineticResidualContractError):
        evaluate_kinetic_residuals(series, strict=True)


def test_tv04_flags_newton_euler_unloaded_contact_and_friction_cone() -> None:
    s_ne = _clean_series(
        newton_euler_residual_nm=np.full((10, 12), 5e-9, dtype=np.float64)
    )
    assert "NEWTON_EULER_CLOSURE_EXCEEDED" in evaluate_kinetic_residuals(s_ne).reasons

    s_unloaded = _clean_series()
    s_unloaded.ground_reaction_force_n[9] = np.array([0.0, 0.0, 12.0])
    assert "UNLOADED_CONTACT_FORCE" in evaluate_kinetic_residuals(s_unloaded).reasons

    s_cone = _clean_series()
    s_cone.ground_reaction_force_n[1] = np.array([95.0, 0.0, 100.0])  # 95 > 0.8*100
    v_cone = evaluate_kinetic_residuals(s_cone)
    assert "FRICTION_CONE_VIOLATION" in v_cone.reasons
    assert v_cone.max_friction_cone_violation_n == pytest.approx(15.0, abs=1e-12)

    s_pull = _clean_series()
    s_pull.ground_reaction_force_n[2] = np.array([0.0, 0.0, -5.0])  # ground pulls
    assert "FRICTION_CONE_VIOLATION" in evaluate_kinetic_residuals(s_pull).reasons


def test_all_impact_mask_cannot_bypass_root_wrench_gate() -> None:
    series = _clean_series(impact_window_mask=np.ones(10, dtype=bool))
    with pytest.raises(ResidualHygieneError):
        evaluate_kinetic_residuals(series)


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("joint_torques_nm", np.full((10, 6), True, dtype=object)),
        ("root_force_residual_n", np.ones((10, 3), dtype=np.bool_)),
        ("grip_force_n", np.full((10, 3), np.nan, dtype=np.float64)),
        ("newton_euler_residual_nm", np.full((10, 12), np.inf, dtype=np.float64)),
        (
            "timestamps_s",
            np.array([0.0, 0.1, 0.1, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]),
        ),
        ("grip_force_n", np.zeros((9, 3))),
        ("contact_admitted", np.ones(10, dtype=np.float64)),
        ("engine_id", "bullet"),
        ("coordinate_frame", "y_up_rh"),
        ("units", "imperial"),
    ],
)
def test_tv05_rejects_bool_nonfinite_nonmonotonic_and_frame_violations(
    field: str, bad_value: object
) -> None:
    with pytest.raises(ResidualHygieneError):
        evaluate_kinetic_residuals(_clean_series(**{field: bad_value}))


def test_tv06_canonical_json_normalizes_negative_zero_for_digest_parity() -> None:
    s_pos = _clean_series()
    s_neg = _clean_series()
    s_neg.ground_reaction_force_n[8:] = -0.0
    v_pos = evaluate_kinetic_residuals(s_pos)
    v_neg = evaluate_kinetic_residuals(s_neg)

    assert v_pos.receipt_sha256 == v_neg.receipt_sha256
    parsed = json.loads(v_neg.to_canonical_json())
    assert parsed["schema_version"] == "kinetic-residual-contract/1"
    assert "receipt_sha256" not in parsed


@pytest.mark.parametrize(
    "fake_contract",
    [
        SimpleNamespace(**dict.fromkeys(CANONICAL_CEILINGS, 1e9), friction_coeff=0.8),
        {"root_force_limit_n": 1e9},
        "canonical",
    ],
)
def test_contract_must_be_a_tolerance_contract_instance(fake_contract: object) -> None:
    """A duck-typed contract would skip __post_init__ and widen every ceiling."""
    with pytest.raises(TypeError, match="KineticResidualToleranceContract"):
        evaluate_kinetic_residuals(_clean_series(), fake_contract)  # type: ignore[arg-type]


def test_canonical_ceilings_cannot_be_widened_at_runtime() -> None:
    with pytest.raises(TypeError):
        CANONICAL_CEILINGS["root_force_limit_n"] = 1e9  # type: ignore[index]
    with pytest.raises(TypeError):
        CANONICAL_CEILINGS["new_ceiling"] = 1.0  # type: ignore[index]
    with pytest.raises(ToleranceWideningError):
        KineticResidualToleranceContract(root_force_limit_n=1e9)


@pytest.mark.parametrize("width", [6, 2, 1])
def test_grip_force_must_be_a_width_three_vector(width: int) -> None:
    """An unsliced (T, 6) grip wrench would mix N and N*m in one norm."""
    with pytest.raises(ResidualHygieneError, match="grip_force_n"):
        evaluate_kinetic_residuals(_clean_series(grip_force_n=np.ones((10, width))))
