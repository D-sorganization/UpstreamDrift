"""Failing-first TDD & DbC suite for UpstreamDrift#14918 (Stage 1, Slice 1).

Covers AdmittedAnchor admission (q, v, a, tau, lambda), the preserved G1/G2/G3
horizon gates, and the deterministic open-loop RK4 independent replay.
Offline, zero-mock, IEEE-754 float64 throughout.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching.anchor_contract import (
    AcceptanceGateViolationError,
    AdmittedAnchor,
    AnchorAdmissionConfig,
    AnchorContractError,
    AnchorProvenance,
    DynamicInfeasibilityError,
    KinematicConsistencyError,
    QuaternionManifoldError,
    admit_forward_dynamics_anchor,
)
from src.shared.python.motion_matching.independent_replay import (
    TERMINAL_FRACTION,
    ReplayVerificationError,
    _terminal_phase_mask,
    verify_independent_open_loop_replay,
)

pytestmark = pytest.mark.unit


def _provenance(**overrides: Any) -> AnchorProvenance:
    kwargs: dict[str, Any] = {
        "capture_id": "cap_stage1_valid_g1_01",
        "horizon_gate_id": "G1",
        "club_type": "driver",
        "engine_id": "pinocchio_canonical_v2",
        "model_sha256": hashlib.sha256(b"canonical_v2_rigid_44").hexdigest(),
        "clock_hz": 200.0,
        "quaternion_order": "wxyz",
        "evidence_gate_13777_passed": True,
        "promotion_gate_12320_passed": True,
    }
    kwargs.update(overrides)
    return AnchorProvenance(**kwargs)


def _build_valid_g1_candidate() -> dict[str, Any]:
    """Physically consistent 1-body + 1-joint S^3 x R^1 trajectory on G1."""
    dt = 0.005
    t_s = np.arange(0.0, 0.85 + 0.5 * dt, dt, dtype=np.float64)
    n_steps = len(t_s)
    omega_z, alpha_j = 0.8, 1.5  # rad/s constant yaw, rad/s^2 joint accel
    q = np.zeros((n_steps, 5), dtype=np.float64)  # [qw, qx, qy, qz, theta]
    v = np.zeros((n_steps, 4), dtype=np.float64)  # [wx, wy, wz, dtheta]
    a = np.zeros((n_steps, 4), dtype=np.float64)  # [ax, ay, az, ddtheta]
    half_angles = 0.5 * omega_z * t_s
    q[:, 0] = np.cos(half_angles)
    q[:, 3] = np.sin(half_angles)
    q[:, 4] = 0.5 * alpha_j * t_s**2
    v[:, 2] = omega_z
    v[:, 3] = alpha_j * t_s
    a[:, 3] = alpha_j
    tau = a.copy()  # unit inertia M = I_4, zero Coriolis
    lam = np.full((n_steps, 1), 350.0, dtype=np.float64)  # positive normal GRF
    metrics: dict[str, Any] = {
        "whole_rmse_mm": 14.0,
        "early_rmse_mm": 8.5,
        "terminal_rmse_mm": 21.0,
        "club_rmse_mm": 38.0,
        "observed_marker_fraction": 0.96,
        "max_dynamic_closure_residual": 1e-11,
        "cop_margin_m": 0.04,
        "solver_status": "CONVERGED",
        "solver_step_norm": 1.2e-4,
    }
    return {
        "provenance": _provenance(),
        "t_s": t_s,
        "q": q,
        "v": v,
        "a": a,
        "tau": tau,
        "lam": lam,
        "quat_slices": ((0, 4),),
        "metrics": metrics,
    }


def _analytic_dynamics_rhs(
    _t: float, q: np.ndarray, v: np.ndarray, tau: np.ndarray, _lam: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact qdot = N(q)v and vdot = tau for the unit-inertia S^3 x R^1 plant."""
    w, x, y, z = q[:4]
    ox, oy, oz = v[0], v[1], v[2]
    qdot = np.array(
        [
            0.5 * -(x * ox + y * oy + z * oz),
            0.5 * (w * ox + y * oz - z * oy),
            0.5 * (w * oy + z * ox - x * oz),
            0.5 * (w * oz + x * oy - y * ox),
            v[3],
        ],
        dtype=np.float64,
    )
    return qdot, tau.copy()


def _admit(cand: dict[str, Any]) -> AdmittedAnchor:
    buffers = {k: cand[k] for k in ("t_s", "q", "v", "a", "tau", "lam")}
    return admit_forward_dynamics_anchor(
        provenance=cand["provenance"],
        buffers=buffers,
        quat_slices=cand["quat_slices"],
        metrics=cand["metrics"],
        config=AnchorAdmissionConfig(),
    )


def test_tv01_admits_immutable_anchor_and_deterministic_rk4_replay() -> None:
    anchor = _admit(_build_valid_g1_candidate())
    assert isinstance(anchor, AdmittedAnchor)
    assert anchor.q.flags.writeable is False
    assert anchor.tau.flags.writeable is False
    assert len(anchor.provenance.canonical_sha256) == 64
    with pytest.raises(ValueError):
        anchor.q[0, 4] = 99.0  # immutable buffer contract
    rep1 = verify_independent_open_loop_replay(anchor, _analytic_dynamics_rhs)
    rep2 = verify_independent_open_loop_replay(anchor, _analytic_dynamics_rhs)
    assert rep1.qualified is True
    assert rep1.max_q_defect <= 1e-9
    assert rep1.max_v_defect <= 1e-9
    np.testing.assert_array_equal(rep1.q_replay, rep2.q_replay)
    np.testing.assert_array_equal(rep1.v_replay, rep2.v_replay)


def test_tv02_rejects_marker_only_good_fit_with_infeasible_dynamics() -> None:
    cand = _build_valid_g1_candidate()
    cand["metrics"]["max_dynamic_closure_residual"] = 42.5  # huge closure defect
    with pytest.raises(DynamicInfeasibilityError):
        _admit(cand)


def test_tv03_rejects_good_whole_mean_with_bad_terminal_phase_g1() -> None:
    cand = _build_valid_g1_candidate()
    cand["metrics"]["whole_rmse_mm"] = 18.0  # passes the 25 mm whole gate
    cand["metrics"]["terminal_rmse_mm"] = 41.0  # violates the G1 35 mm terminal lock
    with pytest.raises(AcceptanceGateViolationError):
        _admit(cand)


def test_tv04_rejects_wrong_quaternion_order_and_non_unit_norm() -> None:
    cand_order = _build_valid_g1_candidate()
    cand_order["provenance"] = _provenance(
        capture_id="cap_bad_quat_order", model_sha256="a" * 64, quaternion_order="xyzw"
    )  # xyzw is the forbidden order
    with pytest.raises(QuaternionManifoldError):
        _admit(cand_order)
    cand_norm = _build_valid_g1_candidate()
    cand_norm["q"][10, 0] *= 1.05  # break ||q||_2 == 1
    with pytest.raises(QuaternionManifoldError):
        _admit(cand_norm)


def test_tv05_rejects_q_only_fit_with_inconsistent_velocity_or_stripped_accel() -> None:
    cand = _build_valid_g1_candidate()
    cand["v"][:, 3] = 0.0  # zeroed joint velocity inconsistent with qdot = N(q)v
    with pytest.raises(KinematicConsistencyError):
        _admit(cand)


def test_tv06_rejects_stagnation_falsely_labeled_convergence_and_empty_markers() -> (
    None
):
    cand_stag = _build_valid_g1_candidate()
    cand_stag["metrics"]["solver_status"] = "CONVERGED"
    cand_stag["metrics"]["solver_step_norm"] = 0.0  # zero-step stagnation
    with pytest.raises(DynamicInfeasibilityError):
        _admit(cand_stag)
    cand_empty = _build_valid_g1_candidate()
    cand_empty["metrics"]["observed_marker_fraction"] = 0.0  # unobservable markers
    with pytest.raises(AcceptanceGateViolationError):
        _admit(cand_empty)


def test_tv07_rejects_bool_coercion_and_nonfinite_inputs_pre_cast() -> None:
    cand_bool = _build_valid_g1_candidate()
    cand_bool["tau"] = np.ones_like(cand_bool["tau"], dtype=bool)
    with pytest.raises(AnchorContractError):
        _admit(cand_bool)
    cand_nan = _build_valid_g1_candidate()
    cand_nan["q"][5, 4] = np.nan
    with pytest.raises(AnchorContractError):
        _admit(cand_nan)


def test_tv08_replay_fails_closed_on_feedback_leakage_or_state_resets() -> None:
    anchor = _admit(_build_valid_g1_candidate())
    with pytest.raises(ReplayVerificationError):
        verify_independent_open_loop_replay(
            anchor, _analytic_dynamics_rhs, kp_gains=np.array([10.0, 0.0, 0.0, 0.0])
        )
    with pytest.raises(ReplayVerificationError):
        verify_independent_open_loop_replay(
            anchor, _analytic_dynamics_rhs, state_reset_count=1
        )


class _NonRepeatableDynamics:
    """Deterministic per rollout, but perturbs any input tuple already seen."""

    def __init__(self) -> None:
        self._seen: set[bytes] = set()

    def __call__(
        self, t: float, q: np.ndarray, v: np.ndarray, tau: np.ndarray, lam: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        key = np.asarray([t], dtype=np.float64).tobytes() + q.tobytes() + v.tobytes()
        qdot, vdot = _analytic_dynamics_rhs(t, q, v, tau, lam)
        if key in self._seen:
            return qdot, vdot + 1e-12  # a repeated run is not bitwise equal
        self._seen.add(key)
        return qdot, vdot


def test_tv08b_replay_fails_closed_on_non_repeatable_dynamics() -> None:
    anchor = _admit(_build_valid_g1_candidate())
    with pytest.raises(ReplayVerificationError):
        verify_independent_open_loop_replay(anchor, _NonRepeatableDynamics())


def test_terminal_phase_mask_spans_the_last_15_percent_of_the_span() -> None:
    t = np.linspace(10.0, 12.0, 201)  # non-zero start: the mask must be span-relative
    mask = _terminal_phase_mask(t)
    np.testing.assert_array_equal(mask, t >= 10.0 + TERMINAL_FRACTION * 2.0)
    assert not mask[0]
    assert mask[-1]
