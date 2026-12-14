"""Failing-first zero-mock TDD suite for issue #15824 (Panel th_8192b541f815).

Covers:
- Coupled mass-matrix 7-term acceleration ledger and power laws (Section 1)
- Disjoint ZVCF/2 vs ZTCF/1 semantics and isolation identities (Section 2)
- Contact conventions (frozen_reaction vs resolved_contact) & active-set check
- Four matched forward rollouts, rigidified shaft parity & player metrics (Section 3)
- Draft 2020-12 JSON schema validation & strict finite float64 export
- Real MuJoCo and Pinocchio engine adapters with preloaded flexible shafts
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
import pytest

from src.shared.python.analysis.counterfactuals import (
    ContactConvention,
    CounterfactualEngine,
    HandWrenchFrame,
    RolloutSuiteOptions,
    compute_coupled_ledger,
)
from src.shared.python.analysis.dynamics_query import (
    AnalyticCoupledFixture,
    CoupledLedgerRequest,
)
from src.shared.python.analysis.ledger_types import (
    HandWrench,
    PowerBalanceLedger,
    WrenchConvention,
    validate_real_vector,
    validate_spd_mass_matrix,
)
from src.shared.python.io.simulation_output import export_counterfactual_bundle_v2
from src.shared.python.simulation_backends.zvcf_v2 import (
    ZvcfActiveSetMismatchError,
    ZvcfContractError,
    ZvcfNonFiniteInputError,
    ZvcfNonSPDError,
)

G_STD = 9.80665
pytestmark = pytest.mark.unit
SCHEMA_PATH = (
    Path(__file__).resolve().parents[3]
    / "schemas"
    / "counterfactual_bundle_v2.schema.json"
)


def build_scaled_coupled_preloaded_oracle() -> dict[str, Any]:
    """Analytic float64 oracle for 2-DOF coupled arm + preloaded flexible shaft."""
    m1, L1, lc1, Ic1 = 3.0, 0.6, 0.3, 0.09
    m2, L2, lc2, Ic2 = 0.4, 1.0, 0.5, 0.04
    ks, p0, ds = 120.0, 4.5, 1.8

    q = np.array([0.5, -0.3], dtype=np.float64)
    qdot = np.array([4.0, -2.5], dtype=np.float64)
    u = np.array([18.0, -3.2], dtype=np.float64)
    B = np.array([[1.0, 0.25], [0.0, 1.0]], dtype=np.float64)
    Q_other = np.array([0.0, -0.35], dtype=np.float64)
    J = np.array([[0.0, 1.0]], dtype=np.float64)
    lam = np.array([2.4], dtype=np.float64)

    alpha = Ic1 + m1 * lc1**2 + Ic2 + m2 * (L1**2 + lc2**2)
    beta = m2 * L1 * lc2
    delta = Ic2 + m2 * lc2**2
    c2 = float(np.cos(q[1]))
    s2 = float(np.sin(q[1]))

    M = np.array(
        [[alpha + 2.0 * beta * c2, delta + beta * c2], [delta + beta * c2, delta]],
        dtype=np.float64,
    )
    c_vec = np.array(
        [
            -beta * s2 * (2.0 * qdot[0] * qdot[1] + qdot[1] ** 2),
            beta * s2 * qdot[0] ** 2,
        ],
        dtype=np.float64,
    )
    g_vec = np.array(
        [
            (m1 * lc1 + m2 * L1) * G_STD * np.cos(q[0])
            + m2 * lc2 * G_STD * np.cos(q[0] + q[1]),
            m2 * lc2 * G_STD * np.cos(q[0] + q[1]),
        ],
        dtype=np.float64,
    )
    Kx = np.array([0.0, ks * q[1] + p0], dtype=np.float64)
    Dx_dot = np.array([0.0, ds * qdot[1]], dtype=np.float64)
    Bu = B @ u
    JT_lam = J.T @ lam

    a_act = np.linalg.solve(M, Bu)
    a_coriolis = np.linalg.solve(M, -c_vec)
    a_gravity = np.linalg.solve(M, -g_vec)
    a_shaft_elastic = np.linalg.solve(M, -Kx)
    a_shaft_damping = np.linalg.solve(M, -Dx_dot)
    a_constraint = np.linalg.solve(M, JT_lam)
    a_other = np.linalg.solve(M, Q_other)
    a_full = (
        a_act
        + a_coriolis
        + a_gravity
        + a_shaft_elastic
        + a_shaft_damping
        + a_constraint
        + a_other
    )
    # Canonical ZVCF excludes preload -Kx, gravity, damping, Coriolis; constraint frozen
    a_zvcf_frozen = a_act
    a_ztcf_frozen = (
        a_coriolis
        + a_gravity
        + a_shaft_elastic
        + a_shaft_damping
        + a_constraint
        + a_other
    )

    P_elastic = float((-Kx) @ qdot)  # -(120*(-0.3) + 4.5)*(-2.5) = -78.75 W
    P_damping = float((-Dx_dot) @ qdot)  # -(1.8*(-2.5))*(-2.5) = -11.25 W <= 0

    return {
        "q": q,
        "qdot": qdot,
        "u": u,
        "M": M,
        "B": B,
        "c_vec": c_vec,
        "g_vec": g_vec,
        "Kx": Kx,
        "Dx_dot": Dx_dot,
        "J": J,
        "lam": lam,
        "Q_other": Q_other,
        "a_act": a_act,
        "a_coriolis": a_coriolis,
        "a_gravity": a_gravity,
        "a_shaft_elastic": a_shaft_elastic,
        "a_shaft_damping": a_shaft_damping,
        "a_constraint": a_constraint,
        "a_other": a_other,
        "a_full": a_full,
        "a_zvcf_frozen": a_zvcf_frozen,
        "a_ztcf_frozen": a_ztcf_frozen,
        "P_elastic": P_elastic,
        "P_damping": P_damping,
        "L1": L1,
        "L2": L2,
    }


def test_coupled_ledger_exact_closure_and_power_laws() -> None:
    oracle = build_scaled_coupled_preloaded_oracle()
    ledger = compute_coupled_ledger(
        CoupledLedgerRequest(
            q=oracle["q"],
            qdot=oracle["qdot"],
            u=oracle["u"],
            M=oracle["M"],
            B=oracle["B"],
            c_vec=oracle["c_vec"],
            g_vec=oracle["g_vec"],
            Kx=oracle["Kx"],
            Dx_dot=oracle["Dx_dot"],
            J=oracle["J"],
            lam=oracle["lam"],
            Q_other=oracle["Q_other"],
            contact_convention=ContactConvention.FROZEN_REACTION,
            hand_wrench_frame=HandWrenchFrame.WORLD_Z_UP,
        )
    )

    reconstructed = (
        ledger.a_act
        + ledger.a_coriolis
        + ledger.a_gravity
        + ledger.a_shaft_elastic
        + ledger.a_shaft_damping
        + ledger.a_constraint
        + ledger.a_other
    )
    rel_err = np.linalg.norm(reconstructed - ledger.a_full) / max(
        1.0, float(np.linalg.norm(ledger.a_full))
    )
    assert rel_err < 1e-10
    np.testing.assert_allclose(ledger.a_full, oracle["a_full"], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(
        ledger.a_gravity, oracle["a_gravity"], rtol=0.0, atol=1e-12
    )
    np.testing.assert_allclose(
        ledger.a_shaft_elastic, oracle["a_shaft_elastic"], rtol=0.0, atol=1e-12
    )
    assert np.isclose(ledger.power_elastic_w, oracle["P_elastic"], rtol=0.0, atol=1e-12)
    assert ledger.power_damping_w <= 0.0
    assert np.isclose(ledger.power_damping_w, oracle["P_damping"], rtol=0.0, atol=1e-12)
    assert ledger.hand_wrench_frame == HandWrenchFrame.WORLD_Z_UP
    # Verify P_elastic == -dU/dt explicitly
    du_dt = float(oracle["Kx"] @ oracle["qdot"])
    assert ledger.power.validate_elastic_rate(du_dt) <= 1e-12


def test_disjoint_zvcf_ztcf_and_counterfactual_isolation_identities() -> None:
    oracle = build_scaled_coupled_preloaded_oracle()
    engine = CounterfactualEngine.from_analytic_fixture(oracle)

    res = engine.evaluate_fixed_state(
        q=oracle["q"],
        qdot=oracle["qdot"],
        u=oracle["u"],
        contact_convention=ContactConvention.FROZEN_REACTION,
    )

    # Canonical ZVCF excludes shaft elastic preload -Kx, damping, gravity, Coriolis
    np.testing.assert_allclose(
        res.a_zvcf_v2, oracle["a_zvcf_frozen"], rtol=0.0, atol=1e-12
    )
    # Instantaneous ZTCF includes complete passive DRIFT (including -Kx and -Dx_dot)
    np.testing.assert_allclose(
        res.a_ztcf_v1, oracle["a_ztcf_frozen"], rtol=0.0, atol=1e-12
    )
    np.testing.assert_allclose(
        res.a_ztcf_v1 + res.a_zvcf_v2, res.a_full, rtol=0.0, atol=1e-12
    )
    # Canonical ZVCF at u=0 is strictly zero even with nonzero shaft preload -Kx
    res_zero_u = engine.evaluate_fixed_state(
        q=oracle["q"],
        qdot=oracle["qdot"],
        u=np.zeros_like(oracle["u"]),
        contact_convention=ContactConvention.FROZEN_REACTION,
    )
    assert float(np.max(np.abs(res_zero_u.a_zvcf_v2))) <= 1e-15

    # Gravity isolation: baseline - gravity_off == gravity_only
    np.testing.assert_allclose(
        res.a_full - res.a_gravity_off, res.a_gravity_only, rtol=0.0, atol=1e-12
    )
    # Shaft elastic isolation: baseline - shaft_elastic_off == shaft_elastic_only
    np.testing.assert_allclose(
        res.a_full - res.a_shaft_elastic_off,
        res.a_shaft_elastic_only,
        rtol=0.0,
        atol=1e-12,
    )
    # Per-actuator linear superposition under frozen_reaction: sum_j(M^-1 B_j u_j) == M^-1 B u
    sum_single_actuators = np.sum(res.a_single_actuator_terms, axis=0)
    np.testing.assert_allclose(sum_single_actuators, res.a_act, rtol=0.0, atol=1e-13)


def test_resolved_contact_projector_and_four_matched_rollouts(tmp_path: Path) -> None:
    oracle = build_scaled_coupled_preloaded_oracle()
    engine = CounterfactualEngine.from_analytic_fixture(oracle)

    # Resolved contact enforces J @ a_zvcf_v2 == 0 and workless constraint power
    qdot_consistent = np.array([4.0, 0.0], dtype=np.float64)
    res_rc = engine.evaluate_fixed_state(
        q=oracle["q"],
        qdot=qdot_consistent,
        u=oracle["u"],
        contact_convention=ContactConvention.RESOLVED_CONTACT,
    )
    np.testing.assert_allclose(oracle["J"] @ res_rc.a_zvcf_v2, np.zeros(1), atol=1e-12)
    np.testing.assert_allclose(
        res_rc.a_ztcf_v1 + res_rc.a_zvcf_v2, res_rc.a_full, rtol=0.0, atol=1e-12
    )
    assert res_rc.power.validate_workless_constraint() <= 1e-12
    np.testing.assert_allclose(
        res_rc.a_full - res_rc.a_gravity_off, res_rc.a_gravity_only, atol=1e-12
    )
    np.testing.assert_allclose(
        res_rc.a_full - res_rc.a_shaft_elastic_off,
        res_rc.a_shaft_elastic_only,
        atol=1e-12,
    )

    # Active-set mismatch under resolved_contact must fail closed
    with pytest.raises(ZvcfActiveSetMismatchError):
        engine.evaluate_fixed_state(
            q=oracle["q"],
            qdot=qdot_consistent,
            u=oracle["u"],
            contact_convention=ContactConvention.RESOLVED_CONTACT,
            active_sets=((1,), (0,)),
        )

    # Four matched rollouts + schema-valid JSON export
    bundle = engine.run_matched_rollout_suite(
        q0=np.array([0.2, -0.35], dtype=np.float64),
        qdot0=np.array([1.0, 0.5], dtype=np.float64),
        t_start_s=0.0,
        t_branch_s=0.05,
        t_impact_s=0.15,
        dt_s=0.001,
        options=RolloutSuiteOptions(
            contact_convention=ContactConvention.FROZEN_REACTION,
            hand_wrench_frame=HandWrenchFrame.GRIP_LOCAL,
        ),
    )
    expected_keys = {
        "baseline",
        "ztcf_zero_torque",
        "single_joint_torque_removal",
        "gravity_off_copied_state",
        "gravity_off_earlier_start",
        "rigidified_shaft",
    }
    assert set(bundle.rollouts.keys()) == expected_keys
    # Rigidified shaft matches initial club mass, inertia, and clubhead pose
    assert bundle.rigidified_shaft_parity.mass_error_kg < 1e-12
    assert bundle.rigidified_shaft_parity.inertia_error_kgm2 < 1e-12
    assert bundle.rigidified_shaft_parity.initial_pose_error_m < 1e-12

    # Rollout contract checks: zero control in ZTCF, ablated joint 0, copied state at branch
    assert float(np.max(np.abs(bundle.rollouts["ztcf_zero_torque"].u))) == 0.0
    assert (
        float(np.max(np.abs(bundle.rollouts["single_joint_torque_removal"].u[:, 0])))
        == 0.0
    )
    assert bundle.rollouts["gravity_off_copied_state"].switch_time_s == pytest.approx(
        0.05
    )
    assert bundle.rollouts["gravity_off_earlier_start"].switch_time_s == pytest.approx(
        0.0
    )
    assert (
        bundle.rollouts["gravity_off_copied_state"].initial_preload_j is not None
        and bundle.rollouts["gravity_off_copied_state"].initial_preload_j > 0.0
    )
    # Gravity-off copied-state starts from exact baseline state at t_branch
    base_t = bundle.rollouts["baseline"].time_s
    branch_idx = int(np.argmin(np.abs(base_t - 0.05)))
    np.testing.assert_allclose(
        bundle.rollouts["gravity_off_copied_state"].q[0],
        bundle.rollouts["baseline"].q[branch_idx],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        bundle.rollouts["gravity_off_copied_state"].qdot[0],
        bundle.rollouts["baseline"].qdot[branch_idx],
        atol=1e-12,
    )
    # Rigidified shaft keeps flex DOF locked at 0
    assert float(np.max(np.abs(bundle.rollouts["rigidified_shaft"].q[:, 1]))) == 0.0
    assert float(np.max(np.abs(bundle.rollouts["rigidified_shaft"].qdot[:, 1]))) == 0.0

    # Export and validate against Draft 2020-12 schema
    out_file = tmp_path / "bundle_v2.json"
    payload = export_counterfactual_bundle_v2(bundle, output_path=out_file)
    assert payload["schema_version"] == "counterfactual_bundle/2.0.0"
    assert payload["hand_wrench_frame"] == "grip_local"
    assert payload["fixed_state_ledger"]["normalized_closure_residual"] < 1e-10
    assert out_file.exists()
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(
        json.loads(out_file.read_text(encoding="utf-8"))
    )


def test_resolved_contact_without_active_jacobian_fails_closed() -> None:
    """A declared resolved_contact must never fall through to an unconstrained solve."""
    oracle = build_scaled_coupled_preloaded_oracle()

    def resolved_request(j_mat: Any) -> CoupledLedgerRequest:
        return CoupledLedgerRequest(
            q=oracle["q"],
            qdot=oracle["qdot"],
            u=oracle["u"],
            M=oracle["M"],
            B=oracle["B"],
            c_vec=oracle["c_vec"],
            g_vec=oracle["g_vec"],
            Kx=oracle["Kx"],
            Dx_dot=oracle["Dx_dot"],
            J=j_mat,
            lam=oracle["lam"],
            Q_other=oracle["Q_other"],
            contact_convention=ContactConvention.RESOLVED_CONTACT,
        )

    with pytest.raises(ZvcfContractError):
        compute_coupled_ledger(resolved_request(None))
    with pytest.raises(ZvcfContractError):
        compute_coupled_ledger(resolved_request(np.zeros((0, 2), dtype=np.float64)))

    # frozen_reaction stays the only convention that tolerates an absent Jacobian
    frozen = compute_coupled_ledger(
        CoupledLedgerRequest(
            q=oracle["q"],
            qdot=oracle["qdot"],
            u=oracle["u"],
            M=oracle["M"],
            B=oracle["B"],
            c_vec=oracle["c_vec"],
            g_vec=oracle["g_vec"],
            Kx=oracle["Kx"],
            Dx_dot=oracle["Dx_dot"],
            J=None,
            lam=oracle["lam"],
            Q_other=oracle["Q_other"],
            contact_convention=ContactConvention.FROZEN_REACTION,
        )
    )
    assert frozen.contact_convention is ContactConvention.FROZEN_REACTION

    # A suite cannot publish a resolved_contact bundle from a Jacobian-less fixture
    engine = CounterfactualEngine(AnalyticCoupledFixture())
    with pytest.raises(ZvcfContractError):
        engine.run_matched_rollout_suite(
            q0=np.array([0.2, -0.35], dtype=np.float64),
            qdot0=np.array([1.0, 0.5], dtype=np.float64),
            t_start_s=0.0,
            t_branch_s=0.05,
            t_impact_s=0.15,
            dt_s=0.01,
            options=RolloutSuiteOptions(
                contact_convention=ContactConvention.RESOLVED_CONTACT
            ),
        )


def test_exported_bundle_records_rigidified_shaft_parity(tmp_path: Path) -> None:
    """WP-3: the exported v2 bundle and schema carry the rigidification record."""
    oracle = build_scaled_coupled_preloaded_oracle()
    engine = CounterfactualEngine.from_analytic_fixture(oracle)
    bundle = engine.run_matched_rollout_suite(
        q0=np.array([0.2, -0.35], dtype=np.float64),
        qdot0=np.array([1.0, 0.5], dtype=np.float64),
        t_start_s=0.0,
        t_branch_s=0.05,
        t_impact_s=0.15,
        dt_s=0.005,
    )
    out_file = tmp_path / "bundle_v2_parity.json"
    payload = export_counterfactual_bundle_v2(bundle, output_path=out_file)

    expected = {
        "mass_error_kg": bundle.rigidified_shaft_parity.mass_error_kg,
        "inertia_error_kgm2": bundle.rigidified_shaft_parity.inertia_error_kgm2,
        "initial_pose_error_m": bundle.rigidified_shaft_parity.initial_pose_error_m,
    }
    assert payload["rigidified_shaft_parity"] == expected
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert written["rigidified_shaft_parity"] == expected

    # The record is schema-required: dropping it must fail Draft 2020-12 validation
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert "rigidified_shaft_parity" in schema["required"]
    stripped = dict(payload)
    stripped.pop("rigidified_shaft_parity")
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.Draft202012Validator(schema).validate(stripped)


def test_exported_bundle_records_per_actuator_superposition_terms(
    tmp_path: Path,
) -> None:
    """WP-2/WP-3: the per-actuator superposition evidence survives the export."""
    oracle = build_scaled_coupled_preloaded_oracle()
    engine = CounterfactualEngine.from_analytic_fixture(oracle)
    bundle = engine.run_matched_rollout_suite(
        q0=np.array([0.2, -0.35], dtype=np.float64),
        qdot0=np.array([1.0, 0.5], dtype=np.float64),
        t_start_s=0.0,
        t_branch_s=0.05,
        t_impact_s=0.15,
        dt_s=0.005,
    )
    out_file = tmp_path / "bundle_v2_single_actuator.json"
    payload = export_counterfactual_bundle_v2(bundle, output_path=out_file)

    expected = bundle.fixed_state_ledger.a_single_actuator_terms.tolist()
    assert payload["fixed_state_ledger"]["a_single_actuator_terms"] == expected
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert written["fixed_state_ledger"]["a_single_actuator_terms"] == expected

    # The record is schema-required: dropping it must fail Draft 2020-12 validation
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    ledger_schema = schema["$defs"]["fixedStateLedger"]
    assert "a_single_actuator_terms" in ledger_schema["required"]
    stripped = json.loads(json.dumps(payload))
    stripped["fixed_state_ledger"].pop("a_single_actuator_terms")
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.Draft202012Validator(schema).validate(stripped)


def test_rigidified_parity_measures_the_certified_shaft_lock() -> None:
    """Rigidified parity errors are model measurements, not differences of one literal."""
    fixture = AnalyticCoupledFixture()
    q0 = np.array([0.5, -0.3], dtype=np.float64)

    matched, offset = fixture.rigidified_parity_at(q0)
    assert offset == pytest.approx(-0.3)
    assert matched.mass_error_kg < 1e-12
    assert matched.inertia_error_kgm2 < 1e-12
    assert matched.initial_pose_error_m < 1e-12

    # Locking the shaft somewhere other than q0[1] moves the club centre of mass, so
    # the grip-referenced club inertia differs by 2*beta*(cos q2 - cos lock). Rigidification
    # locks a coordinate and shares the body parameters, so the club mass stays matched.
    beta = fixture.m2 * fixture.L1 * fixture.lc2
    expected_inertia_error = abs(2.0 * beta * (np.cos(-0.3) - np.cos(0.45)))
    mismatched, mismatch_offset = fixture.rigidified_parity_at(
        q0, club_angle_offset=0.45
    )
    assert mismatch_offset == pytest.approx(0.45)
    assert mismatched.inertia_error_kgm2 == pytest.approx(
        expected_inertia_error, rel=1e-9, abs=1e-15
    )
    assert mismatched.initial_pose_error_m > 1e-6
    assert mismatched.mass_error_kg < 1e-12


def test_rigidified_parity_reads_the_surrogate_construction() -> None:
    """The parity record must be computed from the state the surrogate launches from."""
    fixture = AnalyticCoupledFixture()
    q0 = np.array([0.5, -0.3], dtype=np.float64)

    matched, offset = fixture.rigidified_parity_at(
        q0, surrogate_q_init=np.array([0.5, 0.0], dtype=np.float64)
    )
    assert offset == pytest.approx(-0.3)
    assert matched.initial_pose_error_m < 1e-12

    # Launching the surrogate from another arm angle moves its clubhead, so the record
    # must report the mismatch instead of re-comparing ``q0`` against itself.
    drifted, _ = fixture.rigidified_parity_at(
        q0, surrogate_q_init=np.array([0.6, 0.0], dtype=np.float64)
    )
    assert drifted.initial_pose_error_m > 1e-3


def test_bundle_parity_certifies_the_rigidified_rollout_that_ran() -> None:
    """WP-3: the recorded parity must describe the rollout stored in the bundle."""
    oracle = build_scaled_coupled_preloaded_oracle()
    engine = CounterfactualEngine.from_analytic_fixture(oracle)
    fx = engine.fixture
    bundle = engine.run_matched_rollout_suite(
        q0=np.array([0.2, -0.35], dtype=np.float64),
        qdot0=np.array([1.0, 0.5], dtype=np.float64),
        t_start_s=0.0,
        t_branch_s=0.05,
        t_impact_s=0.15,
        dt_s=0.001,
        options=RolloutSuiteOptions(
            contact_convention=ContactConvention.FROZEN_REACTION,
            hand_wrench_frame=HandWrenchFrame.GRIP_LOCAL,
        ),
    )
    baseline = bundle.rollouts["baseline"]
    rigid = bundle.rollouts["rigidified_shaft"]

    # The surrogate launches from the flexible arm angle with the flex coordinate
    # zeroed, so its lock has to be the flexible model's initial shaft angle.
    assert float(rigid.q[0][0]) == pytest.approx(float(baseline.q[0][0]), abs=1e-12)
    assert float(rigid.q[0][1]) == 0.0

    p_flex = fx.clubhead_position_world(baseline.q[0], club_angle_offset=0.0)
    p_rigid = fx.clubhead_position_world(
        np.array([float(rigid.q[0][0]), float(baseline.q[0][1])], dtype=np.float64),
        club_angle_offset=0.0,
    )
    assert bundle.rigidified_shaft_parity.initial_pose_error_m == pytest.approx(
        float(np.linalg.norm(p_flex - p_rigid)), abs=1e-12
    )


def test_rigidified_rollout_integrates_with_locked_coupled_inertia() -> None:
    """The rigidified rollout uses M11(q_locked), not a decoupled inertia."""
    oracle = build_scaled_coupled_preloaded_oracle()
    engine = CounterfactualEngine.from_analytic_fixture(oracle)
    fx = engine.fixture
    q0 = np.array([0.2, -0.35], dtype=np.float64)
    qdot0 = np.array([1.0, 0.5], dtype=np.float64)
    u = fx.default_u
    q_locked = np.array([q0[0], q0[1]], dtype=np.float64)

    acc, p_elastic = engine._accel_for_rollout(
        q0,
        qdot0,
        u,
        contact_convention=ContactConvention.FROZEN_REACTION,
        gravity_enabled=True,
        rigidified=True,
        club_angle_offset=float(q0[1]),
    )

    load = (
        float((fx.B @ u)[0]) - float(fx.gravity_vec(q_locked)[0]) + float(fx.Q_other[0])
    )
    expected = load / float(fx.mass_matrix(q_locked)[0, 0])
    assert acc[0] == pytest.approx(expected, rel=0.0, abs=1e-12)
    assert acc[1] == 0.0
    assert p_elastic == 0.0


def test_dbc_preconditions_and_hand_wrench_contracts() -> None:
    # PRE-LEDGER-01: reject bool before coercion
    with pytest.raises(ZvcfNonFiniteInputError):
        validate_real_vector([True, 1.0], "q", 2)
    with pytest.raises(ZvcfNonFiniteInputError):
        validate_real_vector([np.nan, 0.0], "q", 2)

    # PRE-LEDGER-01: SPD, symmetry, condition number
    with pytest.raises(ZvcfNonSPDError):
        validate_spd_mass_matrix(np.array([[1.0, 0.5], [0.0, 1.0]]))
    with pytest.raises(ZvcfNonSPDError):
        validate_spd_mass_matrix(np.array([[1.0, 2.0], [2.0, 1.0]]))
    with pytest.raises(ZvcfNonSPDError):
        validate_spd_mass_matrix(np.diag([1.0, 1e-14]))

    # POST-LEDGER-02: positive damping power rejected
    with pytest.raises(ZvcfContractError):
        PowerBalanceLedger(
            power_elastic_w=0.0,
            power_damping_w=1e-6,
            power_act_w=0.0,
            power_gravity_w=0.0,
            power_constraint_w=0.0,
        )

    # Dual-hand wrench contract verifies net == lead + trail
    lead = np.array([10.0, -2.0, 5.0, 1.0, 2.0, -0.5])
    trail = np.array([-4.0, 6.0, 3.0, -0.5, 1.0, 0.8])
    hw = HandWrench(
        wrench_6d=lead + trail,
        hand_wrench_frame=HandWrenchFrame.CLUB_HOSEL_LOCAL,
        wrench_convention=WrenchConvention.FORCE_ON_CLUB_BY_HANDS,
        w_lead_hand=lead,
        w_trail_hand=trail,
        regularisation_grip=1e-4,
    )
    assert hw.hand_wrench_frame == HandWrenchFrame.CLUB_HOSEL_LOCAL
    with pytest.raises(ZvcfContractError):
        HandWrench(
            wrench_6d=lead,
            hand_wrench_frame=HandWrenchFrame.WORLD_Z_UP,
            w_lead_hand=lead,
            w_trail_hand=trail,
        )


def test_mujoco_drift_control_preloaded_flexible_shaft_ledger() -> None:
    mujoco = pytest.importorskip("mujoco")
    if not isinstance(getattr(mujoco, "__version__", None), str):
        pytest.skip("real mujoco package not installed")
    from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.drift_control import (
        DriftControlDecomposer,
    )

    xml = """
    <mujoco model="preloaded_shaft_2dof">
      <compiler angle="radian"/>
      <option gravity="0 0 -9.80665" integrator="RK4" timestep="0.001"/>
      <worldbody>
        <body name="arm" pos="0 0 1.5">
          <joint name="shoulder" type="hinge" axis="0 -1 0" damping="0"/>
          <inertial pos="0.3 0 0" mass="3.0" diaginertia="0.09 0.09 0.09"/>
          <geom type="capsule" fromto="0 0 0 0.6 0 0" size="0.03"/>
          <body name="club" pos="0.6 0 0">
            <joint name="shaft_flex" type="hinge" axis="0 -1 0"
                   stiffness="120.0" springref="-0.0375" damping="1.8"/>
            <inertial pos="0.5 0 0" mass="0.4" diaginertia="0.04 0.04 0.04"/>
            <geom type="capsule" fromto="0 0 0 1.0 0 0" size="0.01"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <motor name="act_shoulder" joint="shoulder" gear="1"/>
        <motor name="act_shaft" joint="shaft_flex" gear="1"/>
      </actuator>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    decomposer = DriftControlDecomposer(model)

    qpos = np.array([0.5, -0.3], dtype=np.float64)
    qvel = np.array([4.0, -2.5], dtype=np.float64)
    ctrl = np.array([18.0, -3.2], dtype=np.float64)

    ledger = decomposer.compute_coupled_ledger(
        qpos,
        qvel,
        ctrl,
        contact_convention=ContactConvention.FROZEN_REACTION,
        hand_wrench_frame=HandWrenchFrame.WORLD_Z_UP,
    )

    assert ledger.normalized_closure_residual < 1e-10
    np.testing.assert_allclose(
        ledger.a_ztcf_v1 + ledger.a_zvcf_v2, ledger.a_full, rtol=0.0, atol=1e-11
    )
    # Preload = -k*(q2 - springref) = -120*(-0.3 - (-0.0375)) = +31.5 Nm -> Kx = -31.5 Nm
    # P_elastic = (-Kx) * qdot2 = 31.5 * (-2.5) = -78.75 W; P_damping = -1.8 * (-2.5)^2 = -11.25 W
    assert np.isclose(ledger.power_elastic_w, -78.75, atol=1e-9)
    assert np.isclose(ledger.power_damping_w, -11.25, atol=1e-9)
    assert ledger.power_damping_w <= 0.0
    # Cross-check MuJoCo gravity & Coriolis accelerations against analytic oracle
    oracle = build_scaled_coupled_preloaded_oracle()
    np.testing.assert_allclose(ledger.a_gravity, oracle["a_gravity"], atol=1e-10)
    np.testing.assert_allclose(ledger.a_coriolis, oracle["a_coriolis"], atol=1e-10)
    np.testing.assert_allclose(
        ledger.a_shaft_elastic, oracle["a_shaft_elastic"], atol=1e-10
    )
    np.testing.assert_allclose(
        ledger.a_shaft_damping, oracle["a_shaft_damping"], atol=1e-10
    )

    # Zero-control ZVCF excludes shaft elastic preload
    ledger_zero = decomposer.compute_coupled_ledger(
        qpos,
        qvel,
        np.zeros_like(ctrl),
        contact_convention=ContactConvention.FROZEN_REACTION,
    )
    assert float(np.max(np.abs(ledger_zero.a_zvcf_v2))) <= 1e-14
    assert float(np.linalg.norm(ledger_zero.a_shaft_elastic)) > 1.0


def test_pinocchio_coupled_ledger_with_shaft_springs() -> None:
    pin = pytest.importorskip("pinocchio")
    if not isinstance(getattr(pin, "__version__", None), str) or not callable(
        getattr(pin, "Model", None)
    ):
        pytest.skip("real pinocchio package not installed")
    from src.engines.physics_engines.pinocchio.python.pinocchio_physics_engine import (
        PinocchioPhysicsEngine,
    )
    from src.engines.physics_engines.pinocchio.python.shaft_springs import ShaftSprings

    model = pin.Model()
    model.gravity.linear = np.array([0.0, 0.0, -G_STD], dtype=np.float64)
    axis_neg_y = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    j1 = model.addJoint(
        0, pin.JointModelRevoluteUnaligned(axis_neg_y), pin.SE3.Identity(), "shoulder"
    )
    model.appendBodyToJoint(
        j1,
        pin.Inertia(3.0, np.array([0.3, 0.0, 0.0]), np.diag([0.09, 0.09, 0.09])),
        pin.SE3.Identity(),
    )
    j2 = model.addJoint(
        j1,
        pin.JointModelRevoluteUnaligned(axis_neg_y),
        pin.SE3(np.eye(3), np.array([0.6, 0.0, 0.0])),
        "shaft_flex",
    )
    model.appendBodyToJoint(
        j2,
        pin.Inertia(0.4, np.array([0.5, 0.0, 0.0]), np.diag([0.04, 0.04, 0.04])),
        pin.SE3.Identity(),
    )

    engine = PinocchioPhysicsEngine()
    engine.model = model
    engine.data = model.createData()
    engine.q = np.zeros(model.nq, dtype=np.float64)
    engine.v = np.zeros(model.nv, dtype=np.float64)

    springs = ShaftSprings(
        names=("shaft_flex",),
        q_index=np.array([1], dtype=int),
        v_index=np.array([1], dtype=int),
        stiffness=np.array([120.0], dtype=np.float64),
        rest=np.array([-0.0375], dtype=np.float64),
        damping=np.array([1.8], dtype=np.float64),
    )

    q = np.array([0.5, -0.3], dtype=np.float64)
    v = np.array([4.0, -2.5], dtype=np.float64)
    tau = np.array([18.0, -3.2], dtype=np.float64)

    ledger = engine.compute_coupled_ledger(
        q,
        v,
        tau,
        shaft_springs=springs,
        contact_convention=ContactConvention.FROZEN_REACTION,
    )
    assert ledger.normalized_closure_residual < 1e-10
    np.testing.assert_allclose(
        ledger.a_ztcf_v1 + ledger.a_zvcf_v2, ledger.a_full, rtol=0.0, atol=1e-11
    )
    assert np.isclose(ledger.power_elastic_w, -78.75, atol=1e-9)
    assert np.isclose(ledger.power_damping_w, -11.25, atol=1e-9)
    assert ledger.power_damping_w <= 0.0
    # Verify Pinocchio matches analytic oracle gravity, Coriolis, elastic, and damping terms
    oracle = build_scaled_coupled_preloaded_oracle()
    np.testing.assert_allclose(ledger.a_gravity, oracle["a_gravity"], atol=1e-10)
    np.testing.assert_allclose(ledger.a_coriolis, oracle["a_coriolis"], atol=1e-10)
    np.testing.assert_allclose(
        ledger.a_shaft_elastic, oracle["a_shaft_elastic"], atol=1e-10
    )
    np.testing.assert_allclose(
        ledger.a_shaft_damping, oracle["a_shaft_damping"], atol=1e-10
    )


def test_myosuite_mixin_coupled_ledger_and_strict_export_rejection() -> None:
    mujoco = pytest.importorskip("mujoco")
    if not isinstance(getattr(mujoco, "__version__", None), str):
        pytest.skip("real mujoco package not installed")
    from src.engines.physics_engines.myosuite.python._drift_control import (
        DriftControlMixin,
    )

    xml = """
    <mujoco model="myosuite_preloaded_shaft">
      <compiler angle="radian"/>
      <option gravity="0 0 -9.80665" integrator="RK4" timestep="0.001"/>
      <worldbody>
        <body name="arm" pos="0 0 1.5">
          <joint name="shoulder" type="hinge" axis="0 -1 0" damping="0"/>
          <inertial pos="0.3 0 0" mass="3.0" diaginertia="0.09 0.09 0.09"/>
          <body name="club" pos="0.6 0 0">
            <joint name="shaft_flex" type="hinge" axis="0 -1 0"
                   stiffness="120.0" springref="-0.0375" damping="1.8"/>
            <inertial pos="0.5 0 0" mass="0.4" diaginertia="0.04 0.04 0.04"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <motor name="act_shoulder" joint="shoulder" gear="1"/>
        <motor name="act_shaft" joint="shaft_flex" gear="1"/>
      </actuator>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    class _RealSimHandle:
        def __init__(self, m: Any, d: Any) -> None:
            self.model = m
            self.data = d

    class _Adapter(DriftControlMixin):
        def __init__(self, sim: Any) -> None:
            self.sim = sim
            self.is_initialized = True

    adapter = _Adapter(_RealSimHandle(model, data))
    q = np.array([0.5, -0.3], dtype=np.float64)
    v = np.array([4.0, -2.5], dtype=np.float64)
    tau = np.array([18.0, -3.2], dtype=np.float64)
    ledger = adapter.compute_coupled_ledger(q, v, tau)
    assert ledger.normalized_closure_residual < 1e-10
    assert np.isclose(ledger.power_elastic_w, -78.75, atol=1e-9)
    assert np.isclose(ledger.power_damping_w, -11.25, atol=1e-9)

    with pytest.raises(ZvcfContractError):
        export_counterfactual_bundle_v2("not_a_bundle")  # type: ignore[arg-type]
