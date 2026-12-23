"""Failing-first zero-mock DbC tests for OSL-7 continuation handoff (#13044)."""

from __future__ import annotations

import ast
import json
import types
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, cast, overload

import numpy as np
import pytest

from src.shared.python.lifting.predictive_continuation_contract import (
    ContinuationBudgetExceededError,
    ContinuationContractError,
    MeshContinuationPolicy,
    MeshRungReceipt,
    Stage1ConvergedTrajectory,
    Stage2HandoffBundle,
    StageHandoffConvergenceError,
    build_stage2_initial_guess,
    convert_kinematics_y_up_to_z_up,
    validate_continuation_ledger,
    verify_handoff_seal,
)

pytestmark = pytest.mark.unit


def _valid_policy() -> MeshContinuationPolicy:
    return MeshContinuationPolicy(
        mesh_intervals=(15, 31, 51),
        max_total_iterations=2500,
        max_total_wall_clock_s=3600.0,
        stage1_max_residual_force_n=50.0,
        stage2_max_residual_force_n=25.0,
        stage1_max_residual_moment_nm=25.0,
        stage2_max_residual_moment_nm=15.0,
        min_activation=0.01,
    )


def test_tv01_mesh_schedule_and_budget_enforcement() -> None:
    policy = _valid_policy()
    assert policy.mesh_intervals == (15, 31, 51)
    for bad_sched in ((10, 51), (25, 25, 51), (15, 45), (True, 51)):
        with pytest.raises(ContinuationContractError):
            MeshContinuationPolicy(mesh_intervals=bad_sched)

    rungs_over_wall = (
        MeshRungReceipt(15, True, "Optimal", 400, 1e-6, 12.0, 5.0, 900.0),
        MeshRungReceipt(31, True, "Optimal", 900, 1e-6, 10.0, 4.0, 2800.0),
    )
    with pytest.raises(ContinuationBudgetExceededError):
        validate_continuation_ledger(rungs_over_wall, policy=policy)


def test_tv02_e98e0b5b_non_converged_stage1_blocks_handoff() -> None:
    policy = _valid_policy()
    e98_rung = (
        MeshRungReceipt(
            mesh_intervals=15,
            converged=False,
            solver_status="Maximum_Iterations_Exceeded",
            iterations=2000,
            scaled_constraint_violation=0.30,
            residual_peak_force_n=2472.0,
            residual_peak_moment_nm=310.0,
            wall_clock_s=1200.0,
        ),
    )
    with pytest.raises(StageHandoffConvergenceError):
        validate_continuation_ledger(e98_rung, policy=policy)


def test_tv03_y_up_rh_to_z_up_rh_so3_conversion_and_immutability() -> None:
    s = np.linspace(0.0, 1.0, 16, dtype=np.float64)
    pos_y_up = np.column_stack([0.05 + 0.0 * s, 0.22 + 0.50 * s, np.zeros_like(s)])
    raw_copy = pos_y_up.copy()
    pos_z_up = convert_kinematics_y_up_to_z_up(pos_y_up, source_frame="y_up_rh")
    assert np.array_equal(pos_y_up, raw_copy)
    assert not pos_z_up.flags.writeable
    np.testing.assert_allclose(pos_z_up[:, 0], 0.0, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(pos_z_up[:, 1], 0.05, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(pos_z_up[:, 2], 0.22 + 0.50 * s, rtol=0.0, atol=1e-15)
    g_z = convert_kinematics_y_up_to_z_up(
        np.array([[0.0, -9.80665, 0.0]], dtype=np.float64), source_frame="y_up_rh"
    )
    np.testing.assert_allclose(g_z[0], [0.0, 0.0, -9.80665], rtol=0.0, atol=1e-15)


def test_tv04_analytic_stage1_torque_to_stage2_muscle_handoff() -> None:
    policy = _valid_policy()
    rungs = (
        MeshRungReceipt(15, True, "Optimal", 350, 1e-6, 18.0, 8.0, 420.0),
        MeshRungReceipt(31, True, "Optimal", 500, 5e-7, 14.0, 6.0, 610.0),
    )
    t1 = np.linspace(0.0, 1.5, 32, dtype=np.float64)
    q1 = np.column_stack([0.4 * t1**2, -0.2 * t1**2])
    u1 = np.column_stack([0.8 * t1, -0.4 * t1])
    tau1 = np.tile(np.array([100.0, -14.0], dtype=np.float64), (32, 1))
    bar_y_up = np.column_stack([np.zeros(32), 0.22 + 0.30 * t1, np.zeros(32)])
    stage1 = Stage1ConvergedTrajectory(
        time_s=t1,
        q_rad=q1,
        u_rad_s=u1,
        tau_nm=tau1,
        barbell_pos_m=bar_y_up,
        source_frame="y_up_rh",
        coordinate_semantics="intrinsic_joints_only",
        rungs=rungs,
    )
    moment_arm_m = np.array([[0.05, 0.0], [0.0, 0.04]], dtype=np.float64)
    f_iso_max_n = np.array([4000.0, 2500.0], dtype=np.float64)
    bundle = build_stage2_initial_guess(
        stage1=stage1,
        policy=policy,
        target_mesh_intervals=51,
        moment_arm_matrix_m=moment_arm_m,
        max_isometric_force_n=f_iso_max_n,
    )
    assert bundle.frame_id == "z_up_rh"
    assert bundle.manuscript_label == "exploratory"
    assert bundle.stage2_objective is None
    assert bundle.tracked_comparison_rmse_rad is None
    assert bundle.time_s.shape == (52,)
    assert bundle.activation_seed.shape == (52, 2)
    np.testing.assert_allclose(bundle.activation_seed[:, 0], 0.50, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(bundle.activation_seed[:, 1], 0.01, rtol=0.0, atol=1e-12)
    # Joint 2 needs -14 N*m, which a single pulling muscle cannot produce: the clipped
    # 0.01 activation yields +1 N*m, so the reserve carries the -15 N*m remainder,
    # exactly at (not over) the Stage-2 reserve cap.
    np.testing.assert_allclose(bundle.reserve_torque_seed_nm[:, 0], 0.0, atol=1e-9)
    np.testing.assert_allclose(bundle.reserve_torque_seed_nm[:, 1], -15.0, atol=1e-9)
    muscle_nm = bundle.activation_seed @ (moment_arm_m * f_iso_max_n).T
    np.testing.assert_allclose(
        muscle_nm + bundle.reserve_torque_seed_nm,
        np.tile([100.0, -14.0], (52, 1)),
        atol=1e-9,
    )
    assert len(bundle.handoff_sha256) == 64
    assert verify_handoff_seal(bundle)


def test_tv05_pre_coercion_bool_nan_inf_rejected_under_python_o() -> None:
    for bad in (True, np.bool_(False), np.nan, np.inf, -np.inf):
        with pytest.raises(ContinuationContractError):
            MeshContinuationPolicy(max_total_wall_clock_s=cast(Any, bad))
        with pytest.raises(ContinuationContractError):
            convert_kinematics_y_up_to_z_up(
                np.array([[0.0, bad, 0.0]], dtype=object),
                source_frame="y_up_rh",
            )


def _single_joint_bundle(tau_nm: float) -> Stage2HandoffBundle:
    rungs = (MeshRungReceipt(15, True, "Optimal", 10, 0.0, 0.0, 0.0, 1.0),)
    t1 = np.linspace(0.0, 1.0, 16, dtype=np.float64)
    zeros: np.ndarray = np.zeros((16, 1), dtype=np.float64)
    stage1 = Stage1ConvergedTrajectory(
        time_s=t1,
        q_rad=zeros,
        u_rad_s=zeros,
        tau_nm=np.full((16, 1), tau_nm, dtype=np.float64),
        barbell_pos_m=np.zeros((16, 3), dtype=np.float64),
        source_frame="y_up_rh",
        coordinate_semantics="intrinsic_joints_only",
        rungs=rungs,
    )
    return build_stage2_initial_guess(
        stage1=stage1,
        policy=_valid_policy(),
        target_mesh_intervals=15,
        moment_arm_matrix_m=np.array([[0.05]], dtype=np.float64),
        max_isometric_force_n=np.array([1000.0], dtype=np.float64),
    )


def test_tv06_unrepresentable_torque_goes_to_reserve_not_dropped() -> None:
    bundle = _single_joint_bundle(-1.0)
    muscle_nm = 0.05 * 1000.0 * bundle.activation_seed[:, 0]
    np.testing.assert_allclose(muscle_nm + bundle.reserve_torque_seed_nm[:, 0], -1.0)
    np.testing.assert_allclose(bundle.reserve_torque_seed_nm[:, 0], -1.5, atol=1e-12)


def test_tv07_direct_bundle_construction_enforces_seal_and_exploratory_lock() -> None:
    bundle = _single_joint_bundle(0.5)
    assert verify_handoff_seal(bundle)
    with pytest.raises(ContinuationContractError):
        replace(bundle, handoff_sha256="")
    with pytest.raises(ContinuationContractError):
        replace(bundle, q_seed_rad=np.ones_like(bundle.q_seed_rad))
    with pytest.raises(ContinuationContractError):
        replace(bundle, stage2_objective=0.12)
    with pytest.raises(ContinuationContractError):
        replace(bundle, tracked_comparison_rmse_rad=0.3)
    object.__setattr__(bundle, "cumulative_iterations", 11)
    assert not verify_handoff_seal(bundle)
    with pytest.raises(ContinuationContractError):
        verify_handoff_seal(cast(Any, object()))  # not a bundle: typed contract error


def test_tv08_ledger_rejects_non_receipt_and_iteration_overrun() -> None:
    policy = _valid_policy()
    with pytest.raises(ContinuationContractError):
        validate_continuation_ledger(cast(Any, [object()]), policy=policy)
    over_iters = (
        MeshRungReceipt(15, True, "Optimal", 1500, 1e-6, 12.0, 5.0, 10.0),
        MeshRungReceipt(51, True, "Optimal", 1001, 1e-6, 10.0, 4.0, 10.0),
    )
    with pytest.raises(ContinuationBudgetExceededError):
        validate_continuation_ledger(over_iters, policy=policy)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("cumulative_wall_clock_s", float("nan")),
        ("cumulative_wall_clock_s", float("inf")),
        ("cumulative_iterations", object()),
        ("handoff_sha256", None),
    ],
)
def test_tv09_verify_seal_returns_false_never_raises_on_tamper(
    field: str, value: object
) -> None:
    bundle = _single_joint_bundle(0.5)
    object.__setattr__(bundle, field, value)
    assert verify_handoff_seal(bundle) is False


@pytest.mark.parametrize(
    "bad_int", [10**400, -(10**400)], ids=("1e400_int", "-1e400_int")
)
@pytest.mark.parametrize("target", ["receipt", "policy", "bundle"])
def test_tv10_overflow_int_rejected_as_contract_error(
    target: str, bad_int: int
) -> None:
    if target == "receipt":
        with pytest.raises(ContinuationContractError):
            MeshRungReceipt(
                15, True, "Optimal", 10, 0.0, 0.0, 0.0, cast(float, bad_int)
            )
    elif target == "policy":
        with pytest.raises(ContinuationContractError):
            replace(_valid_policy(), max_total_wall_clock_s=cast(float, bad_int))
    else:
        bundle = _single_joint_bundle(0.5)
        with pytest.raises(ContinuationContractError):
            replace(bundle, cumulative_wall_clock_s=cast(float, bad_int))


_RAGGED = [[0.0]] * 15 + [[0.0, 1.0]]


@pytest.mark.parametrize("field", ["q_rad", "u_rad_s", "tau_nm", "time_s"])
def test_tv11_ragged_array_rejected_as_contract_error(field: str) -> None:
    """A ragged list must raise the contract error, never numpy's raw ValueError."""
    rungs = (MeshRungReceipt(15, True, "Optimal", 10, 0.0, 0.0, 0.0, 1.0),)
    zeros: np.ndarray = np.zeros((16, 1), dtype=np.float64)
    kwargs: dict[str, Any] = {
        "time_s": np.linspace(0.0, 1.0, 16, dtype=np.float64),
        "q_rad": zeros,
        "u_rad_s": zeros,
        "tau_nm": zeros,
        "barbell_pos_m": np.zeros((16, 3), dtype=np.float64),
        "source_frame": "y_up_rh",
        "coordinate_semantics": "intrinsic_joints_only",
        "rungs": rungs,
    }
    kwargs[field] = _RAGGED
    with pytest.raises(ContinuationContractError, match="ragged"):
        Stage1ConvergedTrajectory(**kwargs)


def test_tv11_ragged_moment_arm_matrix_rejected_as_contract_error() -> None:
    rungs = (MeshRungReceipt(15, True, "Optimal", 10, 0.0, 0.0, 0.0, 1.0),)
    zeros: np.ndarray = np.zeros((16, 1), dtype=np.float64)
    traj = Stage1ConvergedTrajectory(
        time_s=np.linspace(0.0, 1.0, 16, dtype=np.float64),
        q_rad=zeros,
        u_rad_s=zeros,
        tau_nm=zeros,
        barbell_pos_m=np.zeros((16, 3), dtype=np.float64),
        source_frame="y_up_rh",
        coordinate_semantics="intrinsic_joints_only",
        rungs=rungs,
    )
    with pytest.raises(ContinuationContractError, match="ragged"):
        build_stage2_initial_guess(
            stage1=traj,
            policy=_valid_policy(),
            target_mesh_intervals=15,
            moment_arm_matrix_m=cast(Any, [[0.05], [0.05, 0.1]]),
            max_isometric_force_n=np.array([1000.0], dtype=np.float64),
        )


def test_tv13_mesh_intervals_have_an_upper_bound() -> None:
    """Absurd rung sizes fail closed at the policy, receipt, and bundle gates."""
    with pytest.raises(ContinuationContractError, match="mesh_intervals"):
        MeshContinuationPolicy(mesh_intervals=(15, 10**400))
    with pytest.raises(ContinuationContractError, match="mesh_intervals"):
        MeshContinuationPolicy(mesh_intervals=(15, 10_001))
    assert MeshContinuationPolicy(mesh_intervals=(15, 10_000)).mesh_intervals == (
        15,
        10_000,
    )
    with pytest.raises(ContinuationContractError, match="mesh_intervals"):
        MeshRungReceipt(10**400, True, "Optimal", 10, 1e-6, 1.0, 1.0, 1.0)


def test_tv12_handoff_module_stays_within_function_lines_budget() -> None:
    """Every function in the handoff module fits the checked-in line budget."""
    repo_root = Path(__file__).resolve().parents[3]
    config = json.loads(
        (repo_root / "scripts/config/architecture_budget.json").read_text(
            encoding="utf-8"
        )
    )
    budget = int(config["max_function_lines"])
    module = repo_root / "src/shared/python/lifting/predictive_continuation_contract.py"
    tree = ast.parse(module.read_text(encoding="utf-8"), filename=str(module))
    over_budget = [
        f"{node.name} ({node.end_lineno - node.lineno + 1} > {budget})"
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.end_lineno is not None
        and node.end_lineno - node.lineno + 1 > budget
    ]
    assert over_budget == []


@pytest.mark.parametrize(
    "bad_policy",
    [
        None,
        42,
        True,
        "policy",
        {},
        [(15, 31, 51)],
        types.SimpleNamespace(mesh_intervals=5),
    ],
    ids=("none", "int", "bool", "str", "dict", "list", "duck_missing_fields"),
)
def test_tv15_ledger_rejects_a_non_policy_as_a_typed_contract_error(
    bad_policy: object,
) -> None:
    """AC-02 must not leak AttributeError/TypeError from its public policy slot."""
    rungs = (
        MeshRungReceipt(15, True, "Optimal", 40, 1e-6, 1.0, 1.0, 1.0),
        MeshRungReceipt(51, True, "Optimal", 50, 1e-6, 1.0, 1.0, 1.0),
    )
    with pytest.raises(ContinuationContractError, match="policy"):
        validate_continuation_ledger(rungs, policy=cast(Any, bad_policy))


def test_tv15_spoofed_policy_cannot_widen_the_budget_or_convergence_gates() -> None:
    """An unvalidated stand-in policy is rejected before any of its bounds is read."""
    rungs = (
        MeshRungReceipt(15, True, "Optimal", 400, 1e-6, 12.0, 5.0, 700.0),
        MeshRungReceipt(51, True, "Optimal", 900, 1e-6, 10.0, 4.0, 300.0),
    )
    assert validate_continuation_ledger(rungs, policy=_valid_policy()) == (1300, 1000.0)

    # Same attribute names, none of the MeshContinuationPolicy bounds.
    spoof = types.SimpleNamespace(
        mesh_intervals=(15, 51, 9_999_999),
        max_total_iterations=10**9,
        max_total_wall_clock_s=1e9,
        max_constraint_violation=1e9,
        stage1_max_residual_force_n=1e9,
        stage1_max_residual_moment_nm=1e9,
    )
    # Each rung is within the #16972 construction bound (<=3000 iterations);
    # their sum (3001) still busts the honest policy budget (2500).
    absurd = (
        MeshRungReceipt(31, True, "Optimal", 1500, 0.9, 5000.0, 900.0, 10.0),
        MeshRungReceipt(51, True, "Optimal", 1501, 0.9, 5000.0, 900.0, 10.0),
    )
    with pytest.raises(ContinuationContractError, match="policy"):
        validate_continuation_ledger(absurd, policy=cast(Any, spoof))
    # The guard is a type gate, not a blanket rejection: the real policy still
    # admits a run that the spoofed bounds would have waved through.
    with pytest.raises(ContinuationBudgetExceededError):
        validate_continuation_ledger(absurd, policy=_valid_policy())


def test_tv16_subclass_that_skips_post_init_cannot_widen_the_gates() -> None:
    """`isinstance` is not proof of validation: re-establish the bounds at the gate."""

    class UnvalidatedPolicy(MeshContinuationPolicy):
        def __post_init__(self) -> None:
            """Skip the inherited bound establishment on purpose."""

    absurd = (
        MeshRungReceipt(31, True, "Optimal", 1500, 0.9, 5000.0, 900.0, 10.0),
        MeshRungReceipt(51, True, "Optimal", 1501, 0.9, 5000.0, 900.0, 10.0),
    )
    spoof = UnvalidatedPolicy(
        mesh_intervals=(15, 51),
        max_total_iterations=10**9,
        max_total_wall_clock_s=1e9,
        max_constraint_violation=1.0,
        stage1_max_residual_force_n=1e9,
        stage1_max_residual_moment_nm=1e9,
    )
    with pytest.raises(ContinuationContractError):
        validate_continuation_ledger(absurd, policy=spoof)

    # Control: a subclass that keeps the inherited bounds stays usable.
    honest = UnvalidatedPolicy(mesh_intervals=(15, 31, 51))
    rungs = (
        MeshRungReceipt(15, True, "Optimal", 40, 1e-6, 1.0, 1.0, 1.0),
        MeshRungReceipt(51, True, "Optimal", 50, 1e-6, 1.0, 1.0, 1.0),
    )
    assert validate_continuation_ledger(rungs, policy=honest) == (90, 2.0)


@pytest.mark.parametrize(
    "overrides",
    [
        {"iterations": -1000},
        {"iterations": True},
        {"residual_peak_force_n": -999.0},
        {"residual_peak_moment_nm": float("inf")},
        {"wall_clock_s": float("nan")},
        {"scaled_constraint_violation": "0.0"},
    ],
)
def test_tv17_forged_rung_subclass_cannot_pass_the_ledger_gate(
    overrides: dict[str, Any],
) -> None:
    """Gate verifiers recompute verdicts: rung bounds are re-established at the gate."""

    class UnvalidatedRung(MeshRungReceipt):
        def __post_init__(self) -> None:
            """Skip the inherited bound establishment on purpose."""

    fields: dict[str, Any] = {
        "mesh_intervals": 51,
        "converged": True,
        "solver_status": "Optimal",
        "iterations": 10,
        "scaled_constraint_violation": 0.0,
        "residual_peak_force_n": 1.0,
        "residual_peak_moment_nm": 1.0,
        "wall_clock_s": 1.0,
    }
    fields.update(overrides)
    forged = UnvalidatedRung(**fields)
    with pytest.raises(ContinuationContractError):
        validate_continuation_ledger((forged,), policy=_valid_policy())

    # Control: a subclass carrying honestly-valid values stays usable.
    honest = UnvalidatedRung(
        mesh_intervals=51,
        converged=True,
        solver_status="Optimal",
        iterations=10,
        scaled_constraint_violation=0.0,
        residual_peak_force_n=1.0,
        residual_peak_moment_nm=1.0,
        wall_clock_s=1.0,
    )
    assert validate_continuation_ledger((honest,), policy=_valid_policy()) == (10, 1.0)


def _stage1_kwargs() -> dict[str, Any]:
    rungs = (MeshRungReceipt(15, True, "Optimal", 10, 0.0, 0.0, 0.0, 1.0),)
    zeros: np.ndarray = np.zeros((16, 1), dtype=np.float64)
    return {
        "time_s": np.linspace(0.0, 1.0, 16, dtype=np.float64),
        "q_rad": zeros,
        "u_rad_s": zeros,
        "tau_nm": zeros,
        "barbell_pos_m": np.zeros((16, 3), dtype=np.float64),
        "source_frame": "y_up_rh",
        "coordinate_semantics": "intrinsic_joints_only",
        "rungs": rungs,
    }


def test_tv18_forged_stage1_subclass_cannot_pass_the_handoff_gate() -> None:
    """Stage-1 bounds are re-established at the build gate, not trusted from isinstance."""

    class UnvalidatedStage1(Stage1ConvergedTrajectory):
        def __post_init__(self) -> None:
            """Skip the inherited bound establishment on purpose."""

    forged_kwargs = _stage1_kwargs()
    # Honest construction fails closed: a y_up_rh source may not claim z_up_native.
    with pytest.raises(ContinuationContractError):
        Stage1ConvergedTrajectory(
            **{**forged_kwargs, "coordinate_semantics": "z_up_native"}
        )
    forged = UnvalidatedStage1(
        **{**forged_kwargs, "coordinate_semantics": "z_up_native"}
    )
    with pytest.raises(ContinuationContractError):
        build_stage2_initial_guess(
            stage1=forged,
            policy=_valid_policy(),
            target_mesh_intervals=15,
            moment_arm_matrix_m=np.array([[0.05]], dtype=np.float64),
            max_isometric_force_n=np.array([1000.0], dtype=np.float64),
        )

    # Control: a subclass carrying honestly-valid values stays usable.
    honest = UnvalidatedStage1(**_stage1_kwargs())
    bundle = build_stage2_initial_guess(
        stage1=honest,
        policy=_valid_policy(),
        target_mesh_intervals=15,
        moment_arm_matrix_m=np.array([[0.05]], dtype=np.float64),
        max_isometric_force_n=np.array([1000.0], dtype=np.float64),
    )
    assert verify_handoff_seal(bundle)


def test_tv19_forged_bundle_subclass_with_recomputed_seal_fails_verification() -> None:
    """verify_handoff_seal recomputes field bounds, not only the digest."""
    from src.shared.python.lifting.predictive_continuation_contract import (
        _seal_payload,
        _seal_sha256,
    )

    class UnvalidatedBundle(Stage2HandoffBundle):
        def __post_init__(self) -> None:
            """Skip the inherited bound establishment on purpose."""

    honest = _single_joint_bundle(0.5)
    kw: dict[str, Any] = {
        "mesh_intervals": honest.mesh_intervals,
        "time_s": honest.time_s,
        "q_seed_rad": honest.q_seed_rad,
        "u_seed_rad_s": honest.u_seed_rad_s,
        "excitation_seed": honest.excitation_seed,
        "activation_seed": np.full_like(honest.activation_seed, 999.0),
        "reserve_torque_seed_nm": honest.reserve_torque_seed_nm,
        "barbell_pos_z_up_m": honest.barbell_pos_z_up_m,
        "cumulative_iterations": honest.cumulative_iterations,
        "cumulative_wall_clock_s": honest.cumulative_wall_clock_s,
        "frame_id": "z_up_rh",
        "units": "SI",
        "manuscript_label": "exploratory",
    }
    forged = UnvalidatedBundle(**kw, handoff_sha256=_seal_sha256(_seal_payload(kw)))
    assert verify_handoff_seal(forged) is False

    # Control: the honest bundle from the same fields still verifies.
    kw["activation_seed"] = honest.activation_seed
    honest_forged_class = UnvalidatedBundle(
        **kw, handoff_sha256=_seal_sha256(_seal_payload(kw))
    )
    assert verify_handoff_seal(honest_forged_class) is True


def test_tv20_property_forged_records_fail_closed_typed() -> None:
    """A subclass property shadowing a slot field cannot smuggle bounds past a gate."""

    class PropertyPolicy(MeshContinuationPolicy):
        @property
        def max_total_iterations(self) -> int:
            return 2500

    policy = cast(MeshContinuationPolicy, object.__new__(PropertyPolicy))
    for name in cast(Any, MeshContinuationPolicy).__dataclass_fields__:
        if name != "max_total_iterations":
            object.__setattr__(policy, name, getattr(_valid_policy(), name))
    with pytest.raises(ContinuationContractError):
        validate_continuation_ledger(
            (MeshRungReceipt(51, True, "Optimal", 10, 0.0, 0.0, 0.0, 1.0),),
            policy=policy,
        )

    class PropertyRung(MeshRungReceipt):
        @property
        def iterations(self) -> int:
            return 10

    rung = cast(MeshRungReceipt, object.__new__(PropertyRung))
    for name in cast(Any, MeshRungReceipt).__dataclass_fields__:
        if name != "iterations":
            object.__setattr__(
                rung,
                name,
                getattr(
                    MeshRungReceipt(51, True, "Optimal", 10, 0.0, 0.0, 0.0, 1.0),
                    name,
                ),
            )
    with pytest.raises(ContinuationContractError):
        validate_continuation_ledger((rung,), policy=_valid_policy())

    # Control: a plain honest subclass (no property shadowing) stays usable.
    class HonestRung(MeshRungReceipt):
        pass

    honest_rung = HonestRung(51, True, "Optimal", 10, 0.0, 0.0, 0.0, 1.0)
    assert validate_continuation_ledger((honest_rung,), policy=_valid_policy()) == (
        10,
        1.0,
    )


def test_tv21_ledger_verdict_uses_one_snapshot_of_the_rung_sequence() -> None:
    """The ledger gate reads a rung sequence once; later flips cannot change the verdict."""
    from collections.abc import Sequence

    good = MeshRungReceipt(51, True, "Optimal", 10, 0.0, 0.0, 0.0, 1.0)
    forged = cast(MeshRungReceipt, object.__new__(MeshRungReceipt))
    for name in cast(Any, MeshRungReceipt).__dataclass_fields__:
        object.__setattr__(
            forged,
            name,
            -99999 if name == "iterations" else getattr(good, name),
        )

    class FlipSequence(Sequence[MeshRungReceipt]):
        def __init__(self) -> None:
            self._reads = 0

        def __len__(self) -> int:
            return 1

        @overload
        def __getitem__(self, index: int, /) -> MeshRungReceipt: ...

        @overload
        def __getitem__(self, index: slice, /) -> Sequence[MeshRungReceipt]: ...

        def __getitem__(
            self, index: int | slice
        ) -> MeshRungReceipt | Sequence[MeshRungReceipt]:
            if isinstance(index, slice):
                return (good,)[index]
            if index < 0 or index >= len(self):
                raise IndexError(index)
            self._reads += 1
            return good if self._reads == 1 else forged

    assert validate_continuation_ledger(FlipSequence(), policy=_valid_policy()) == (
        10,
        1.0,
    )


def test_tv22_property_forged_bundle_never_raises_in_verify() -> None:
    """verify_handoff_seal returns False (never raises) for a property-shadowed bundle."""
    honest = _single_joint_bundle(0.5)

    class PropertyBundle(Stage2HandoffBundle):
        @property
        def activation_seed(self) -> np.ndarray:
            return honest.activation_seed

    forged = cast(Stage2HandoffBundle, object.__new__(PropertyBundle))
    for name in cast(Any, Stage2HandoffBundle).__dataclass_fields__:
        if name != "activation_seed":
            object.__setattr__(forged, name, getattr(honest, name))
    assert verify_handoff_seal(forged) is False
    assert verify_handoff_seal(honest) is True


def test_tv23_flipping_property_records_cannot_change_ledger_verdict() -> None:
    """A getter that flips after validation cannot widen the budget or forge Optimal."""

    class FlipPolicy(MeshContinuationPolicy):
        _reads: int

        def __init__(self) -> None:
            object.__setattr__(self, "_reads", 0)

        @property
        def max_total_iterations(self) -> int:
            object.__setattr__(self, "_reads", int(cast(Any, self._reads)) + 1)
            return 2500 if int(cast(Any, self._reads)) == 1 else 10**9

        @max_total_iterations.setter
        def max_total_iterations(self, value: int) -> None:
            object.__setattr__(self, "_stored_iterations", value)

    policy = cast(MeshContinuationPolicy, object.__new__(FlipPolicy))
    object.__setattr__(policy, "_reads", 0)
    for name in cast(Any, MeshContinuationPolicy).__dataclass_fields__:
        if name != "max_total_iterations":
            object.__setattr__(policy, name, getattr(_valid_policy(), name))
    object.__setattr__(policy, "max_total_iterations", 2500)
    over_budget = MeshRungReceipt(51, True, "Optimal", 3000, 0.0, 0.0, 0.0, 1.0)
    with pytest.raises(ContinuationContractError):
        validate_continuation_ledger((over_budget,), policy=policy)

    class FlipRung(MeshRungReceipt):
        _reads: int

        def __init__(self) -> None:
            object.__setattr__(self, "_reads", 0)

        @property
        def solver_status(self) -> str:
            object.__setattr__(self, "_reads", int(cast(Any, self._reads)) + 1)
            return "Failed" if int(cast(Any, self._reads)) == 1 else "Optimal"

        @solver_status.setter
        def solver_status(self, value: str) -> None:
            object.__setattr__(self, "_stored_status", value)

    rung = cast(MeshRungReceipt, object.__new__(FlipRung))
    object.__setattr__(rung, "_reads", 0)
    good = MeshRungReceipt(51, True, "Optimal", 10, 0.0, 0.0, 0.0, 1.0)
    for name in cast(Any, MeshRungReceipt).__dataclass_fields__:
        if name != "solver_status":
            object.__setattr__(rung, name, getattr(good, name))
    object.__setattr__(rung, "solver_status", "Failed")
    with pytest.raises(ContinuationContractError):
        validate_continuation_ledger((rung,), policy=_valid_policy())


def test_tv24_flipping_property_bundle_cannot_forge_seal_verification() -> None:
    """verify_handoff_seal judges one snapshot, not a sequence of flipped reads."""
    honest = _single_joint_bundle(0.5)

    class FlipBundle(Stage2HandoffBundle):
        _reads: int

        def __init__(self) -> None:
            object.__setattr__(self, "_reads", 0)

        @property
        def frame_id(self) -> Literal["z_up_rh"]:
            object.__setattr__(self, "_reads", int(cast(Any, self._reads)) + 1)
            flipped = "z_up_rh" if int(cast(Any, self._reads)) == 1 else "y_up_rh"
            return cast(Literal["z_up_rh"], flipped)

        @frame_id.setter
        def frame_id(self, value: str) -> None:
            object.__setattr__(self, "_stored_frame", value)

    from src.shared.python.lifting.predictive_continuation_contract import (
        _seal_payload,
        _seal_sha256,
    )

    forged = cast(Stage2HandoffBundle, object.__new__(FlipBundle))
    object.__setattr__(forged, "_reads", 0)
    for name in cast(Any, Stage2HandoffBundle).__dataclass_fields__:
        if name != "frame_id":
            object.__setattr__(forged, name, getattr(honest, name))
    object.__setattr__(forged, "frame_id", "z_up_rh")
    forged_kw = {
        name: getattr(honest, name)
        for name in cast(Any, Stage2HandoffBundle).__dataclass_fields__
        if name != "frame_id"
    }
    forged_kw["frame_id"] = "y_up_rh"
    object.__setattr__(forged, "handoff_sha256", _seal_sha256(_seal_payload(forged_kw)))
    assert verify_handoff_seal(forged) is False
    assert verify_handoff_seal(honest) is True
