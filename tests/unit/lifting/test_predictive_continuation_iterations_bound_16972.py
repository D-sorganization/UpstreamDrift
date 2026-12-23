"""Failing-first tests for bounding iteration counts at construction (#16972)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest

from src.shared.python.lifting import predictive_continuation_contract as contract
from src.shared.python.lifting.predictive_continuation_contract import (
    MAX_ITERATIONS,
    ContinuationContractError,
    MeshContinuationPolicy,
    MeshRungReceipt,
    Stage2HandoffBundle,
    build_stage2_initial_guess,
    validate_continuation_ledger,
)

pytestmark = pytest.mark.unit


def _rung(iterations: Any) -> MeshRungReceipt:
    return MeshRungReceipt(15, True, "Optimal", iterations, 0.0, 0.0, 0.0, 1.0)


def _policy() -> MeshContinuationPolicy:
    return MeshContinuationPolicy(mesh_intervals=(15, 31, 51))


def _bundle(cumulative_iterations: int = 10) -> Stage2HandoffBundle:
    rungs = (_rung(cumulative_iterations),)
    stage1 = contract.Stage1ConvergedTrajectory(
        time_s=np.linspace(0.0, 1.0, 16, dtype=np.float64),
        q_rad=np.zeros((16, 1), dtype=np.float64),
        u_rad_s=np.zeros((16, 1), dtype=np.float64),
        tau_nm=np.zeros((16, 1), dtype=np.float64),
        barbell_pos_m=np.zeros((16, 3), dtype=np.float64),
        source_frame="y_up_rh",
        coordinate_semantics="intrinsic_joints_only",
        rungs=rungs,
    )
    return build_stage2_initial_guess(
        stage1=stage1,
        policy=_policy(),
        target_mesh_intervals=15,
        moment_arm_matrix_m=np.array([[0.05]], dtype=np.float64),
        max_isometric_force_n=np.array([1000.0], dtype=np.float64),
    )


@pytest.mark.parametrize("good", [0, 1, 3000, MAX_ITERATIONS, np.int64(3000)])
def test_receipt_iterations_at_bound_pass(good: Any) -> None:
    receipt = _rung(good)
    assert receipt.iterations == int(good)
    assert type(receipt.iterations) is int


@pytest.mark.parametrize(
    "bad",
    [
        3001,
        MAX_ITERATIONS + 1,
        10**400,
        -(10**400),
        -1,
        True,
        False,
        np.bool_(True),
        np.bool_(False),
        1.5,
        0.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        "10",
        None,
        object(),
        [10],
        {"iterations": 10},
        np.timedelta64(5),
        np.timedelta64(5, "ns"),
        np.timedelta64(5, "h"),
    ],
)
def test_receipt_iterations_out_of_contract_rejected_typed(bad: Any) -> None:
    with pytest.raises(ContinuationContractError):
        _rung(bad)


@pytest.mark.parametrize(
    "bad",
    [
        3001,
        10**400,
        -1,
        True,
        np.bool_(True),
        1.5,
        "10",
        None,
        np.timedelta64(5, "ns"),
        np.timedelta64(5, "h"),
    ],
)
def test_cumulative_iterations_over_bound_rejected_typed(bad: Any) -> None:
    bundle = _bundle()
    # Match the field name: a bare class check would also pass on "seal mismatch".
    with pytest.raises(ContinuationContractError, match="cumulative_iterations"):
        replace(bundle, cumulative_iterations=cast(Any, bad))


def test_cumulative_iterations_at_bound_passes() -> None:
    bundle = _bundle()
    object.__setattr__(bundle, "cumulative_iterations", MAX_ITERATIONS)
    object.__setattr__(
        bundle,
        "handoff_sha256",
        contract._seal_sha256(contract._seal_payload(bundle)),
    )
    resealed = replace(bundle)
    assert resealed.cumulative_iterations == MAX_ITERATIONS


@pytest.mark.parametrize("forged_iterations", [3001, 10**400, -1, True])
def test_forged_rung_recomputed_at_ledger_gate(forged_iterations: Any) -> None:
    class UnvalidatedRung(MeshRungReceipt):
        def __post_init__(self) -> None:
            """Skip the inherited bound establishment on purpose."""

    forged = UnvalidatedRung(
        mesh_intervals=51,
        converged=True,
        solver_status="Optimal",
        iterations=cast(Any, forged_iterations),
        scaled_constraint_violation=0.0,
        residual_peak_force_n=1.0,
        residual_peak_moment_nm=1.0,
        wall_clock_s=1.0,
    )
    # Match the field bound: the cumulative-budget gate raises a subclass too.
    with pytest.raises(ContinuationContractError, match=r"iterations (0\.\.3000|bool)"):
        validate_continuation_ledger((forged,), policy=_policy())


def test_huge_int_never_leaks_overflow_error() -> None:
    try:
        _rung(10**400)
    except ContinuationContractError:
        return
    except Exception as exc:  # pragma: no cover - failure path
        raise AssertionError(f"leaked {type(exc).__name__}: {exc}") from exc
    raise AssertionError("10**400 iterations were accepted")  # pragma: no cover
