"""Failing-first P0 remediation tests for OSL-7 continuation contract (Refs #13044)."""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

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


def _valid_rungs() -> tuple[MeshRungReceipt, ...]:
    return (
        MeshRungReceipt(15, True, "Optimal", 40, 1e-6, 1.0, 1.0, 2.0),
        MeshRungReceipt(31, True, "Optimal", 50, 1e-6, 0.5, 0.5, 3.0),
    )


def _valid_stage1(
    *, tau_scale: float = 10.0, n_joints: int = 2, **kw: Any
) -> Stage1ConvergedTrajectory:
    t = np.linspace(0.0, 1.2, 32)
    q = np.column_stack([np.sin(t) * 0.2 * (j + 1) for j in range(n_joints)])
    u = np.column_stack([np.cos(t) * 0.2 * (j + 1) for j in range(n_joints)])
    tau: np.ndarray = np.full((32, n_joints), tau_scale, dtype=np.float64)
    bar = np.column_stack([np.zeros(32), 1.0 + 0.3 * t, np.zeros(32)])
    defaults: dict[str, Any] = {
        "time_s": t,
        "q_rad": q,
        "u_rad_s": u,
        "tau_nm": tau,
        "barbell_pos_m": bar,
        "source_frame": "z_up_rh",
        "rungs": _valid_rungs(),
    }
    defaults.update(kw)
    return Stage1ConvergedTrajectory(**defaults)


def _build(s1: Stage1ConvergedTrajectory, r_m: Any, f_max: Any) -> Any:
    return build_stage2_initial_guess(
        stage1=s1,
        policy=MeshContinuationPolicy(),
        target_mesh_intervals=51,
        moment_arm_matrix_m=r_m,
        max_isometric_force_n=f_max,
    )


def test_p0_1_rejects_zero_or_rank_deficient_moment_arms_and_excess_reserves() -> None:
    s1 = _valid_stage1(tau_scale=120.0, n_joints=2)
    with pytest.raises(ContinuationContractError):
        _build(s1, np.zeros((2, 3)), np.full(3, 1500.0))
    r_rank1 = np.array([[0.05, -0.04, 0.02], [0.10, -0.08, 0.04]])
    with pytest.raises(ContinuationContractError):
        _build(s1, r_rank1, np.full(3, 1500.0))
    r_weak = np.array([[0.01, 0.0], [0.0, 0.01]])
    with pytest.raises(ContinuationContractError):
        _build(s1, r_weak, np.array([100.0, 100.0]))


@pytest.mark.parametrize("bad_fmax", [5.0001e4, 1e200, 0.0, -10.0, np.nan, np.inf])
def test_p0_1_rejects_out_of_bounds_or_nonfinite_fmax(bad_fmax: float) -> None:
    s1 = _valid_stage1(tau_scale=5.0, n_joints=2)
    r_ok = np.array([[0.05, -0.05], [0.04, 0.06]])
    with pytest.raises(ContinuationContractError):
        _build(s1, r_ok, [bad_fmax, 1000.0])


def test_p0_2_y_up_requires_explicit_semantics_and_rotates_spatial_root() -> None:
    with pytest.raises(ContinuationContractError):
        _valid_stage1(source_frame="y_up_rh")
    s1 = _valid_stage1(
        n_joints=7,
        tau_scale=0.0,
        source_frame="y_up_rh",
        coordinate_semantics="spatial_root_6dof_prefix",
    )
    q_y = np.zeros((32, 7))
    q_y[:, 0:3] = [1.0, 2.0, 3.0]
    q_y[:, 3:6] = [0.1, 0.2, 0.3]
    q_y[:, 6] = 0.75
    s1_rot = replace(s1, q_rad=q_y, u_rad_s=q_y * 0.5)
    r_m = np.zeros((7, 2))
    r_m[6, :] = [0.05, -0.05]
    bundle = _build(s1_rot, r_m, [1000.0, 1000.0])
    np.testing.assert_allclose(
        bundle.q_seed_rad[0, 0:3], [3.0, 1.0, 2.0], rtol=1e-13, atol=0.0
    )
    np.testing.assert_allclose(
        bundle.q_seed_rad[0, 3:6], [0.3, 0.1, 0.2], rtol=1e-13, atol=0.0
    )
    assert bundle.q_seed_rad[0, 6] == pytest.approx(0.75)


def test_spatial_root_requires_seven_columns() -> None:
    with pytest.raises(ContinuationContractError):
        _valid_stage1(
            source_frame="y_up_rh", coordinate_semantics="spatial_root_6dof_prefix"
        )


def test_p0_3_cyclic_containers_and_signed_zero_sha256_invariance() -> None:
    cyc: list[object] = []
    cyc.append(cyc)
    with pytest.raises(ContinuationContractError):
        convert_kinematics_y_up_to_z_up(cast(Any, cyc))

    r_ok = np.array([[0.05, -0.04], [0.03, 0.06]])
    s_pos = _valid_stage1(tau_scale=0.0)
    s_neg = replace(s_pos, tau_nm=np.full((32, 2), -0.0), q_rad=s_pos.q_rad * 1.0 - 0.0)
    b_pos = _build(s_pos, r_ok, [800.0, 800.0])
    b_neg = _build(s_neg, r_ok, [800.0, 800.0])
    assert b_pos.handoff_sha256 == b_neg.handoff_sha256
    assert verify_handoff_seal(b_pos) is True

    tampered = replace(b_pos)
    object.__setattr__(tampered, "q_seed_rad", cyc)
    assert verify_handoff_seal(tampered) is False


def test_relative_norm_scaling_bool_rejection_and_python_o_safety() -> None:
    pts = np.array([[1.0e6, -2.0e6, 3.0e6]])
    rot = convert_kinematics_y_up_to_z_up(pts)
    np.testing.assert_allclose(rot, [[3.0e6, 1.0e6, -2.0e6]], rtol=1e-13, atol=0.0)
    with pytest.raises(ContinuationContractError):
        convert_kinematics_y_up_to_z_up(np.array([1.0e160, 0.0, 0.0]))
    with pytest.raises(ContinuationContractError):
        convert_kinematics_y_up_to_z_up(cast(Any, [True, 0.0, 1.0]))

    code = (
        "import pytest\n"
        "from src.shared.python.lifting.predictive_continuation_contract import "
        "ContinuationContractError, convert_kinematics_y_up_to_z_up\n"
        "try:\n"
        "    convert_kinematics_y_up_to_z_up([True, 0.0, 0.0])\n"
        "except ContinuationContractError:\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n"
    )
    root = Path(__file__).resolve().parents[3]
    py_path = os.pathsep.join([str(root), *sys.path])
    env = {**os.environ, "PYTHONPATH": py_path}
    res = subprocess.run(
        [sys.executable, "-O", "-c", code], check=False, cwd=root, env=env
    )
    assert res.returncode == 0


_SUPPRESSION_RE = re.compile(r"#\s*type:\s*ignore")


def test_p0_4_continuation_modules_carry_no_type_ignore_suppressions() -> None:
    """Keep this PR free of suppressions, per review 6414448432's ``cast`` remedy.

    ``scripts/ci/check_suppression_ratchet.py`` only fails *bare* directives and
    only walks ``src/``, so a coded ``type: ignore[arg-type]`` in this test tree is
    invisible to CI; this guard is the only thing that keeps the reviewed rule
    from silently regressing on later commits of the same PR.
    """
    root = Path(__file__).resolve().parents[3]
    tracked = (
        Path(__file__),
        Path(__file__).with_name("test_predictive_continuation_contract_13044.py"),
        root
        / "src"
        / "shared"
        / "python"
        / "lifting"
        / "predictive_continuation_contract.py",
    )
    offenders = [
        f"{path.name}:{number}"
        for path in tracked
        for number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        )
        if _SUPPRESSION_RE.search(line)
    ]
    assert offenders == []


def test_p0_4_cast_is_used_not_suppressed_for_bad_argument_probes() -> None:
    """The two deliberate wrong-type probes still fail closed after de-suppression."""
    cyc: list[object] = []
    cyc.append(cyc)
    with pytest.raises(ContinuationContractError):
        convert_kinematics_y_up_to_z_up(cast(Any, cyc))
    with pytest.raises(ContinuationContractError):
        convert_kinematics_y_up_to_z_up(cast(Any, [True, 0.0, 1.0]))


# One discriminating case per gate: each starts from a fully passing input and
# makes exactly one thing bad, one step outside its limit, so that deleting any
# single gate turns at least one case red.


def _up(limit: float) -> float:
    return math.nextafter(limit, math.inf)


def _rung_at_limits(**bad: Any) -> MeshRungReceipt:
    """A final rung sitting exactly on every default-policy limit, then ``bad``."""
    policy = MeshContinuationPolicy()
    rung = MeshRungReceipt(
        mesh_intervals=51,
        converged=True,
        solver_status="Optimal",
        iterations=policy.max_total_iterations,
        scaled_constraint_violation=policy.max_constraint_violation,
        residual_peak_force_n=policy.stage1_max_residual_force_n,
        residual_peak_moment_nm=policy.stage1_max_residual_moment_nm,
        wall_clock_s=policy.max_total_wall_clock_s,
    )
    return replace(rung, **bad)


def test_ledger_gates_admit_a_rung_exactly_on_every_limit() -> None:
    policy = MeshContinuationPolicy()
    assert validate_continuation_ledger((_rung_at_limits(),), policy=policy) == (
        policy.max_total_iterations,
        policy.max_total_wall_clock_s,
    )


@pytest.mark.parametrize(
    ("bad", "error", "gate"),
    [
        ({"converged": False}, StageHandoffConvergenceError, "opt"),
        ({"solver_status": "Solved"}, StageHandoffConvergenceError, "opt"),
        (
            {"scaled_constraint_violation": _up(1e-4)},
            StageHandoffConvergenceError,
            "viol",
        ),
        ({"residual_peak_force_n": _up(50.0)}, StageHandoffConvergenceError, "frc"),
        ({"residual_peak_moment_nm": _up(25.0)}, StageHandoffConvergenceError, "mom"),
        ({"iterations": 2501}, ContinuationBudgetExceededError, "iter"),
        ({"wall_clock_s": _up(3600.0)}, ContinuationBudgetExceededError, "wall"),
        ({"mesh_intervals": 52}, ContinuationContractError, "rung not in pol"),
    ],
    ids=("converged", "status", "violation", "force", "moment", "iter", "wall", "mesh"),
)
def test_each_ledger_gate_refuses_its_own_single_bad_field(
    bad: dict[str, Any], error: type[ContinuationContractError], gate: str
) -> None:
    with pytest.raises(error, match=gate):
        validate_continuation_ledger(
            (_rung_at_limits(**bad),), policy=MeshContinuationPolicy()
        )


@pytest.mark.parametrize("second_mesh", [15, 31], ids=("decreasing", "repeated"))
def test_ledger_refuses_rungs_that_do_not_strictly_increase(second_mesh: int) -> None:
    first = MeshRungReceipt(31, True, "Optimal", 10, 0.0, 0.0, 0.0, 1.0)
    with pytest.raises(ContinuationContractError, match="non-inc"):
        validate_continuation_ledger(
            (first, replace(first, mesh_intervals=second_mesh)),
            policy=MeshContinuationPolicy(),
        )


def _build_spatial_root(column: int, torque_nm: float) -> Any:
    """Build with one torque column loaded; root rows carry no muscle, so it all
    lands in the reserve."""
    zeros: np.ndarray = np.zeros((16, 7), dtype=np.float64)
    tau: np.ndarray = np.zeros((16, 7), dtype=np.float64)
    tau[:, column] = torque_nm
    stage1 = _valid_stage1(
        time_s=np.linspace(0.0, 1.0, 16),
        q_rad=zeros,
        u_rad_s=zeros,
        tau_nm=tau,
        barbell_pos_m=np.zeros((16, 3)),
        coordinate_semantics="spatial_root_6dof_prefix",
        rungs=(MeshRungReceipt(15, True, "Optimal", 10, 0.0, 0.0, 0.0, 1.0),),
    )
    r_m: np.ndarray = np.zeros((7, 2), dtype=np.float64)
    r_m[6, :] = [0.05, 0.04]
    return build_stage2_initial_guess(
        stage1=stage1,
        policy=MeshContinuationPolicy(),
        target_mesh_intervals=15,
        moment_arm_matrix_m=r_m,
        max_isometric_force_n=np.array([1000.0, 1000.0]),
    )


@pytest.mark.parametrize(
    ("column", "cap"),
    [(0, 25.0), (2, 25.0), (3, 15.0), (5, 15.0)],
    ids=("force_x", "force_z", "moment_x", "moment_z"),
)
def test_each_stage2_root_reserve_cap_refuses_on_its_own(
    column: int, cap: float
) -> None:
    for sign in (1.0, -1.0):
        admitted = _build_spatial_root(column, sign * cap)
        assert np.all(admitted.reserve_torque_seed_nm[:, column] == sign * cap)
        with pytest.raises(StageHandoffConvergenceError, match="root reserve"):
            _build_spatial_root(column, sign * _up(cap))


def test_stage2_actuated_reserve_cap_refuses_on_its_own() -> None:
    # Both muscles pull positive, so at min_activation they give +0.9 N*m and the
    # reserve carries tau - 0.9 against the 15 N*m cap.
    _build_spatial_root(6, -14.0)
    with pytest.raises(StageHandoffConvergenceError, match="actuated reserve"):
        _build_spatial_root(6, -14.2)


# ``np.timedelta64`` subclasses ``np.signedinteger``, so integer/number checks
# admit it and ``int``/``float`` silently discard its unit.

_DURATION = np.timedelta64(20, "ms")


def _object_array_of_durations() -> np.ndarray:
    # ``np.full(..., dtype=object)`` would convert to ``datetime.timedelta``.
    out: np.ndarray = np.empty((2, 3), dtype=object)
    for index in np.ndindex(out.shape):
        out[index] = _DURATION
    assert isinstance(out[0, 0], np.timedelta64)
    return out


@pytest.mark.parametrize(
    "field",
    [
        "mesh_intervals",
        "iterations",
        "scaled_constraint_violation",
        "residual_peak_force_n",
        "residual_peak_moment_nm",
        "wall_clock_s",
    ],
)
def test_timedelta64_rung_scalar_is_refused_typed(field: str) -> None:
    bad: dict[str, Any] = {field: _DURATION}
    with pytest.raises(ContinuationContractError, match="timedelta64"):
        replace(_valid_rungs()[0], **bad)


@pytest.mark.parametrize(
    "field", ["max_total_iterations", "max_total_wall_clock_s", "mesh_intervals"]
)
def test_timedelta64_policy_scalar_is_refused_typed(field: str) -> None:
    value: Any = (15, _DURATION + 40) if field == "mesh_intervals" else _DURATION
    with pytest.raises(ContinuationContractError, match="timedelta64"):
        replace(MeshContinuationPolicy(), **{field: value})


@pytest.mark.parametrize(
    "vectors",
    [
        np.ones((2, 3), dtype="timedelta64[ms]"),
        _object_array_of_durations(),
        [[_DURATION, 0.0, 0.0]],
        _DURATION,
    ],
    ids=("typed_array", "object_array", "list_leaf", "scalar"),
)
def test_timedelta64_array_input_is_refused_typed(vectors: object) -> None:
    with pytest.raises(ContinuationContractError, match="timedelta64"):
        convert_kinematics_y_up_to_z_up(cast(Any, vectors))


# Wrong-typed string fields must fail closed typed, never raise raw
# ``ValueError`` from an ndarray truth-value or accept a non-str.
_BAD_STRINGS: list[Any] = [
    np.array(["y_up_rh", "z_up_rh"]),
    np.array("y_up_rh"),
    True,
    1,
    1.5,
    b"y_up_rh",
    ["y_up_rh"],
]


@pytest.mark.parametrize("bad", _BAD_STRINGS)
def test_wrong_typed_source_frame_is_refused_typed(bad: Any) -> None:
    with pytest.raises(ContinuationContractError, match="bad source_frame"):
        _valid_stage1(source_frame=bad)
    with pytest.raises(ContinuationContractError, match="bad source_frame"):
        convert_kinematics_y_up_to_z_up(np.zeros((1, 3)), source_frame=bad)


@pytest.mark.parametrize("bad", _BAD_STRINGS)
def test_wrong_typed_coordinate_semantics_is_refused_typed(bad: Any) -> None:
    with pytest.raises(ContinuationContractError):
        _valid_stage1(coordinate_semantics=bad)


@pytest.mark.parametrize("field", ["frame_id", "units", "manuscript_label"])
def test_wrong_typed_bundle_meta_is_refused_typed(field: str) -> None:
    bundle = _build(
        _valid_stage1(tau_scale=5.0),
        np.array([[0.05, -0.05], [0.04, 0.06]]),
        np.array([1000.0, 1000.0]),
    )
    with pytest.raises(ContinuationContractError):
        replace(bundle, **{field: np.array(["z_up_rh", "SI"])})


def test_masked_array_input_is_refused_typed_not_silently_unmasked() -> None:
    masked = np.ma.array([[1.0, 2.0, 3.0]], mask=[[True, False, False]])
    with pytest.raises(ContinuationContractError, match="masked"):
        convert_kinematics_y_up_to_z_up(cast(Any, masked))
    with pytest.raises(ContinuationContractError, match="masked"):
        _valid_stage1(q_rad=np.ma.array(np.zeros((32, 2)), mask=False))
    with pytest.raises(ContinuationContractError, match="masked"):
        _valid_stage1(tau_nm=np.ma.masked_array(np.zeros((32, 2)), mask=False))


# Second exact-head review round (ceded59c3e): one single-bad-field case per
# remaining gate, each starting from a passing input so deleting that gate
# alone turns the case red. Reserve-masked gates use zero/small torque and
# gains small enough that the Stage-2 reserve caps cannot fire instead.


def _rungs(*meshes: int) -> tuple[MeshRungReceipt, ...]:
    return tuple(
        MeshRungReceipt(m, True, "Optimal", 10, 0.0, 0.0, 0.0, 1.0) for m in meshes
    )


def _coherent_stage1(
    n_samples: int, meshes: tuple[int, ...], *, n_joints: int = 2, **kw: Any
) -> Stage1ConvergedTrajectory:
    t = np.linspace(0.0, 1.2, n_samples)
    zeros = np.zeros((n_samples, n_joints), dtype=np.float64)
    defaults: dict[str, Any] = {
        "time_s": t,
        "q_rad": zeros.copy(),
        "u_rad_s": zeros.copy(),
        "tau_nm": np.full((n_samples, n_joints), 5.0),
        "barbell_pos_m": np.zeros((n_samples, 3)),
        "source_frame": "z_up_rh",
        "rungs": _rungs(*meshes),
    }
    defaults.update(kw)
    return Stage1ConvergedTrajectory(**defaults)


def test_stage1_refuses_sample_count_that_disagrees_with_final_rung() -> None:
    _coherent_stage1(32, (15, 31))  # positive control: 32 samples for 31 intervals
    with pytest.raises(ContinuationContractError, match=r"time_s != N1\+1"):
        _coherent_stage1(40, (15, 31))


def test_stage1_refuses_non_strictly_increasing_time() -> None:
    t = np.linspace(0.0, 1.2, 32)
    t[0], t[1] = t[1], t[0]
    with pytest.raises(ContinuationContractError, match="bad time_s"):
        _coherent_stage1(32, (15, 31), time_s=t)


@pytest.mark.parametrize(
    ("field", "bad_shape"),
    [
        ("tau_nm", (32, 1)),
        ("tau_nm", (32, 3)),
        ("u_rad_s", (32, 1)),
        ("u_rad_s", (32, 3)),
    ],
)
def test_stage1_refuses_tau_or_u_column_count_mismatch(
    field: str, bad_shape: tuple[int, int]
) -> None:
    with pytest.raises(ContinuationContractError, match=f"{field} shape"):
        _coherent_stage1(32, (15, 31), **{field: np.zeros(bad_shape)})


def test_stage1_refuses_bool_dtype_q_rad() -> None:
    with pytest.raises(ContinuationContractError, match="bool dtype"):
        _coherent_stage1(32, (15, 31), q_rad=np.zeros((32, 2), dtype=bool))


def _build_target(
    s1: Stage1ConvergedTrajectory, target: int, r_m: Any, f_max: Any
) -> Any:
    return build_stage2_initial_guess(
        stage1=s1,
        policy=MeshContinuationPolicy(),
        target_mesh_intervals=target,
        moment_arm_matrix_m=r_m,
        max_isometric_force_n=f_max,
    )


_R_OK = np.array([[0.05, -0.05], [0.04, 0.06]])
_F_OK = np.array([1000.0, 1000.0])


@pytest.mark.parametrize(
    ("meshes", "n_samples", "target"),
    [
        ((15, 31), 32, 40),  # not in policy schedule
        ((15, 31), 32, 17),  # not in policy schedule and coarser than Stage-1
        ((15, 31, 51), 52, 31),  # in policy but coarser than the final 51 rung
    ],
)
def test_build_refuses_target_not_in_policy_or_coarser_than_stage1(
    meshes: tuple[int, ...], n_samples: int, target: int
) -> None:
    s1 = _coherent_stage1(n_samples, meshes)
    with pytest.raises(ContinuationContractError, match="tn"):
        _build_target(s1, target, _R_OK, _F_OK)


def test_build_refuses_moment_arm_over_one_metre_without_reserve_mask() -> None:
    s1 = _coherent_stage1(32, (15, 31), tau_nm=np.zeros((32, 2)))
    r_m = np.array([[2.0, -0.05], [0.04, 0.06]])
    with pytest.raises(
        ContinuationContractError, match="moment_arm_matrix_m exceeds 1 m"
    ):
        _build_target(s1, 51, r_m, np.array([100.0, 100.0]))


def test_build_refuses_rank_deficient_arms_when_torque_in_row_space() -> None:
    tau = np.column_stack([np.full(32, 10.0), np.full(32, 20.0)])
    s1 = _coherent_stage1(32, (15, 31), tau_nm=tau)
    r_rank1 = np.array([[0.05, -0.04], [0.10, -0.08]])
    with pytest.raises(ContinuationContractError, match="rank-deficient"):
        _build_target(s1, 51, r_rank1, np.array([1500.0, 1500.0]))


@pytest.mark.parametrize("bad_fmax", [_up(5.0e4), 1.0e6])
def test_build_refuses_fmax_over_ceiling_without_reserve_mask(bad_fmax: float) -> None:
    s1 = _coherent_stage1(32, (15, 31), tau_nm=np.zeros((32, 2)))
    r_tiny = np.array([[0.001, 0.0], [0.0, 0.001]])
    with pytest.raises(
        ContinuationContractError, match="max_isometric_force_n outside"
    ):
        _build_target(s1, 51, r_tiny, np.array([bad_fmax, bad_fmax]))


def test_build_refuses_nonzero_spatial_root_muscle_rows() -> None:
    s1 = _coherent_stage1(
        16,
        (15,),
        n_joints=7,
        tau_nm=np.zeros((16, 7)),
        coordinate_semantics="spatial_root_6dof_prefix",
    )
    r_m = np.zeros((7, 2))
    r_m[0, 0] = 0.05
    r_m[6, :] = [0.05, 0.04]
    with pytest.raises(ContinuationContractError, match="must be zero"):
        _build_target(s1, 15, r_m, _F_OK)


@pytest.mark.parametrize(
    ("bad", "gate"),
    [
        ({"max_total_iterations": 3001}, "max_total_iterations"),
        ({"max_total_iterations": 0}, "max_total_iterations"),
        ({"max_total_wall_clock_s": _up(3600.0)}, "max_total_wall_clock_s"),
        ({"max_constraint_violation": _up(1e-4)}, "max_constraint_violation"),
        ({"stage1_max_residual_force_n": _up(100.0)}, "stage1_max_residual_force_n"),
        ({"stage2_max_residual_force_n": _up(100.0)}, "stage2_max_residual_force_n"),
        ({"stage1_max_residual_moment_nm": _up(50.0)}, "stage1_max_residual_moment_nm"),
        ({"stage2_max_residual_moment_nm": _up(50.0)}, "stage2_max_residual_moment_nm"),
        ({"min_activation": 0.009}, "min_activation"),
        ({"min_activation": _up(0.05)}, "min_activation"),
    ],
)
def test_policy_refuses_each_over_ceiling_value(bad: dict[str, Any], gate: str) -> None:
    with pytest.raises(ContinuationContractError, match=gate):
        replace(MeshContinuationPolicy(), **bad)


def test_policy_admits_values_exactly_on_ceilings() -> None:
    policy = MeshContinuationPolicy(
        mesh_intervals=(15, 51),
        max_total_iterations=3000,
        max_total_wall_clock_s=3600.0,
        max_constraint_violation=1e-4,
        stage1_max_residual_force_n=100.0,
        stage2_max_residual_force_n=100.0,
        stage1_max_residual_moment_nm=50.0,
        stage2_max_residual_moment_nm=50.0,
        min_activation=0.05,
    )
    assert policy.max_total_iterations == 3000
    assert policy.min_activation == 0.05


@pytest.mark.parametrize(
    "bad",
    [
        {"stage1_max_residual_force_n": 50.0, "stage2_max_residual_force_n": 99.0},
        {"stage1_max_residual_moment_nm": 25.0, "stage2_max_residual_moment_nm": 40.0},
    ],
)
def test_policy_refuses_stage2_cap_looser_than_stage1(bad: dict[str, Any]) -> None:
    with pytest.raises(ContinuationContractError, match="residual caps"):
        replace(MeshContinuationPolicy(), **bad)


@pytest.mark.parametrize("bad", ["False", "True", 1, 0, 1.5, None, float("nan")])
def test_rung_refuses_non_bool_converged(bad: Any) -> None:
    with pytest.raises(ContinuationContractError, match="converged bool"):
        MeshRungReceipt(15, bad, "Optimal", 10, 0.0, 0.0, 0.0, 1.0)


@pytest.mark.parametrize("bad", ["x_up", "Y_UP_RH", "", "z-up", "y_up"])
def test_stage1_and_converter_refuse_wrong_frame_strings(bad: str) -> None:
    with pytest.raises(ContinuationContractError, match="bad source_frame"):
        _valid_stage1(source_frame=bad)
    with pytest.raises(ContinuationContractError, match="bad source_frame"):
        convert_kinematics_y_up_to_z_up(np.zeros((1, 3)), source_frame=bad)


@pytest.mark.parametrize("bad", ["bogus", "spatial_root", "z_up", ""])
def test_stage1_refuses_wrong_coordinate_semantics_string(bad: str) -> None:
    with pytest.raises(ContinuationContractError, match="bad coordinate_semantics"):
        _valid_stage1(coordinate_semantics=bad)


def test_ledger_refuses_empty_rungs_typed() -> None:
    with pytest.raises(StageHandoffConvergenceError, match="empty"):
        validate_continuation_ledger((), policy=MeshContinuationPolicy())


def _honest_bundle_kwargs() -> tuple[dict[str, Any], Any]:
    honest = _build(_valid_stage1(tau_scale=5.0), _R_OK, _F_OK)
    kw: dict[str, Any] = {
        "mesh_intervals": honest.mesh_intervals,
        "time_s": honest.time_s,
        "q_seed_rad": honest.q_seed_rad,
        "u_seed_rad_s": honest.u_seed_rad_s,
        "excitation_seed": honest.excitation_seed,
        "activation_seed": honest.activation_seed,
        "reserve_torque_seed_nm": honest.reserve_torque_seed_nm,
        "barbell_pos_z_up_m": honest.barbell_pos_z_up_m,
        "cumulative_iterations": honest.cumulative_iterations,
        "cumulative_wall_clock_s": honest.cumulative_wall_clock_s,
        "frame_id": "z_up_rh",
        "units": "SI",
        "manuscript_label": "exploratory",
    }
    return kw, honest


def _resealed(**bad: Any) -> Stage2HandoffBundle:
    from src.shared.python.lifting.predictive_continuation_contract import (
        _seal_payload,
        _seal_sha256,
    )

    kw, _honest = _honest_bundle_kwargs()
    kw.update(bad)
    return Stage2HandoffBundle(**kw, handoff_sha256=_seal_sha256(_seal_payload(kw)))


def test_forged_resealed_bundle_refuses_out_of_bounds_excitation() -> None:
    excitation = np.array(_honest_bundle_kwargs()[1].excitation_seed, copy=True)
    excitation[0, 0] = 5.0
    with pytest.raises(ContinuationContractError, match="excitation_seed bounds"):
        _resealed(excitation_seed=excitation)
    assert verify_handoff_seal(_resealed()) is True


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("frame_id", "y_up_rh"),
        ("frame_id", "validated"),
        ("units", "imperial"),
        ("manuscript_label", "validated"),
    ],
)
def test_forged_resealed_bundle_refuses_broken_exploratory_lock(
    field: str, bad_value: str
) -> None:
    with pytest.raises(ContinuationContractError, match="exploratory lock"):
        _resealed(**{field: bad_value})


@pytest.mark.parametrize("field", ["stage2_objective", "tracked_comparison_rmse_rad"])
def test_bundle_refuses_set_comparison_fields(field: str) -> None:
    _kw, honest = _honest_bundle_kwargs()
    with pytest.raises(ContinuationContractError, match="exploratory lock"):
        replace(honest, **{field: 1.0})


# Third exact-head review round (00e8b8746c): one single-bad-field case per
# remaining blocking-table row. Each starts from a passing input and breaks
# exactly one field, so deleting the named guard turns the case red.


def test_rung_refuses_negative_wall_clock_s() -> None:
    with pytest.raises(ContinuationContractError, match="wall_clock_s below min"):
        MeshRungReceipt(15, True, "Optimal", 10, 0.0, 0.0, 0.0, -3000.0)


@pytest.mark.parametrize(
    ("field", "value"),
    [("iterations", 10.9), ("mesh_intervals", 15.9)],
    ids=("rung_iterations", "rung_mesh_intervals"),
)
def test_rung_refuses_fractional_integer_fields(field: str, value: Any) -> None:
    with pytest.raises(ContinuationContractError, match=f"{field} not int"):
        replace(_valid_rungs()[0], **{field: value})


def test_policy_refuses_fractional_mesh_intervals() -> None:
    with pytest.raises(ContinuationContractError, match="mesh_intervals not int"):
        MeshContinuationPolicy(mesh_intervals=cast(Any, (15.9, 51)))


def test_build_refuses_fractional_target_mesh_intervals() -> None:
    s1 = _coherent_stage1(32, (15, 31), tau_nm=np.zeros((32, 2)))
    with pytest.raises(
        ContinuationContractError, match="target_mesh_intervals not int"
    ):
        _build_target(s1, cast(Any, 51.5), _R_OK, _F_OK)


def test_stage1_refuses_nan_q_rad_and_inf_tau_nm() -> None:
    q_nan = np.zeros((32, 2))
    q_nan[0, 0] = np.nan
    with pytest.raises(ContinuationContractError, match="q_rad not finite"):
        _coherent_stage1(32, (15, 31), q_rad=q_nan)
    tau_inf = np.full((32, 2), 5.0)
    tau_inf[0, 0] = np.inf
    with pytest.raises(ContinuationContractError, match="tau_nm not finite"):
        _coherent_stage1(32, (15, 31), tau_nm=tau_inf)


def test_forged_resealed_bundle_refuses_negative_excitation_seed() -> None:
    excitation = np.array(_honest_bundle_kwargs()[1].excitation_seed, copy=True)
    excitation[0, 0] = -0.5
    with pytest.raises(ContinuationContractError, match="excitation_seed bounds"):
        _resealed(excitation_seed=excitation)


def test_forged_resealed_bundle_refuses_negative_activation_seed() -> None:
    activation = np.array(_honest_bundle_kwargs()[1].activation_seed, copy=True)
    activation[0, 0] = -0.5
    with pytest.raises(ContinuationContractError, match="act"):
        _resealed(activation_seed=activation)


@pytest.mark.parametrize("row", [3, 4, 5], ids=("row3", "row4", "row5"))
def test_build_refuses_nonzero_spatial_root_moment_rows(row: int) -> None:
    s1 = _coherent_stage1(
        16,
        (15,),
        n_joints=7,
        tau_nm=np.zeros((16, 7)),
        coordinate_semantics="spatial_root_6dof_prefix",
    )
    r_m = np.zeros((7, 2))
    r_m[row, 0] = 0.05
    r_m[6, :] = [0.05, 0.04]
    with pytest.raises(ContinuationContractError, match="must be zero"):
        _build_target(s1, 15, r_m, _F_OK)


def test_forged_resealed_bundle_refuses_swapped_time() -> None:
    swapped = np.array(_honest_bundle_kwargs()[1].time_s, copy=True)[::-1].copy()
    with pytest.raises(ContinuationContractError, match="bad time_s"):
        _resealed(time_s=swapped)


def test_forged_resealed_bundle_refuses_three_row_seeds() -> None:
    three_rows = np.array(_honest_bundle_kwargs()[1].q_seed_rad, copy=True)[:3]
    with pytest.raises(ContinuationContractError, match="bad q_seed_rad"):
        _resealed(q_seed_rad=three_rows)


def test_forged_resealed_bundle_refuses_mesh_intervals_one() -> None:
    with pytest.raises(ContinuationContractError, match="mesh_intervals >= 15"):
        _resealed(mesh_intervals=1)


def test_forged_resealed_bundle_refuses_mesh_intervals_over_max() -> None:
    with pytest.raises(ContinuationContractError, match="mesh_intervals above max"):
        _resealed(mesh_intervals=10001)


def test_forged_resealed_bundle_refuses_zero_joints() -> None:
    honest = _honest_bundle_kwargs()[1]
    empty_q = np.zeros((honest.mesh_intervals + 1, 0), dtype=np.float64)
    with pytest.raises(ContinuationContractError, match="bad q_seed_rad"):
        _resealed(q_seed_rad=empty_q)


def test_forged_resealed_bundle_refuses_zero_muscles() -> None:
    honest = _honest_bundle_kwargs()[1]
    empty_seeds = np.zeros((honest.mesh_intervals + 1, 0), dtype=np.float64)
    with pytest.raises(ContinuationContractError, match="act"):
        _resealed(excitation_seed=empty_seeds, activation_seed=empty_seeds)


def test_converter_norm_check_is_fully_relative_at_small_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # #17212: a scaled rotation errs by ~1e-9 relative. At 1e-9 vector scale
    # the absolute diff is ~1e-18, so only a purely relative tolerance
    # (1e-13 * orig_norm) rejects it; the old max(1, norm) floor admits it.
    from src.shared.python.lifting import predictive_continuation_contract as mod

    monkeypatch.setattr(
        mod, "ISB_Y_UP_TO_Z_UP_SO3", mod.ISB_Y_UP_TO_Z_UP_SO3 * (1.0 + 1e-9)
    )
    with pytest.raises(ContinuationContractError, match="norm preservation"):
        convert_kinematics_y_up_to_z_up(np.array([[1.0e-9, 0.0, 0.0]]))


def test_forged_resealed_bundle_refuses_negative_cumulative_iterations() -> None:
    with pytest.raises(ContinuationContractError, match="cumulative_iterations >= 0"):
        _resealed(cumulative_iterations=-5)


def test_forged_resealed_bundle_refuses_negative_cumulative_wall_clock_s() -> None:
    with pytest.raises(
        ContinuationContractError, match="cumulative_wall_clock_s below min"
    ):
        _resealed(cumulative_wall_clock_s=-5.0)


def test_resealed_bundle_cumulative_wall_clock_has_no_upper_bound() -> None:
    # Review 00e8b8746c non-mutation point: no upper limit is checked on the
    # bundle slot (the policy budget is enforced at the ledger gate), so a
    # re-sealed 1e9 currently verifies. Pin that behaviour explicitly.
    bundle = _resealed(cumulative_wall_clock_s=1.0e9)
    assert bundle.cumulative_wall_clock_s == 1.0e9
    assert verify_handoff_seal(bundle) is True


@pytest.mark.parametrize(
    "field",
    [
        "max_total_wall_clock_s",
        "max_constraint_violation",
        "stage1_max_residual_force_n",
        "stage2_max_residual_force_n",
        "stage1_max_residual_moment_nm",
        "stage2_max_residual_moment_nm",
    ],
)
def test_policy_refuses_negative_lower_bounds(field: str) -> None:
    with pytest.raises(ContinuationContractError, match=f"{field} below min"):
        replace(MeshContinuationPolicy(), **{field: -1.0})


@pytest.mark.parametrize(
    "field",
    [
        "scaled_constraint_violation",
        "residual_peak_force_n",
        "residual_peak_moment_nm",
    ],
)
def test_rung_refuses_negative_lower_bounds(field: str) -> None:
    with pytest.raises(ContinuationContractError, match=f"{field} below min"):
        replace(_valid_rungs()[0], **{field: -1.0})


@pytest.mark.parametrize("bad_status", ["", "   ", 5], ids=("blank", "spaces", "int"))
def test_rung_refuses_blank_or_non_string_solver_status(bad_status: Any) -> None:
    with pytest.raises(ContinuationContractError, match="bad solver_status"):
        MeshRungReceipt(15, True, bad_status, 10, 0.0, 0.0, 0.0, 1.0)


def test_rung_refuses_mesh_intervals_one() -> None:
    with pytest.raises(ContinuationContractError, match="mesh_intervals >= 15"):
        MeshRungReceipt(1, True, "Optimal", 10, 0.0, 0.0, 0.0, 1.0)


def test_policy_refuses_single_rung_schedule() -> None:
    with pytest.raises(ContinuationContractError, match="bad schedule"):
        MeshContinuationPolicy(mesh_intervals=(51,))


def test_stage1_refuses_q_rad_with_zero_columns() -> None:
    with pytest.raises(ContinuationContractError, match="bad q_rad"):
        _coherent_stage1(32, (15, 31), q_rad=np.zeros((32, 0)))


def test_converter_refuses_string_array() -> None:
    with pytest.raises(ContinuationContractError, match="vectors: real"):
        convert_kinematics_y_up_to_z_up(np.array([["1.0", "2.0", "3.0"]]))


def test_converter_refuses_complex_array() -> None:
    with pytest.raises(ContinuationContractError, match="vectors: real"):
        convert_kinematics_y_up_to_z_up(np.array([[1.0 + 0.0j, 0.0, 0.0]]))


def test_converter_refuses_fraction_object_array() -> None:
    arr: np.ndarray = np.empty((1, 3), dtype=object)
    arr[0, 0] = Fraction(1, 2)
    arr[0, 1] = 0.0
    arr[0, 2] = 0.0
    with pytest.raises(
        ContinuationContractError, match="vectors: non-real scalar rejected"
    ):
        convert_kinematics_y_up_to_z_up(cast(Any, arr))


def test_converter_refuses_3d_shape() -> None:
    with pytest.raises(ContinuationContractError, match=r"\] shape$"):
        convert_kinematics_y_up_to_z_up(np.zeros((1, 1, 3)))


def test_converter_refuses_wrong_last_axis_with_z_up_rh() -> None:
    with pytest.raises(ContinuationContractError, match=r"\] shape$"):
        convert_kinematics_y_up_to_z_up(np.zeros((2, 4)), source_frame="z_up_rh")


def test_converter_refuses_magnitude_over_bound() -> None:
    with pytest.raises(ContinuationContractError, match="magnitude"):
        convert_kinematics_y_up_to_z_up(np.array([[1.0e151, 0.0, 0.0]]))
