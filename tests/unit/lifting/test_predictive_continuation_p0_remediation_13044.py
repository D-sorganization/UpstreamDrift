"""Failing-first P0 remediation tests for OSL-7 continuation contract (Refs #13044)."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from src.shared.python.lifting.predictive_continuation_contract import (
    ContinuationContractError,
    MeshContinuationPolicy,
    MeshRungReceipt,
    Stage1ConvergedTrajectory,
    build_stage2_initial_guess,
    convert_kinematics_y_up_to_z_up,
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
