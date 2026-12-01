"""TDD tests for PR-A1 (#16082): closed-loop grip projection & velocity/accel null-space."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from src.config.parity_tolerances_loader import (  # noqa: E402
    ParityToleranceError,
    registered_maximum,
)
from src.engines.physics_engines.mujoco.python.full_body_mjcf import (  # noqa: E402
    export_full_body_mjcf,
)
from src.shared.python.loop_nullspace import grip_projection as gp  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
BUNDLE_PATH = (
    Path(__file__).resolve().parents[4]
    / "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)
# grip_flexible_shaft.loop_closure_mm expressed in metres.
REGISTERED_CLOSURE_BUDGET_M = 1.0e-3


@pytest.fixture(scope="module")
def driver_bundle() -> dict[str, Any]:
    """Load driver_v2_bundle.npz and compile its MuJoCo model."""
    data = np.load(BUNDLE_PATH, allow_pickle=True)
    xml, _ = export_full_body_mjcf(bytes(data["spec"]))
    m = mujoco.MjModel.from_xml_string(xml)
    co = tuple(json.loads(str(data["manifest"]))["coordinate_order"])
    qidx = np.array([m.joint(n).qposadr[0] for n in co], dtype=np.int32)
    return {
        "m": m,
        "d": mujoco.MjData(m),
        "coord_order": co,
        "qidx": qidx,
        "q0": np.asarray(data["q0"], dtype=float),
        "ref_q": np.asarray(data["reference_q"], dtype=float),
        "t": np.asarray(data["target_time_s"], dtype=float),
    }


def _to_mj_qpos(m: Any, qidx: np.ndarray, qb: np.ndarray) -> np.ndarray:
    qpos = np.zeros(m.nq, dtype=np.float64)
    qpos[qidx] = qb
    return qpos


def _detached_address(driver_bundle: dict[str, Any]) -> np.ndarray:
    """Address pose with the right arm dragged away from its native closure."""
    m = driver_bundle["m"]
    q_det = _to_mj_qpos(m, driver_bundle["qidx"], driver_bundle["q0"])
    for dof, delta in (
        ("RSInputX", 0.15),
        ("RSInputY", -0.12),
        ("REInput", 0.22),
        ("RWInputX", -0.18),
    ):
        q_det[m.joint(dof).qposadr[0]] += delta
    return q_det


def test_interface_freeze_constants_and_dtos() -> None:
    """Verify Interface Freeze constants and frozen DbC DTO invariants."""
    assert pytest.approx(1.0 / 60.0) == gp.MAX_PLAYBACK_DT_S
    assert gp.DEFAULT_POS_TOL_M == 1e-3
    assert 0.0 < gp.DEFAULT_ORI_TOL_RAD <= 0.02
    assert 0.0 < gp.DEFAULT_VEL_TOL_MPS <= 1e-4
    assert 0.0 < gp.DEFAULT_ACC_TOL_MPS2 <= 1e-4
    assert 0.0 < gp.DEFAULT_PROJ_TOL <= 1e-8
    res = gp.GripClosureResidual(np.array([1e-4, 0.0, 0.0]), np.zeros(3), 1e-4, 0.0)
    with pytest.raises(AttributeError):
        res.pos_error_m = 0.0  # type: ignore[misc]
    with pytest.raises(ValueError):
        gp.GripClosureResidual(np.array([np.nan, 0.0, 0.0]), np.zeros(3), 0.0, 0.0)
    with pytest.raises(ValueError):
        gp.ProjectedSwingPose(np.array([0.0, np.inf]), res, 1, True, ("REInput",))


def test_address_detached_right_wrist_closed_by_projection(
    driver_bundle: dict[str, Any],
) -> None:
    """Detached right wrist at address (native_closure_a vs native_closure_b) closes."""
    m, d = driver_bundle["m"], driver_bundle["d"]
    q_det = _detached_address(driver_bundle)
    before = gp.measure_grip_closure_residual(m, d, q_det)
    assert before.pos_error_m > 0.05 and before.ori_error_rad > 0.10
    proj = gp.project_grip_pose(m, d, q_det, active_dof_names=gp.DEFAULT_RIGHT_ARM_DOFS)
    assert proj.converged and proj.residual.pos_error_m <= gp.DEFAULT_POS_TOL_M
    assert proj.residual.ori_error_rad <= gp.DEFAULT_ORI_TOL_RAD
    non_r = [
        m.joint(n).qposadr[0]
        for n in driver_bundle["coord_order"]
        if n not in set(gp.DEFAULT_RIGHT_ARM_DOFS)
    ]
    np.testing.assert_allclose(proj.qpos[non_r], q_det[non_r], atol=1e-14)


def test_naive_linear_interpolation_reopens_gap_whereas_60fps_projection_closes(
    driver_bundle: dict[str, Any],
) -> None:
    """Naive qpos linear interpolation re-opens wrist gap; 60fps projection closes it."""
    m, d, qidx = driver_bundle["m"], driver_bundle["d"], driver_bundle["qidx"]
    ref_q, times_s = driver_bundle["ref_q"], driver_bundle["t"]
    kidx = np.asarray(list(range(0, len(times_s), 150)), dtype=np.intp)
    key_q = np.array([_to_mj_qpos(m, qidx, ref_q[i]) for i in kidx])

    naive = [
        gp.measure_grip_closure_residual(m, d, 0.5 * (key_q[k] + key_q[k + 1]))
        for k in range(len(key_q) - 1)
    ]
    assert (
        max(r.pos_error_m for r in naive) > 0.02
        and max(r.ori_error_rad for r in naive) > 0.05
    )

    traj = gp.project_trajectory_60fps(m, d, times_s[kidx], key_q)
    assert isinstance(traj, gp.ProjectedSwingTrajectory)
    assert traj.dt_s <= gp.MAX_PLAYBACK_DT_S + 1e-12 and traj.fps >= 60.0 - 1e-9
    assert traj.all_converged
    assert (
        traj.max_pos_error_m <= gp.DEFAULT_POS_TOL_M
        and traj.max_ori_error_rad <= gp.DEFAULT_ORI_TOL_RAD
    )


def test_velocity_and_acceleration_nullspace_projectors(
    driver_bundle: dict[str, Any],
) -> None:
    """Verify J_c N == 0, N^2 == N, ||J_c v|| <= tol, ||J_c a + J_dot_c v|| <= tol."""
    m, d, qidx = driver_bundle["m"], driver_bundle["d"], driver_bundle["qidx"]
    assert gp.project_grip_pose(
        m, d, _to_mj_qpos(m, qidx, driver_bundle["q0"])
    ).converged
    J_c, J_dot_c = gp.compute_closure_jacobian(m, d)
    N = gp.compute_velocity_projector(J_c)
    assert np.linalg.norm(J_c @ N) <= gp.DEFAULT_PROJ_TOL
    assert np.linalg.norm(N @ N - N) <= gp.DEFAULT_PROJ_TOL
    rng = np.random.default_rng(16082)
    v_p = gp.project_velocity_closure(J_c, rng.normal(0.0, 1.0, size=(int(m.nv),)))
    assert np.linalg.norm(J_c @ v_p) <= gp.DEFAULT_VEL_TOL_MPS
    a_p = gp.project_acceleration_closure(
        J_c, J_dot_c, v_p, rng.normal(0.0, 5.0, size=(int(m.nv),))
    )
    assert np.linalg.norm(J_c @ a_p + J_dot_c @ v_p) <= gp.DEFAULT_ACC_TOL_MPS2


def test_full_swing_perturbed_frames_close_cleanly(
    driver_bundle: dict[str, Any],
) -> None:
    """Perturbed right-arm DOFs across the full swing close cleanly."""
    m, d = driver_bundle["m"], driver_bundle["d"]
    qidx, rq = driver_bundle["qidx"], driver_bundle["ref_q"]
    deltas = {"RSInputX": 0.10, "REInput": 0.15, "RWInputY": -0.10}
    adrs = {m.joint(n).qposadr[0]: v for n, v in deltas.items()}
    bp, bo, ap, ao = 0.0, 0.0, 0.0, 0.0
    for idx in np.linspace(0, len(rq) - 1, 25, dtype=int):
        qp = _to_mj_qpos(m, qidx, rq[idx])
        for adr, dv in adrs.items():
            qp[adr] += dv
        b = gp.measure_grip_closure_residual(m, d, qp)
        p = gp.project_grip_pose(m, d, qp)
        assert p.converged
        bp, bo = max(bp, b.pos_error_m), max(bo, b.ori_error_rad)
        ap, ao = max(ap, p.residual.pos_error_m), max(ao, p.residual.ori_error_rad)
    assert bp > 0.04 and bo > 0.10
    assert ap <= gp.DEFAULT_POS_TOL_M and ao <= gp.DEFAULT_ORI_TOL_RAD


# --- FIX-NEEDED remediation ------------------------------------------------


def test_projection_is_independent_of_mj_data_warm_state(
    driver_bundle: dict[str, Any],
) -> None:
    """B1: projecting from a virgin MjData must reach the same grip.

    ``mj_jacSite`` needs the ``mj_comPos`` stage; with ``mj_kinematics`` alone the
    solver iterated on an all-zero Jacobian and returned the input untouched.
    """
    m = driver_bundle["m"]
    q_det = _detached_address(driver_bundle)

    warmed = mujoco.MjData(m)
    gp.measure_grip_closure_residual(m, warmed, q_det)
    cold = mujoco.MjData(m)

    res_warm = gp.project_grip_pose(m, warmed, q_det)
    res_cold = gp.project_grip_pose(m, cold, q_det)

    assert res_cold.converged and res_cold.iterations < 50
    assert res_cold.residual.pos_error_m <= gp.DEFAULT_POS_TOL_M
    assert res_cold.residual.ori_error_rad <= gp.DEFAULT_ORI_TOL_RAD
    np.testing.assert_allclose(res_cold.qpos, res_warm.qpos, atol=1e-12)
    assert float(np.max(np.abs(res_cold.qpos - q_det))) > 1e-3


def test_cold_trajectory_projects_its_first_substep(
    driver_bundle: dict[str, Any],
) -> None:
    """B1: the 60 fps path may not lean on a buffer a previous call warmed."""
    m = driver_bundle["m"]
    key_q = np.array(
        [
            _detached_address(driver_bundle),
            _to_mj_qpos(m, driver_bundle["qidx"], driver_bundle["q0"]),
        ]
    )
    traj = gp.project_trajectory_60fps(
        m, mujoco.MjData(m), np.array([0.0, 0.05]), key_q
    )
    assert traj.all_converged
    assert traj.max_pos_error_m <= gp.DEFAULT_POS_TOL_M


def test_degenerate_closure_jacobian_fails_closed(
    driver_bundle: dict[str, Any],
) -> None:
    """B2: a zero or rank-deficient J_c is a broken constraint, not a satisfied one.

    An all-zero ``J_c`` used to yield the identity projector, so every closure
    check reported ``0 <= tol`` and certified an unconstrained body as welded.
    """
    m = driver_bundle["m"]
    nv = int(m.nv)
    zero = np.zeros((6, nv))
    with pytest.raises(ValueError, match="rank"):
        gp.compute_velocity_projector(zero)
    rank_one = np.zeros((6, nv))
    rank_one[:2, 0] = 1.0
    with pytest.raises(ValueError, match="rank"):
        gp.compute_velocity_projector(rank_one)
    with pytest.raises(ValueError, match="rank"):
        gp.project_velocity_closure(zero, np.ones(nv))
    with pytest.raises(ValueError, match="rank"):
        gp.project_acceleration_closure(
            zero, np.zeros((6, nv)), np.zeros(nv), np.ones(nv)
        )
    with pytest.raises(ValueError, match="proj_tol"):
        gp.compute_velocity_projector(np.eye(6, nv), proj_tol=0.0)

    # The CI blind spot: a virgin MjData yields a structurally zero J_c.
    cold_j_c, _ = gp.compute_closure_jacobian(m, mujoco.MjData(m))
    with pytest.raises(ValueError, match="rank"):
        gp.compute_velocity_projector(cold_j_c)


def test_position_tolerance_is_bound_by_the_registered_closure_budget() -> None:
    """B3 + N1: the shipped tolerance may not be looser than the governed budget."""
    registered_mm = registered_maximum("grip_flexible_shaft", "loop_closure_mm")
    assert registered_mm * 1.0e-3 == REGISTERED_CLOSURE_BUDGET_M
    assert gp.DEFAULT_POS_TOL_M == REGISTERED_CLOSURE_BUDGET_M
    with pytest.raises(ParityToleranceError):
        gp.GripProjectionConfig(pos_tol_m=5.0e-3)
    with pytest.raises(ParityToleranceError):
        gp.GripProjectionConfig(pos_tol_m=1e9)
    for bad in (float("nan"), float("inf"), 0.0, -1.0):
        with pytest.raises(ValueError):
            gp.GripProjectionConfig(pos_tol_m=bad)
    for bad in (float("nan"), float("inf"), 0.0, -1.0, 1e9):
        with pytest.raises(ValueError):
            gp.GripProjectionConfig(ori_tol_rad=bad)
        with pytest.raises(ValueError):
            gp.GripProjectionConfig(max_step_rad=bad)


def test_closure_residual_scalar_must_match_its_vector_component() -> None:
    """N4: a DTO whose scalar contradicted its vector used to be accepted."""
    with pytest.raises(ValueError):
        gp.GripClosureResidual(np.array([1e-4, 0.0, 0.0]), np.zeros(3), 5e-2, 0.0)
    with pytest.raises(ValueError):
        gp.GripClosureResidual(np.zeros(3), np.array([0.0, 1e-4, 0.0]), 0.0, 5e-2)
    ok = gp.GripClosureResidual(np.array([3e-4, 4e-4, 0.0]), np.zeros(3), 5e-4, 0.0)
    assert ok.pos_error_m == pytest.approx(5e-4)


def test_default_arm_dof_tuple_does_not_diverge_from_the_governed_constant() -> None:
    """N3: drift guard.

    Re-exporting ``TRAIL_ARM_WELD_COORDINATES`` here would drag ~1300 extra
    modules into this audit kernel through ``motion_matching.pipeline``, so the
    single source of truth is bound by assertion instead of by import.
    """
    from src.shared.python.motion_matching.pipeline.constants import (
        TRAIL_ARM_WELD_COORDINATES,
    )

    assert tuple(TRAIL_ARM_WELD_COORDINATES) == gp.DEFAULT_RIGHT_ARM_DOFS
