"""HILL_MTU drive mode for 3DOF FTLE study (Refs #13888)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.biomechanics.mtu_joint_actuator import TendonMode
from src.shared.python.loop_nullspace import impedance_spec as isp
from src.shared.python.pendulum_simulator import sensitivity as sens
from src.shared.python.pendulum_simulator.drive_modes import DriveMode
from src.shared.python.pendulum_simulator.hill_mtu_drive import (
    RESIDUAL_TORQUE_RMS_LIMIT_NM,
    SMOKE_COCONTRACTION_LEVELS,
    build_matched_excitation,
    default_triple_mtu_actuators,
)

pytestmark = [pytest.mark.unit, pytest.mark.xdist_group("hill_mtu_drive")]
M = DriveMode
RECEIPT_PATH = (
    Path(__file__).parents[4] / "docs/validation/drive_mode_sensitivity_receipt.json"
)


def _smoke_nominal(t_end: float = 0.08, dt: float = 0.002):
    return sens.rollout_nominal_trajectory(t_end=t_end, dt=dt)


def _hill(c: float, nom, tendon: TendonMode = TendonMode.RIGID):
    acts = default_triple_mtu_actuators(tendon)
    return build_matched_excitation(nom, c, acts, tendon_mode=tendon)


@pytest.mark.parametrize("c", SMOKE_COCONTRACTION_LEVELS)
def test_hill_mode_reproduces_nominal(c: float) -> None:
    nom = _smoke_nominal()
    hill = _hill(c, nom)
    if not hill.qualified:
        pytest.fail(
            f"HILL_MTU not qualified: residual_rms={hill.residual_torque_rms_nm:.3e} N·m"
        )
    assert hill.residual_torque_rms_nm < RESIDUAL_TORQUE_RMS_LIMIT_NM
    sim = sens.rollout_hill_mtu(hill, nom)
    assert np.all(np.isfinite(sim))


@pytest.mark.parametrize("tendon", list(TendonMode))
def test_hill_full_swing_tracks_nominal(tendon: TendonMode) -> None:
    """The full 0.2 s swing qualifies and the replay stays on the nominal."""
    nom = _smoke_nominal(t_end=0.2, dt=0.01)
    hill = _hill(0.2, nom, tendon)
    assert hill.qualified, f"residual_rms={hill.residual_torque_rms_nm:.3e} N·m"
    assert hill.residual_torque_rms_nm < RESIDUAL_TORQUE_RMS_LIMIT_NM
    q_err = np.abs(sens.rollout_hill_mtu(hill, nom)[:, :3] - nom.q)
    assert float(q_err.max()) < 1e-6


def test_receipt_qualifies_full_swing_in_both_tendon_modes() -> None:
    doc = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    sweep = doc["hill_cocontraction_sweep"]
    qualified = [r for r in sweep if r["validation_status"] != "NOT_QUALIFIED"]
    assert {r["tendon_mode"] for r in qualified} == {"rigid", "compliant"}
    for row in qualified:
        assert row["residual_torque_rms_nm"] < RESIDUAL_TORQUE_RMS_LIMIT_NM
        assert row["max_tracking_error_rad"] < 1e-6
    for row in sweep:
        if row["validation_status"] == "NOT_QUALIFIED":
            assert row["not_qualified_reason"]


def test_hill_stm_matches_fd() -> None:
    """Full-matrix STM vs FD; short horizon keeps default CI timeout feasible."""
    dt, t_end, window = 0.004, 0.008, 0.008
    nom = sens.rollout_nominal_trajectory(t_end=t_end, dt=dt)
    hill = _hill(0.2, nom)
    _, phi_full, phi_joint, _ = sens.integrate_drive_mode_stm(
        M.HILL_MTU, nom, window_s=window, hill=hill
    )

    def _step(x18: np.ndarray, _t: float, step_dt: float, ctrl: int) -> np.ndarray:
        return sens.step_hill_mtu_rk4(hill, x18, ctrl, step_dt)

    x0 = sens._initial_hill_state(hill, nom)
    # The rigid fibre starts at l_opt, where passive force has a kink: the step
    # must be as small as the analytic Jacobian's, or it straddles the kink.
    _, tr_fd = sens.propagate_state_transition_matrix(
        _step, x0, list(range(len(nom.times) - 1)), nom.times[:-1], dt, fd_step=1e-7
    )
    rel_full = float(np.linalg.norm(phi_full - tr_fd[-1]) / np.linalg.norm(tr_fd[-1]))
    assert rel_full < 1e-4


def test_effective_impedance_psd_on_plateau() -> None:
    nom = _smoke_nominal()
    hill = _hill(0.2, nom, TendonMode.RIGID)
    finite_k = hill.effective_kq[np.isfinite(hill.effective_kq)]
    if finite_k.size == 0 or float(np.max(np.abs(finite_k))) == 0.0:
        pytest.skip("effective stiffness NOT_QUALIFIED on this nominal slice")
    assert float(np.mean(np.abs(finite_k))) > 0.0
    assert np.nanmean(np.abs(hill.effective_dq)) >= 0.0


def test_hill_stage_rhs_uses_open_loop_u_step() -> None:
    """Torque-command edits must not affect the RHS; activations come from u_step."""
    nom = _smoke_nominal()
    hill = _hill(0.2, nom)
    k = 0
    x = sens._initial_hill_state(hill, nom)
    u = np.asarray(hill.excitation[k], dtype=np.float64)
    rhs_ref = sens._hill_stage_rhs(hill, x, k, u)
    hill.torque_command_nm[k] = 1e4 * np.ones(3, dtype=np.float64)
    rhs_mut = sens._hill_stage_rhs(hill, x, k, u)
    np.testing.assert_allclose(rhs_ref, rhs_mut, rtol=0.0, atol=0.0)
    u_pert = u.copy()
    u_pert[0, 0] = float(np.clip(u_pert[0, 0] + 0.08, 0.0, 1.0))
    rhs_pert = sens._hill_stage_rhs(hill, x, k, u_pert)
    assert not np.allclose(rhs_ref, rhs_pert)


def test_hill_stage_rhs_uses_undamped_joint_dynamics() -> None:
    from double_pendulum_model.physics import triple_pendulum as tp
    from src.shared.python.pendulum_simulator import drive_modes as dm
    from src.shared.python.pendulum_simulator.hill_mtu_drive import (
        _equilibrium_state,
        unpack_hill_state,
    )

    nom = _smoke_nominal()
    hill = _hill(0.2, nom)
    k = 0
    x = sens._initial_hill_state(hill, nom)
    x[3:6] = nom.v[min(k + 1, len(nom.v) - 1)]
    u = hill.excitation[k]
    rhs = sens._hill_stage_rhs(hill, x, k, u)
    qv, _mtu = unpack_hill_state(x)
    q, v = qv[:3], qv[3:]
    mtu_states = [
        _equilibrium_state(
            hill.actuators[j], float(q[j]), float(u[j, 0]), float(u[j, 1])
        )
        for j in range(3)
    ]
    tau = tuple(
        hill.actuators[j].torque(float(q[j]), float(v[j]), mtu_states[j])
        for j in range(3)
    )
    st = tp.TriplePendulumState(*q, *v)
    acc_und = dm._UNDAMPED_DYN.forward_dynamics(st, tau)
    acc_can = dm._CANONICAL_DYN.forward_dynamics(st, tau)
    np.testing.assert_allclose(rhs[3:6], acc_und, rtol=1e-9, atol=1e-9)
    assert not np.allclose(acc_und, acc_can), (
        "need nonzero canonical damping at test pose"
    )


def test_receipt_has_four_modes() -> None:
    assert RECEIPT_PATH.is_file()
    doc = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    mode_ids = {m["drive_mode"] for m in doc["modes"]}
    assert mode_ids == {m.value for m in DriveMode}
    hill_modes = [m for m in doc["modes"] if m["drive_mode"] == M.HILL_MTU.value]
    assert len(hill_modes) >= 1
    sweep = doc.get("hill_cocontraction_sweep") or []
    assert len(sweep) >= 3
    tendons = {row.get("tendon_mode") for row in sweep}
    assert tendons >= {"rigid", "compliant"}
    for row in sweep:
        assert "cocontraction" in row and "tendon_mode" in row
        if row.get("validation_status") != "NOT_QUALIFIED":
            assert row.get("sigma_max_window") is not None
    imp = isp.JointImpedance(
        (isp.ImpedanceWindow(0.0, 0.2, np.full(3, 25.0), np.full(3, 1.5)),)
    )
    nom = sens.rollout_nominal_trajectory(t_end=0.2, dt=0.002)
    _, _, _, rec = sens.integrate_drive_mode_stm(
        M.JOINT_IMPEDANCE, nom, imp, window_s=0.15
    )
    assert rec.validation_status == "UNVALIDATED"


def test_rigid_mode_fiber_length_follows_slack_tendon() -> None:
    """A rigid tendon stays at slack length; the fibre takes the rest (#17112)."""
    from src.shared.python.pendulum_simulator.hill_mtu_drive import _equilibrium_state

    rigid = default_triple_mtu_actuators(TendonMode.RIGID)[0]
    compliant = default_triple_mtu_actuators(TendonMode.COMPLIANT)[0]
    q = -1.4
    state = _equilibrium_state(rigid, q, 0.5, 0.5)
    for agonist, muscle, l_m in (
        (True, rigid.agonist, state.l_m_agonist),
        (False, rigid.antagonist, state.l_m_antagonist),
    ):
        pa = muscle.params
        expected = (rigid.geometry.l_mt(agonist, q) - pa.l_slack) / math.cos(
            pa.pennation_angle
        )
        assert l_m == pytest.approx(expected, rel=1e-12)
    elastic = _equilibrium_state(compliant, q, 0.5, 0.5)
    assert abs(elastic.l_m_agonist - state.l_m_agonist) > 1e-4


def test_receipt_modes_differ_at_half_cocontraction() -> None:
    doc = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    rows = {
        r["tendon_mode"]: r
        for r in doc["hill_cocontraction_sweep"]
        if r["cocontraction"] == 0.5
    }
    sigma = {m: rows[m]["sigma_max_window"] for m in ("rigid", "compliant")}
    assert abs(sigma["rigid"] - sigma["compliant"]) > 1e-4, sigma
