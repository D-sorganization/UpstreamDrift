"""Tests for balance-preserving fixed-motion null-space allocation and replay (#15808 WP-2)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from src.shared.python.core.constants import GRAVITY_FLOAT
from src.shared.python.loop_nullspace import balance_preserving_allocation as bpa
from src.shared.python.loop_nullspace import contracts as _ct, grounded_provider as _gp

pytestmark = pytest.mark.unit
_N, _ACT = 14, tuple(range(6, 14))
_AX, _AY, _QN = tuple(range(6)), tuple(range(6, 13)), tuple(f"q{i}" for i in range(_N))
_TOPO = _ct.LoopTopology(_ct.ClosureKind.WELD6, "trail", "lead", _ACT, _AX, _AY, _QN)
_LP, _RP = np.array([0.0, 0.25, -1.0]), np.array([0.0, -0.25, -1.0])
_LG, _RG = np.array([0.35, 0.08, 0.15]), np.array([0.35, -0.08, 0.15])
_P: dict[str, Any] = {"left_grip_points": _LG, "right_grip_points": _RG}


class _Prov:
    """Pure-NumPy rigid-body closure provider for replay verification."""

    def __init__(self) -> None:
        """Initialize mass, bias, and constant Jacobians."""
        self.nv, self._h = _N, np.zeros(_N)
        self._m, self._h[2] = (
            np.diag([70.0] * 3 + [8.0] * 3 + [1.2] * 8),
            70.0 * GRAVITY_FLOAT,
        )
        self._jc, self._jg = np.zeros((6, _N)), np.zeros((6, _N))
        self._jc[:, 6:12], self._jc[0, 12], self._jc[0, 13] = np.eye(6), 0.25, 0.4
        for k, p in enumerate((_LP, _RP)):
            r = slice(3 * k, 3 * (k + 1))
            self._jg[r, 0:3] = np.eye(3)
            self._jg[r, 3:6] = -np.array(
                [[0.0, -p[2], p[1]], [p[2], 0.0, -p[0]], [-p[1], p[0], 0.0]]
            )
        self._jg[1, 13], self._jg[2, 12] = 1.0, -0.3

    def mass_matrix(self, q: Any) -> Any:
        """Return M."""
        return self._m.copy()

    def bias_forces(self, q: Any, v: Any) -> Any:
        """Return h."""
        return self._h.copy()

    def closure_jacobian(self, q: Any) -> Any:
        """Return J_c."""
        return self._jc.copy()

    def closure_drift(self, q: Any, v: Any) -> Any:
        """Return Jdot_v."""
        return np.zeros(6)

    def ground_rows(self, q: Any, v: Any) -> tuple[Any, Any]:
        """Return planted ground rows."""
        return self._jg.copy(), np.zeros(6, dtype=np.float64)

    def snapshots(self, n: int = 5) -> tuple[list[Any], Any, Any]:
        """Build consistent multi-frame snapshots and club wrench."""
        t, q0, sm = np.linspace(0.0, 0.08, n), np.zeros(_N), np.eye(_N)[list(_ACT)]
        si, fc, z3 = _ct.SpatialInertia, _ct.FootContact, np.zeros(3)
        nz, e3 = np.array([0.0, 0.0, 1.0]), np.eye(3)
        st = (q0, q0, q0, self._m, self._h, sm, self._jc, np.zeros(6))
        gr = _ct.GripFrame(e3, 0.5 * (_LG + _RG))
        in0, h0 = si(0.35, z3, e3 * 0.02), si(0.4, z3, e3 * 0.01)
        mp, ip = _ct.ModelProvenance("r", "1"), _ct.InputProvenance("t", "0")
        ex, cl = (gr, in0, (h0, h0), mp, ip, _TOPO), _ct.ClosedLoopSnapshot
        pts = (fc("left_foot", _LP, nz, 0.8), fc("right_foot", _RP, nz, 0.8))
        snaps = [cl(*st, *ex, J_g=self._jg, foot_contacts=pts) for _ in range(n)]
        return snaps, t, np.tile(np.array([4.0, -2.0, 6.0, 1.5, -0.8, 0.6]), (n, 1))


def _alloc(snaps: Any, t: Any, w: Any, s: Any = None, cfg: Any = None) -> Any:
    """Allocate wrenches for fixture."""
    fg = {"left": ("left_foot",), "right": ("right_foot",)}
    k = {"net_club_wrench_world": w, "split_coordinates_target": s, "config": cfg}
    return bpa.allocate_balance_preserving_wrenches(snaps, t, **_P, foot_groups=fg, **k)


def _ver(a: Any, q: Any = None, h: Any = None) -> Any:
    """Verify explicit replay outputs."""
    hr = (a.hand_wrenches_left, a.hand_wrenches_right) if h is None else h
    k = {"replayed_q": a.reference_q if q is None else q, "realized_hand_wrenches": hr}
    return bpa.verify_allocation_replay(a, **k, realized_foot_wrenches=a.foot_wrenches)


def test_axial_grip_redistribution_preserves_net_wrench_and_balance() -> None:
    """Axial grip split shifts torques and foot wrenches while preserving net wrench."""
    snaps, t, w = _Prov().snapshots()
    cfg = bpa.BalanceAllocationConfig(reference_point_m=(0.1, 0.0, -0.2))
    sp = np.tile([-25.0, 0.0, 0.0, -1.5, 0.0, 0.0], (5, 1))
    ra, rb = _alloc(snaps, t, w, sp, cfg), _alloc(snaps, t, w, -sp, cfg)
    assert max(ra.max_net_wrench_residual, rb.max_net_wrench_residual) <= 1e-6
    assert ra.max_contact_balance_residual <= 1e-6
    assert not np.allclose(ra.joint_torques, rb.joint_torques)
    assert not np.allclose(ra.hand_wrenches_left, rb.hand_wrenches_left)
    assert not np.allclose(ra.foot_wrenches["left"], rb.foot_wrenches["left"])
    ft = ra.foot_wrenches
    assert np.allclose(ft["left"] + ft["right"], ra.total_foot_wrench)


def test_forward_replay_issues_badge_and_downgrades_on_drift_or_failure() -> None:
    """Forward replay issues forward-replayed when valid and downgrades otherwise."""
    p = _Prov()
    snaps, t, w = p.snapshots()
    a = _alloc(snaps, t, w)
    v = bpa.verify_allocation_replay(a, provider=_gp.GroundedProvider(p, p.ground_rows))
    assert v.passed and v.motion_passed and v.wrench_passed
    assert v.joint_motion_rms_deg < 2.0 and v.replay_badge == "forward-replayed"
    dv = _ver(a, a.reference_q + np.pad(np.full((4, _N), 0.1), ((1, 0), (0, 0))))
    assert not dv.passed and dv.replay_badge == "allocation-only"
    assert not dv.motion_passed and dv.joint_motion_rms_deg >= 2.0
    wv = _ver(a, h=(a.hand_wrenches_left + 15.0, a.hand_wrenches_right))
    assert not wv.passed and wv.replay_badge == "allocation-only"
    assert not wv.wrench_passed and wv.motion_passed
    fv = bpa.verify_allocation_replay(a, replay_failed=True, failure_reason="bad")
    assert not fv.passed and fv.replay_badge == "allocation-only" and "bad" in fv.reason


def test_fail_closed_rejects_nonfinite_shape_and_net_wrench_violation() -> None:
    """Non-finite values, shape errors, and net-wrench violations raise ValueError."""
    snaps, t, w = _Prov().snapshots()
    with pytest.raises(ValueError, match="finite"):
        _alloc(snaps, t, w * np.nan)
    with pytest.raises(ValueError, match="shape"):
        _alloc(snaps, t[:-1], w)
    a = _alloc(snaps, t, w)
    with pytest.raises(ValueError, match="initial state"):
        _ver(a, q=a.reference_q + 0.1)
    with pytest.raises(ValueError, match="net wrench"):
        _ver(replace(a, max_net_wrench_residual=1e-2))
