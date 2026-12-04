"""Balance-preserving fixed-motion null-space allocation and replay (#15808 WP-2)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import math
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from src.shared.python.loop_nullspace import allocation as _al, allocation_spec as _as
from src.shared.python.loop_nullspace import (
    constrained_dynamics as _cd,
    contracts as _ct,
)
from src.shared.python.loop_nullspace import decomposition as _dc, evidence as _ev
from src.shared.python.loop_nullspace import feasible_rows as _fr, feasible_set as _fs
from src.shared.python.loop_nullspace import grip_split as _gs, ground_contact as _gc
from src.shared.python.loop_nullspace import grounded_provider as _gp, registry as _rg
from src.shared.python.loop_nullspace import replay as _rp, replay_ground as _rgr
from src.shared.python.loop_nullspace import replay_policy as _rpl, solvers as _sv

_CLOSE = {"r": "R", "right": "R", "trail": "R", "l": "L", "left": "L", "lead": "L"}
Array = _ev.Array
_ro = _ev.readonly_float


def _arr(val: ArrayLike, shape: tuple[int, ...], name: str) -> Array:
    """Validate finite array and exact shape."""
    out = _ro(val, name)
    _ev.check_shape(out, shape, name)
    return out


def _hand_net(
    w: Array, s: Array, g: _ev.GripFrame, pts: Any, ref: Array
) -> tuple[Array, Array, Array]:
    """Split ``w`` by ``s`` and return left, right, and reconstructed world wrenches."""
    r = g.rotation
    wg = np.concatenate([r.T @ w[:3], r.T @ (w[3:] - np.cross(g.origin - ref, w[:3]))])
    wlg, wrg = _gs.hand_wrenches(wg, s, _gs.grasp_map(g, *pts))
    wl = np.concatenate([r @ wlg[:3], r @ wlg[3:]])
    wr = np.concatenate([r @ wrg[:3], r @ wrg[3:]])
    dl, dr = pts[0] - ref, pts[1] - ref
    m = wl[3:] + wr[3:] + np.cross(dl, wl[:3]) + np.cross(dr, wr[:3])
    return wl, wr, np.concatenate([wl[:3] + wr[:3], m])


def _foot_wrenches(
    contacts: Any, f_g: Array, ref: Array, groups: Any
) -> dict[str, Array]:
    """Aggregate contact forces into per-foot wrenches at ``ref``."""
    names, fg3, by_f = [c.name for c in contacts], f_g.reshape(-1, 3), {}
    for lbl, members in groups.items():
        idx = [names.index(nm) for nm in members]
        fi, pos = fg3[idx], np.array([contacts[i].position for i in idx]) - ref
        by_f[lbl] = np.concatenate([fi.sum(axis=0), np.cross(pos, fi).sum(axis=0)])
    return by_f


@dataclass(frozen=True)
class BalanceAllocationConfig:
    """Tolerances for balance-preserving allocation and replay."""

    reference_point_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    net_wrench_tol: float = 1e-6
    contact_balance_tol: float = 1e-6
    motion_rms_tol_deg: float = 2.0
    hand_wrench_tol: float = 1.0
    foot_wrench_tol: float = 1.0

    def __post_init__(self) -> None:
        """Validate tolerances and reference point."""
        ref = _arr(self.reference_point_m, (3,), "reference_point_m")
        object.__setattr__(self, "reference_point_m", tuple(float(x) for x in ref))
        ts = (self.net_wrench_tol, self.contact_balance_tol, self.motion_rms_tol_deg)
        for v in (*ts, self.hand_wrench_tol, self.foot_wrench_tol):
            if not (math.isfinite(v) and v > 0.0):
                raise ValueError("all tolerances must be positive and finite")


@dataclass(frozen=True)
class AllocatedWrenchHistory:
    """Allocated coupled torques, hand wrenches, and bilateral foot wrenches."""

    times_s: Array
    net_club_wrench_world: Array
    grip_points: tuple[Array, Array]
    hand_wrenches_left: Array
    hand_wrenches_right: Array
    joint_torques: Array
    ground_forces: Array
    max_net_wrench_residual: float
    max_contact_balance_residual: float
    snapshots: tuple[_ct.ClosedLoopSnapshot, ...]
    config: BalanceAllocationConfig
    foot_wrenches: dict[str, Array] = field(default_factory=dict)
    foot_groups: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reference_q(self) -> Array:
        """Reference generalized coordinates ``(T, n)``."""
        return np.array([s.q for s in self.snapshots])

    @property
    def total_foot_wrench(self) -> Array:
        """Sum of bilateral foot wrenches ``(T, 6)``."""
        return np.sum(list(self.foot_wrenches.values()), axis=0)


@dataclass(frozen=True)
class AllocationReplayVerification:
    """Verification outcome from identical-initial-state forward replay."""

    replay_badge: Literal["forward-replayed", "allocation-only"]
    passed: bool
    motion_passed: bool
    wrench_passed: bool
    joint_motion_rms_deg: float
    hand_wrench_max_error: float
    foot_wrench_max_error: float
    reason: str
    replay_report: _rp.ReplayReport | None = None


def _restrict_lambda(dec: Any, lam_t: Array) -> Any:
    """Restrict ``dec`` to ``lambda == lam_t`` via SVD null-space projection."""
    n_a, m = dec.n_actuated, dec.m
    resp, off = dec.N[n_a : n_a + m], dec.x_p[n_a : n_a + m] - lam_t
    u, sv, vt = np.linalg.svd(resp, full_matrices=True)
    rk = int(np.count_nonzero(sv > 1e-10 * max(float(sv[0]), 1.0))) if sv.size else 0
    z = vt[:rk].T @ ((u[:, :rk].T @ (-off)) / sv[:rk]) if rk else np.zeros(dec.nullity)
    if float(np.linalg.norm(off + resp @ z)) > 1e-6:
        raise ValueError("closure multiplier target violates balance")
    cnts = replace(dec.counts, rank_A=dec.rank_A + rk, nullity=dec.nullity - rk)
    xp = _ro(dec.x_p + dec.N @ z, "xp")
    return replace(dec, x_p=xp, N=_ro(dec.N @ vt[rk:].T, "N"), counts=cnts)


def _solve_coupled(
    snaps: tuple[Any, ...], times: Array, lam_t: Sequence[Array]
) -> list[Array]:
    """Decompose frames, restrict hand-split multipliers, and solve allocation."""
    cone_h = _rg.load_registry().hypothesis(_fr.CONE_ID)
    hyp = _rg.HypothesisSet("wp2", "cone", (cone_h,), ())
    n_a = snaps[0].topology.n_actuated
    met, frames = _dc.AllocationMetric.identity(n_a), []
    for s, lt in zip(snaps, lam_t, strict=True):
        dec = _restrict_lambda(_dc.decompose(s, weights=met), lt)
        cns = _gc.foot_friction_cones(s)
        frames.append(_fs.FeasibleSet.from_hypotheses(dec, hyp, cones=cns))
    if sum(fs.n_z for fs in frames) == 0:
        return [np.asarray(d.x_p, float) for f in frames if (d := f.decomposition)]
    obj = _as.ObjectiveSpec(times, np.full(n_a, 50.0), 1.0, 0.01)
    res = _al.allocate_trajectory(frames, obj)
    if res.status is not _sv.SolveStatus.OPTIMAL or res.torque is None:
        raise ValueError(f"allocation failed: {res.status.name}")
    return list(res.x)


def allocate_balance_preserving_wrenches(
    snapshots: Sequence[_ct.ClosedLoopSnapshot],
    times_s: ArrayLike,
    *,
    left_grip_points: ArrayLike,
    right_grip_points: ArrayLike,
    foot_groups: Mapping[str, Sequence[str]],
    net_club_wrench_world: ArrayLike,
    split_coordinates_target: ArrayLike | None = None,
    config: BalanceAllocationConfig | None = None,
) -> AllocatedWrenchHistory:
    """Allocate coupled joint torques and bilateral foot wrenches for a grip split."""
    cfg, snaps = config or BalanceAllocationConfig(), tuple(snapshots)
    if len(snaps) < 2 or not all(isinstance(s, _ct.ClosedLoopSnapshot) for s in snaps):
        raise ValueError("snapshots must contain >= 2 ClosedLoopSnapshot frames")
    times = _arr(times_s, (len(snaps),), "times_s")
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("times_s must strictly increase")
    groups = {str(k): tuple(v) for k, v in foot_groups.items()}
    seen = {nm for m in groups.values() for nm in m}
    if not groups or len(seen) != sum(len(m) for m in groups.values()):
        raise ValueError("foot_groups must be non-empty with unique contacts")
    cnt, ref = len(snaps), _arr(cfg.reference_point_m, (3,), "ref")
    topo = snaps[0].topology
    b_sig = (topo.n, topo.n_actuated, topo.closure_kind)
    for k, s in enumerate(snaps):
        t = s.topology
        if s.J_g is None or not seen.issubset({c.name for c in s.foot_contacts}):
            raise ValueError(f"snapshot {k} missing ground contacts")
        if (t.n, t.n_actuated, t.closure_kind) != b_sig:
            raise ValueError(f"snapshot {k} topology mismatch")
    lp = _arr(np.broadcast_to(_ro(left_grip_points, "l"), (cnt, 3)), (cnt, 3), "l")
    rp = _arr(np.broadcast_to(_ro(right_grip_points, "r"), (cnt, 3)), (cnt, 3), "r")
    net_w = _arr(net_club_wrench_world, (cnt, 6), "net_club_wrench_world")
    sp_i = split_coordinates_target
    sp = np.zeros((cnt, 6)) if sp_i is None else _arr(sp_i, (cnt, 6), "sp")
    n_a, m = topo.n_actuated, topo.closure_kind.rows
    code = _CLOSE[topo.closing_side.strip().lower()]
    wl_l, wr_l, lam_t, max_net = [], [], [], 0.0
    for k, s in enumerate(snaps):
        wl, wr, rec = _hand_net(net_w[k], sp[k], s.grip_frame, (lp[k], rp[k]), ref)
        err = float(np.linalg.norm(rec - net_w[k]))
        if err > cfg.net_wrench_tol:
            raise ValueError(f"frame {k} net wrench residual {err:.3e} > tol")
        max_net, wc = max(max_net, err), (wr if code == "R" else wl)
        rot = s.grip_frame.rotation
        lam_t.append(-np.concatenate([rot.T @ wc[:3], rot.T @ wc[3:]])[:m])
        wl_l.append(wl)
        wr_l.append(wr)
    xa = np.asarray(_solve_coupled(snaps, times, lam_t), dtype=np.float64)
    taus, lams, f_gs = xa[:, :n_a], xa[:, n_a : n_a + m], xa[:, n_a + m :]
    max_bal = 0.0
    foot_s: dict[str, list[Array]] = {lbl: [] for lbl in groups}
    for k, s in enumerate(snaps):
        rk = s.S.T @ taus[k] + s.J_c.T @ lams[k] + np.asarray(s.J_g).T @ f_gs[k]
        max_bal = max(max_bal, float(np.linalg.norm(rk - s.generalized_load())))
        for lbl, val in _foot_wrenches(s.foot_contacts, f_gs[k], ref, groups).items():
            foot_s[lbl].append(val)
    if max_bal > cfg.contact_balance_tol:
        raise ValueError("closed-loop contact balance residual exceeds tolerance")
    fw = {k: _ro(v, k) for k, v in foot_s.items()}
    wl_a, wr_a = _ro(wl_l, "wl"), _ro(wr_l, "wr")
    tu_a, fg_a = _ro(taus, "tau"), _ro(f_gs, "fg")
    hdr = (times, net_w, (lp, rp), wl_a, wr_a, tu_a, fg_a)
    return AllocatedWrenchHistory(*hdr, max_net, max_bal, snaps, cfg, fw, groups)


def _realized(
    alloc: AllocatedWrenchHistory, prov: Any, ext: Any, qr: Array, vr: Array
) -> tuple[tuple[Array, Array], dict[str, Array]]:
    """Recover realized hand and bilateral foot wrenches along replayed states."""
    snaps, lp, rp = alloc.snapshots, *alloc.grip_points
    ref = np.asarray(alloc.config.reference_point_m, dtype=np.float64)
    code, s_mat = _CLOSE[snaps[0].topology.closing_side.strip().lower()], snaps[0].S
    wl_r, wr_r, is_g = [], [], isinstance(prov, _gp.GroundedProvider)
    foot_r: dict[str, list[Array]] = {lbl: [] for lbl in alloc.foot_wrenches}
    for k, s in enumerate(snaps):
        qk, vk = qr[k], vr[k]
        off = ext(float(alloc.times_s[k]), qk) if ext else 0.0
        tg = s_mat.T @ alloc.joint_torques[k] + off
        mk, bk = prov.mass_matrix(qk), prov.bias_forces(qk, vk)
        jc, jd = prov.closure_jacobian(qk), prov.closure_drift(qk, vk)
        _, mults = _cd.constrained_acceleration(mk, bk, tg, jc, jd)
        m = prov.closure_rows(qk) if is_g else s.closure_rows().shape[0]
        lam_k, fg_k = mults[:m], (mults[m:] if is_g else alloc.ground_forces[k])
        g, nw = s.grip_frame, alloc.net_club_wrench_world[k]
        r = g.rotation
        mo = r.T @ (nw[3:] - np.cross(g.origin - ref, nw[:3]))
        wg = np.concatenate([r.T @ nw[:3], mo])
        amap, s0 = _gs.closing_hand_map(code, r.T @ (rp[k] - g.origin), wg)
        wl, wr, _ = _hand_net(nw, amap @ lam_k + s0, g, (lp[k], rp[k]), ref)
        wl_r.append(wl)
        wr_r.append(wr)
        fws = _foot_wrenches(s.foot_contacts, fg_k, ref, alloc.foot_groups)
        for lbl, val in fws.items():
            foot_r[lbl].append(val)
    return (np.array(wl_r), np.array(wr_r)), {k: np.array(v) for k, v in foot_r.items()}


def _score(
    a: AllocatedWrenchHistory, qr_i: Any, vr_i: Any, h: Any, ft: Any, rep: Any
) -> AllocationReplayVerification:
    """Validate shapes, initial state, motion RMS, and wrench errors."""
    ref_q, ref_v = a.reference_q, np.array([s.v for s in a.snapshots])
    s_mat, ts = a.snapshots[0].S, (a.times_s.size, 6)
    qr, vr = _arr(qr_i, ref_q.shape, "q"), _arr(vr_i, ref_v.shape, "v")
    hl, hr = _arr(h[0], ts, "hand_l"), _arr(h[1], ts, "hand_r")
    q_ok = np.allclose(qr[0], ref_q[0], atol=1e-9)
    v_ok = np.allclose(vr[0], ref_v[0], atol=1e-9)
    if not (q_ok and v_ok):
        raise ValueError("forward replay must start from identical initial state")
    if set(ft) != set(a.foot_wrenches):
        raise ValueError("realized_foot_wrenches keys must match foot_wrenches")
    fc, fw = {lbl: _arr(ft[lbl], ts, lbl) for lbl in a.foot_wrenches}, a.foot_wrenches
    cfg = a.config
    rms = float(np.sqrt(np.mean(np.rad2deg((qr - ref_q) @ s_mat.T) ** 2)))
    hl_e = float(np.max(np.linalg.norm(hl - a.hand_wrenches_left, axis=1)))
    hr_e = float(np.max(np.linalg.norm(hr - a.hand_wrenches_right, axis=1)))
    h_err = max(hl_e, hr_e)
    f_err = max(float(np.max(np.linalg.norm(fc[k] - fw[k], axis=1))) for k in fc)
    m_ok = rms < cfg.motion_rms_tol_deg
    w_ok = h_err <= cfg.hand_wrench_tol and f_err <= cfg.foot_wrench_tol
    passed = m_ok and w_ok
    msg = "" if passed else "tolerances exceeded"
    tail = (rms, h_err, f_err, msg, rep)
    if passed:
        return AllocationReplayVerification("forward-replayed", True, True, True, *tail)
    return AllocationReplayVerification("allocation-only", False, m_ok, w_ok, *tail)


def verify_allocation_replay(
    allocated: AllocatedWrenchHistory,
    *,
    provider: Any | None = None,
    replayed_q: ArrayLike | None = None,
    replayed_v: ArrayLike | None = None,
    realized_hand_wrenches: tuple[ArrayLike, ArrayLike] | None = None,
    realized_foot_wrenches: Mapping[str, ArrayLike] | None = None,
    replay_failed: bool = False,
    failure_reason: str = "",
) -> AllocationReplayVerification:
    """Verify allocated wrenches via identical-initial-state forward replay."""
    if not isinstance(allocated, AllocatedWrenchHistory):
        raise TypeError("allocated must be an AllocatedWrenchHistory")
    cfg, inf = allocated.config, float("inf")
    rn, rb = allocated.max_net_wrench_residual, allocated.max_contact_balance_residual
    if rn > cfg.net_wrench_tol or rb > cfg.contact_balance_tol:
        raise ValueError("allocated net wrench or balance residual exceeds tolerance")
    fail = (False, False, False, inf, inf, inf)
    if replay_failed:
        msg = failure_reason or "forward replay failed"
        return AllocationReplayVerification("allocation-only", *fail, msg, None)
    if provider is not None:
        ext, s0 = None, allocated.snapshots[0]
        is_g = isinstance(provider, _gp.GroundedProvider)
        if not is_g and hasattr(provider, "compute_contact_jacobian"):
            nms = [tuple(c.name for c in s.foot_contacts) for s in allocated.snapshots]
            ts_l = [float(t) for t in allocated.times_s]
            fg_l = [np.asarray(r, dtype=np.float64) for r in allocated.ground_forces]
            ext = _rgr.GroundLoadSchedule(provider, ts_l, nms, fg_l)
        dep = _ev.AllocationDependence.FAMILY_DEPENDENT
        inp = _ev.InputProvenance("b", "2", "t")
        tq, mp, ts = allocated.joint_torques, s0.model_provenance, allocated.times_s
        rec = _ev.QuantityRecord(tq, "N m", dep, mp, inp, hypotheses=(_fr.CONE_ID,))
        ok = _sv.SolveStatus.OPTIMAL
        ar = _as.AllocationResult(ok, times_s=ts, torque=tq, record=rec)
        su = _rp.ReplaySetup(s0.S, s0.q, s0.v, external_load=ext)
        st = _rp.ReplaySettings(2, "linear", 1.0)
        pol = _rpl.ReplayPolicy.INDEPENDENT_TIME_ONLY
        rep = _rp.replay(ar, provider, policy=pol, setup=su, settings=st)
        end = rep.terminated_reason
        if end is not None or rep.frame_node_index.size != ts.size:
            return AllocationReplayVerification(
                "allocation-only", *fail, end or "early stop", rep
            )
        qr, vr = rep.q[rep.frame_node_index], rep.v[rep.frame_node_index]
        hands, foot = _realized(allocated, provider, ext, qr, vr)
        return _score(allocated, qr, vr, hands, foot, rep)
    rq, rh, rf = replayed_q, realized_hand_wrenches, realized_foot_wrenches
    if rq is None or rh is None or rf is None:
        raise ValueError("supply provider or explicit replayed_q and realized wrenches")
    v0 = np.array([s.v for s in allocated.snapshots])
    vr = v0 if replayed_v is None else replayed_v
    return _score(allocated, rq, vr, rh, rf, None)
