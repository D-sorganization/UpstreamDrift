"""OSL-7 Stage-1 to Stage-2 mesh-continuation handoff contract (Refs #13044)."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from typing import Any, Final, Literal

import numpy as np

from src.shared.python.contracts import ContractViolationError, ensure, require

ISB_Y_UP_TO_Z_UP_SO3: Final[np.ndarray] = np.array(
    [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
)
ISB_Y_UP_TO_Z_UP_SO3.setflags(write=False)


class ContinuationContractError(ContractViolationError, ValueError):
    """Base contract violation for Stage-1 to Stage-2 continuation handoff."""


class ContinuationBudgetExceededError(ContinuationContractError):
    """Raised when cumulative iterations or wall-clock time exceed policy."""


class StageHandoffConvergenceError(ContinuationContractError):
    """Raised when Stage-1 fails convergence or residual gates before handoff."""


def _dbc(
    fn: Callable[[bool, str], None],
    cond: bool,
    msg: str,
    exc: type[ContinuationContractError] = ContinuationContractError,
) -> None:
    try:
        fn(cond, msg)
    except ContractViolationError as err:
        raise exc("continuation-contract", msg) from err
    if not cond:
        raise exc("continuation-contract", msg)


def _req(c: bool, m: str) -> None:
    _dbc(require, c, m)


def _ens(c: bool, m: str) -> None:
    _dbc(ensure, c, m)


def _set(obj: Any, k: str, v: Any) -> None:
    object.__setattr__(obj, k, v)


def _int(val: Any, name: str) -> int:
    _req(not isinstance(val, (bool, np.bool_)), f"{name} bool")
    _req(isinstance(val, (int, np.integer)), f"{name} not int")
    return int(val)


def _f64(val: Any, name: str) -> float:
    _req(not isinstance(val, (bool, np.bool_)), f"{name} bool")
    _req(isinstance(val, (int, float, np.integer, np.floating)), f"{name} bad")
    try:
        out = float(val)
    except OverflowError:
        _req(False, f"{name} overflow")
        raise
    _req(math.isfinite(out), f"{name} not finite")
    return out


def _f64_arr(
    val: Any, name: str, ndim: int | None = None, shape: tuple[int, ...] | None = None
) -> np.ndarray:
    _req(val is not None, f"{name} is None")
    try:
        raw = np.asarray(val)
    except (TypeError, ValueError):
        _req(False, f"{name} ragged or not array-like")
        raise
    _req(raw.dtype != np.bool_, f"{name} bool dtype")
    if raw.dtype == object:
        for item in raw.flat:
            _f64(item, name)
    else:
        ok = np.issubdtype(raw.dtype, np.number)
        _req(ok and not np.issubdtype(raw.dtype, np.complexfloating), f"{name} real")
    arr = np.array(raw, dtype=np.float64, copy=True)
    _req(bool(np.all(np.isfinite(arr))), f"{name} not finite")
    _req(ndim is None or arr.ndim == ndim, f"{name} ndim")
    _req(shape is None or arr.shape == shape, f"{name} shape")
    arr.setflags(write=False)
    return arr


def _f64_rng(
    obj: Any, nm: str, lo: float, hi: float | None = None, inc: bool = False
) -> float:
    v = _f64(getattr(obj, nm), nm)
    _req(v >= lo if inc else v > lo, f"{nm} below min")
    if hi is not None:
        _req(v <= hi, f"{nm} above max")
    _set(obj, nm, v)
    return v


@dataclass(frozen=True, slots=True)
class MeshContinuationPolicy:
    """Validated coarse-to-fine mesh schedule, budget, and residual policy."""

    mesh_intervals: tuple[int, ...] = (15, 31, 51)
    max_total_iterations: int = 2500
    max_total_wall_clock_s: float = 3600.0
    max_constraint_violation: float = 1e-4
    stage1_max_residual_force_n: float = 50.0
    stage2_max_residual_force_n: float = 25.0
    stage1_max_residual_moment_nm: float = 25.0
    stage2_max_residual_moment_nm: float = 15.0
    min_activation: float = 0.01

    def __post_init__(self) -> None:
        m = self.mesh_intervals
        _req(isinstance(m, Sequence) and not isinstance(m, (str, bytes)), "seq")
        s = tuple(_int(x, "mesh_intervals") for x in m)
        _req(len(s) >= 2 and s[0] >= 15 and s[-1] >= 51, "bad schedule")
        _req(all(s[k] < s[k + 1] for k in range(len(s) - 1)), "non-inc")
        _set(self, "mesh_intervals", s)
        n_it = _int(self.max_total_iterations, "max_total_iterations")
        _req(0 < n_it <= 3000, "max_total_iterations")
        _set(self, "max_total_iterations", n_it)
        _f64_rng(self, "max_total_wall_clock_s", 0.0, 3600.0)
        _f64_rng(self, "max_constraint_violation", 0.0, 1e-4)
        _f64_rng(self, "min_activation", 0.01, 0.05, True)
        f1 = _f64_rng(self, "stage1_max_residual_force_n", 0.0, 100.0)
        f2 = _f64_rng(self, "stage2_max_residual_force_n", 0.0, 100.0)
        m1 = _f64_rng(self, "stage1_max_residual_moment_nm", 0.0, 50.0)
        m2 = _f64_rng(self, "stage2_max_residual_moment_nm", 0.0, 50.0)
        _req(f2 <= f1 and m2 <= m1, "residual caps")


@dataclass(frozen=True, slots=True)
class MeshRungReceipt:
    """Solver receipt for a single continuation mesh rung."""

    mesh_intervals: int
    converged: bool
    solver_status: str
    iterations: int
    scaled_constraint_violation: float
    residual_peak_force_n: float
    residual_peak_moment_nm: float
    wall_clock_s: float

    def __post_init__(self) -> None:
        m_n = _int(self.mesh_intervals, "mesh_intervals")
        _req(m_n >= 15, "mesh_intervals >= 15")
        _set(self, "mesh_intervals", m_n)
        _req(isinstance(self.converged, (bool, np.bool_)), "converged bool")
        _set(self, "converged", bool(self.converged))
        st = self.solver_status
        _req(isinstance(st, str) and bool(st.strip()), "bad solver_status")
        it = _int(self.iterations, "iterations")
        _req(it >= 0, "iterations >= 0")
        _set(self, "iterations", it)
        _f64_rng(self, "scaled_constraint_violation", 0.0, inc=True)
        _f64_rng(self, "residual_peak_force_n", 0.0, inc=True)
        _f64_rng(self, "residual_peak_moment_nm", 0.0, inc=True)
        _f64_rng(self, "wall_clock_s", 0.0, inc=True)


@dataclass(frozen=True, slots=True)
class Stage1ConvergedTrajectory:
    """Validated Stage-1 torque-driven trajectory ready for Stage-2 seeding."""

    time_s: np.ndarray
    q_rad: np.ndarray
    u_rad_s: np.ndarray
    tau_nm: np.ndarray
    barbell_pos_m: np.ndarray
    source_frame: Literal["y_up_rh", "z_up_rh"]
    rungs: tuple[MeshRungReceipt, ...]

    def __post_init__(self) -> None:
        _req(isinstance(self.rungs, Sequence) and len(self.rungs) >= 1, "rungs")
        rt = tuple(self.rungs)
        _req(all(isinstance(r, MeshRungReceipt) for r in rt), "bad rung")
        _set(self, "rungs", rt)
        _req(self.source_frame in ("y_up_rh", "z_up_rh"), "bad source_frame")
        t = _f64_arr(self.time_s, "time_s", ndim=1)
        _req(t.shape[0] >= 2 and bool(np.all(np.diff(t) > 0.0)), "bad time_s")
        _req(t.shape[0] == rt[-1].mesh_intervals + 1, "time_s != N1+1")
        q = _f64_arr(self.q_rad, "q_rad", ndim=2)
        _req(q.shape[0] == t.shape[0] and q.shape[1] >= 1, "bad q_rad")
        n_n, n_j = q.shape
        _set(self, "time_s", t)
        _set(self, "q_rad", q)
        for attr, cols in (("u_rad_s", n_j), ("tau_nm", n_j), ("barbell_pos_m", 3)):
            _set(self, attr, _f64_arr(getattr(self, attr), attr, shape=(n_n, cols)))


@dataclass(frozen=True, slots=True)
class Stage2HandoffBundle:
    """Canonical z_up_rh exploratory Stage-2 initial-guess handoff bundle."""

    mesh_intervals: int
    time_s: np.ndarray
    q_seed_rad: np.ndarray
    u_seed_rad_s: np.ndarray
    excitation_seed: np.ndarray
    activation_seed: np.ndarray
    reserve_torque_seed_nm: np.ndarray
    barbell_pos_z_up_m: np.ndarray
    cumulative_iterations: int
    cumulative_wall_clock_s: float
    handoff_sha256: str = ""
    frame_id: Literal["z_up_rh"] = "z_up_rh"
    units: Literal["SI"] = "SI"
    manuscript_label: Literal["exploratory"] = "exploratory"
    stage2_objective: float | None = None
    tracked_comparison_rmse_rad: float | None = None

    def __post_init__(self) -> None:
        n = _int(self.mesh_intervals, "mesh_intervals")
        _req(n >= 15, "mesh_intervals >= 15")
        _set(self, "mesh_intervals", n)
        t = _f64_arr(self.time_s, "time_s", ndim=1)
        _req(t.shape[0] == n + 1 and bool(np.all(np.diff(t) > 0.0)), "bad time_s")
        _set(self, "time_s", t)
        q = _f64_arr(self.q_seed_rad, "q_seed_rad", ndim=2)
        _req(q.shape[0] == n + 1 and q.shape[1] >= 1, "bad q_seed_rad")
        _set(self, "q_seed_rad", q)
        for nm in ("u_seed_rad_s", "reserve_torque_seed_nm"):
            _set(self, nm, _f64_arr(getattr(self, nm), nm, shape=q.shape))
        a = _f64_arr(self.activation_seed, "activation_seed", ndim=2)
        _req(a.shape[0] == n + 1 and bool(np.all((a >= 0.0) & (a <= 1.0))), "act")
        _set(self, "activation_seed", a)
        e = _f64_arr(self.excitation_seed, "excitation_seed", shape=a.shape)
        _req(bool(np.all((e >= 0.0) & (e <= 1.0))), "excitation_seed bounds")
        _set(self, "excitation_seed", e)
        bar = _f64_arr(self.barbell_pos_z_up_m, "barbell_pos_z_up_m", shape=(n + 1, 3))
        _set(self, "barbell_pos_z_up_m", bar)
        it = _int(self.cumulative_iterations, "cumulative_iterations")
        _req(it >= 0, "cumulative_iterations >= 0")
        _set(self, "cumulative_iterations", it)
        _f64_rng(self, "cumulative_wall_clock_s", 0.0, inc=True)
        meta = (self.frame_id, self.units, self.manuscript_label)
        _req(meta == ("z_up_rh", "SI", "exploratory"), "exploratory lock")
        cmp_unset = self.stage2_objective is None
        _req(cmp_unset and self.tracked_comparison_rmse_rad is None, "exploratory lock")
        _req(isinstance(self.handoff_sha256, str), "handoff_sha256 not str")
        _req(self.handoff_sha256 == _seal_sha256(_seal_payload(self)), "seal mismatch")


_SEAL_SKIP: Final = frozenset(
    {"handoff_sha256", "stage2_objective", "tracked_comparison_rmse_rad"}
)


def _seal_payload(src: Any) -> dict[str, Any]:
    """RFC-8259 payload of every sealed bundle field (``src``: bundle or kwargs)."""
    get = src.get if isinstance(src, dict) else lambda k: getattr(src, k)
    out: dict[str, Any] = {}
    for f in fields(Stage2HandoffBundle):
        if f.name not in _SEAL_SKIP:
            v = get(f.name)
            out[f.name] = v.tolist() if isinstance(v, np.ndarray) else v
    return out


def verify_handoff_seal(bundle: Stage2HandoffBundle) -> bool:
    """Recompute the bundle digest; ``False`` (never raises) when it no longer matches."""
    _req(isinstance(bundle, Stage2HandoffBundle), "not a Stage2HandoffBundle")
    try:
        digest = _seal_sha256(_seal_payload(bundle))
    except (TypeError, ValueError, OverflowError):
        # A tampered field that is non-finite or not JSON-serialisable cannot
        # match the seal written at construction: report a mismatch.
        return False
    return isinstance(bundle.handoff_sha256, str) and bundle.handoff_sha256 == digest


def convert_kinematics_y_up_to_z_up(
    vectors: np.ndarray, *, source_frame: Literal["y_up_rh", "z_up_rh"] = "y_up_rh"
) -> np.ndarray:
    """Convert spatial 3-vectors from ISB ``y_up_rh`` to canonical ``z_up_rh``."""
    _req(source_frame in ("y_up_rh", "z_up_rh"), "bad source_frame")
    arr = _f64_arr(vectors, "vectors")
    _req(arr.ndim in (1, 2) and arr.shape[-1] == 3 and arr.size > 0, "shape")
    if source_frame == "z_up_rh":
        out = np.array(arr, dtype=np.float64, copy=True)
    else:
        m = ISB_Y_UP_TO_Z_UP_SO3
        out = np.asarray(m @ arr if arr.ndim == 1 else arr @ m.T, dtype=np.float64)
    out.setflags(write=False)
    _ens(out.shape == arr.shape and not out.flags.writeable, "bad output")
    nrm = np.linalg.norm
    _ens(float(np.max(np.abs(nrm(out, axis=-1) - nrm(arr, axis=-1)))) <= 1e-14, "nrm")
    return out


def validate_continuation_ledger(
    rungs: Sequence[MeshRungReceipt], *, policy: MeshContinuationPolicy
) -> tuple[int, float]:
    """Validate continuation rung receipts against budget and convergence gates."""
    _bgt, _cvg = ContinuationBudgetExceededError, StageHandoffConvergenceError
    _dbc(require, isinstance(rungs, Sequence) and len(rungs) >= 1, "empty", _cvg)
    for idx, rung in enumerate(rungs):
        _req(isinstance(rung, MeshRungReceipt), "ledger entry not MeshRungReceipt")
        _req(rung.mesh_intervals in policy.mesh_intervals, "rung not in pol")
        if idx > 0:
            _req(rungs[idx - 1].mesh_intervals < rung.mesh_intervals, "non-inc")
    it, wl = sum(r.iterations for r in rungs), sum(r.wall_clock_s for r in rungs)
    _dbc(require, it <= policy.max_total_iterations, "iter", _bgt)
    _dbc(require, wl <= policy.max_total_wall_clock_s, "wall", _bgt)
    fin = rungs[-1]
    _dbc(require, fin.converged is True and fin.solver_status == "Optimal", "opt", _cvg)
    _dbc(
        require,
        fin.scaled_constraint_violation <= policy.max_constraint_violation,
        "viol",
        _cvg,
    )
    _dbc(
        require,
        fin.residual_peak_force_n <= policy.stage1_max_residual_force_n,
        "frc",
        _cvg,
    )
    _dbc(
        require,
        fin.residual_peak_moment_nm <= policy.stage1_max_residual_moment_nm,
        "mom",
        _cvg,
    )
    return it, wl


def _resample_f64(ts: np.ndarray, ys: np.ndarray, td: np.ndarray) -> np.ndarray:
    cols = [np.interp(td, ts, ys[:, c]) for c in range(ys.shape[1])]
    out = np.column_stack(cols).astype(np.float64, copy=False)
    out.setflags(write=False)
    return out


def _seal_sha256(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    _ens(len(digest) == 64, "bad sha256 length")
    return digest


def build_stage2_initial_guess(
    *,
    stage1: Stage1ConvergedTrajectory,
    policy: MeshContinuationPolicy,
    target_mesh_intervals: int,
    moment_arm_matrix_m: np.ndarray,
    max_isometric_force_n: np.ndarray,
) -> Stage2HandoffBundle:
    """Build a canonical, sealed Stage-2 muscle-driven initial-guess bundle."""
    _req(isinstance(stage1, Stage1ConvergedTrajectory), "invalid stage1")
    _req(isinstance(policy, MeshContinuationPolicy), "invalid policy")
    tn = _int(target_mesh_intervals, "target_mesh_intervals")
    _req(tn in policy.mesh_intervals and tn >= stage1.rungs[-1].mesh_intervals, "tn")
    it, wl = validate_continuation_ledger(stage1.rungs, policy=policy)
    r_m = _f64_arr(moment_arm_matrix_m, "moment_arm_matrix_m", ndim=2)
    _req(r_m.shape[0] == stage1.q_rad.shape[1] and r_m.shape[1] >= 1, "bad R_m")
    f_m = _f64_arr(max_isometric_force_n, "f_max", shape=(r_m.shape[1],))
    _req(bool(np.all(f_m > 0.0)), "max_isometric_force_n <= 0")

    t0, t1 = float(stage1.time_s[0]), float(stage1.time_s[-1])
    td = np.linspace(t0, t1, tn + 1, dtype=np.float64)
    td.setflags(write=False)
    src = (stage1.q_rad, stage1.u_rad_s, stage1.tau_nm, stage1.barbell_pos_m)
    qs, us, taus, bar_r = (_resample_f64(stage1.time_s, x, td) for x in src)
    bar_z = convert_kinematics_y_up_to_z_up(bar_r, source_frame=stage1.source_frame)

    gain = r_m @ np.diag(f_m)
    a_raw = taus @ np.linalg.pinv(gain).T
    act = np.clip(a_raw, policy.min_activation, 1.0).astype(np.float64)
    exc = np.array(act, dtype=np.float64, copy=True)
    # Torque the clipped muscles cannot produce is carried by the reserve, never dropped.
    res = np.asarray(taus - act @ gain.T, dtype=np.float64)
    _ens(bool(np.allclose(act @ gain.T + res, taus, rtol=0.0, atol=1e-9)), "tau split")
    for arr in (act, exc, res):
        arr.setflags(write=False)
    kw: dict[str, Any] = {
        "mesh_intervals": tn,
        "time_s": td,
        "q_seed_rad": qs,
        "u_seed_rad_s": us,
        "excitation_seed": exc,
        "activation_seed": act,
        "reserve_torque_seed_nm": res,
        "barbell_pos_z_up_m": bar_z,
        "cumulative_iterations": it,
        "cumulative_wall_clock_s": wl,
        "frame_id": "z_up_rh",
        "units": "SI",
        "manuscript_label": "exploratory",
    }
    b = Stage2HandoffBundle(**kw, handoff_sha256=_seal_sha256(_seal_payload(kw)))
    _ens(b.frame_id == "z_up_rh" and b.units == "SI", "meta")
    _ens(b.manuscript_label == "exploratory", "label")
    _ens(b.stage2_objective is None and b.tracked_comparison_rmse_rad is None, "None")
    lo = policy.min_activation
    ok_a = bool(np.all((act >= lo) & (act <= 1.0)))
    ok_e = bool(np.all((exc >= lo) & (exc <= 1.0)))
    _ens(ok_a and ok_e, "bounds")
    return b
