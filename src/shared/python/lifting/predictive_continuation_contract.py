"""OSL-7 Stage-1 to Stage-2 mesh-continuation handoff contract (Refs #13044)."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from typing import Any, Final, Literal, TypeVar, cast

import numpy as np

from src.shared.python.contracts import ContractViolationError, ensure, require

# Cyclic right-handed basis permutation (x, y, z) -> (z, x, y): det = +1, so
# handedness is preserved and y-up gravity [0, -g, 0] maps to -z in z-up.
ISB_Y_UP_TO_Z_UP_SO3: Final[np.ndarray] = np.array(
    [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
)
ISB_Y_UP_TO_Z_UP_SO3.setflags(write=False)

MAX_ISOMETRIC_FORCE_CEILING_N: Final[float] = 5.0e4
MAX_MOMENT_ARM_ABS_M: Final[float] = 1.0
MAX_KINEMATIC_COORD_ABS: Final[float] = 1.0e150
# Upper bound on any single mesh rung; floors (15/51) are policy-specific.
MAX_MESH_INTERVALS: Final[int] = 10_000
_MAX_CONTAINER_DEPTH: Final[int] = 8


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


def _req_not_duration(val: Any, name: str) -> None:
    # ``np.timedelta64`` subclasses ``np.signedinteger``, so it passes the integer
    # and number checks below, and coercing it silently discards its unit.
    _req(not isinstance(val, np.timedelta64), f"{name}: timedelta64 rejected")


def _req_str_in(val: Any, allowed: tuple[str, ...], name: str) -> str:
    # ``isinstance`` first: membership on an ndarray raises raw ``ValueError``
    # (ambiguous truth value) instead of the typed contract error.
    _req(isinstance(val, str) and val in allowed, name)
    return cast(str, val)


def _int(val: Any, name: str) -> int:
    _req_not_duration(val, name)
    _req(not isinstance(val, (bool, np.bool_)), f"{name} bool")
    _req(isinstance(val, (int, np.integer)), f"{name} not int")
    return int(val)


def _f64(val: Any, name: str) -> float:
    _req_not_duration(val, name)
    _req(not isinstance(val, (bool, np.bool_)), f"{name} bool")
    _req(isinstance(val, (int, float, np.integer, np.floating)), f"{name} bad")
    try:
        out = float(val)
    except OverflowError:
        _req(False, f"{name} overflow")
        raise
    _req(math.isfinite(out), f"{name} not finite")
    return 0.0 if out == 0.0 else out


def _check_leaf(x: Any, name: str) -> None:
    _req_not_duration(x, name)
    _req(not isinstance(x, (bool, np.bool_, str, bytes)), f"{name}: bad leaf")
    _req(
        isinstance(x, (int, float, np.number))
        and not isinstance(x, (complex, np.complexfloating)),
        f"{name}: non-real scalar rejected",
    )


def _check_container(val: Any, name: str) -> None:
    """Pre-coercion cycle/depth/leaf scan; np.asarray must never see a cycle."""
    stack: list[tuple[Any, int, frozenset[int]]] = [(val, 0, frozenset())]
    while stack:
        node, depth, active = stack.pop()
        if isinstance(node, (list, tuple)):
            _req(
                id(node) not in active and depth <= _MAX_CONTAINER_DEPTH,
                f"{name}: cyclic or excessively nested container",
            )
            nxt = active | {id(node)}
            stack.extend((item, depth + 1, nxt) for item in node)
        elif isinstance(node, np.ndarray):
            _req(
                not isinstance(node, np.ma.MaskedArray),
                f"{name}: masked array rejected",
            )
            _req(node.dtype != np.bool_, f"{name}: bool dtype")
            _req(node.dtype.kind != "m", f"{name}: timedelta64 dtype rejected")
            if node.dtype == object:
                for item in cast(list[Any], list(node.flat)):
                    _check_leaf(item, name)
            else:
                ok = np.issubdtype(node.dtype, np.number)
                _req(
                    ok and not np.issubdtype(node.dtype, np.complexfloating),
                    f"{name}: real",
                )
        else:
            _check_leaf(node, name)


def _f64_arr(
    val: Any, name: str, ndim: int | None = None, shape: tuple[int, ...] | None = None
) -> np.ndarray:
    _req(val is not None, f"{name} is None")
    _check_container(val, name)
    try:
        arr = np.array(val, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        _req(False, f"{name}: ragged or float64 coercion failed ({exc})")
        raise
    _req(bool(np.all(np.isfinite(arr))), f"{name} not finite")
    _req(ndim is None or arr.ndim == ndim, f"{name} ndim")
    _req(shape is None or arr.shape == shape, f"{name} shape")
    arr = np.where(arr == 0.0, 0.0, arr)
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
        _req(s[-1] <= MAX_MESH_INTERVALS, "mesh_intervals above max")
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


_T = TypeVar("_T")


def _plain_copy(record: Any, cls: type[_T]) -> _T:
    """Rebuild ``record`` as a plain ``cls`` from its raw slot storage.

    Reads go through the base-class slot descriptors, never attribute access,
    so a subclass property cannot intercept, flip, or shadow a field between
    validation and use; construction re-establishes every bound on the copy.
    A slot that was never populated fails closed with the typed contract error.
    """
    values: dict[str, Any] = {}
    for f in fields(cast(Any, cls)):
        desc = cls.__dict__.get(f.name)
        if desc is None or not hasattr(desc, "__get__"):
            _req(False, f"{cls.__name__}: not a slots field {f.name}")
            raise ContinuationContractError(
                "continuation-contract", f"{cls.__name__}: not a slots field {f.name}"
            )
        try:
            values[f.name] = desc.__get__(record, cls)
        except AttributeError:
            _req(False, f"{cls.__name__}: missing slot field {f.name}")
            raise
    return cls(**values)


def _require_valid_policy(policy: object) -> MeshContinuationPolicy:
    """Admit only a policy whose bounds were established by ``__post_init__``."""
    _req(isinstance(policy, MeshContinuationPolicy), "invalid policy")
    # ``isinstance`` proves nothing about the bounds: a subclass may override
    # ``__post_init__`` and skip them, so a plain copy is rebuilt and judged.
    return _plain_copy(policy, MeshContinuationPolicy)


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
        _req(m_n <= MAX_MESH_INTERVALS, "mesh_intervals above max")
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


def _require_valid_rung(rung: object) -> MeshRungReceipt:
    """Admit only a rung whose bounds were established by ``__post_init__``."""
    _req(isinstance(rung, MeshRungReceipt), "ledger entry not MeshRungReceipt")
    return _plain_copy(rung, MeshRungReceipt)


@dataclass(frozen=True, slots=True)
class Stage1ConvergedTrajectory:
    """Validated Stage-1 torque-driven trajectory ready for Stage-2 seeding.

    ``spatial_root_6dof_prefix`` column layout: columns 0-2 are the root
    force-like translation block and columns 3-5 are the root moment-like
    rotation block, followed by intrinsic joint columns from column 6. Under
    a ``y_up_rh`` source frame both root blocks rotate as plain 3-vectors
    under ``ISB_Y_UP_TO_Z_UP_SO3``; the Stage-2 reserve caps key columns
    0-2 to the force cap and columns 3-5 to the moment cap.
    """

    time_s: np.ndarray
    q_rad: np.ndarray
    u_rad_s: np.ndarray
    tau_nm: np.ndarray
    barbell_pos_m: np.ndarray
    source_frame: Literal["y_up_rh", "z_up_rh"]
    rungs: tuple[MeshRungReceipt, ...]
    coordinate_semantics: Literal[
        "z_up_native", "intrinsic_joints_only", "spatial_root_6dof_prefix"
    ] = "z_up_native"

    def __post_init__(self) -> None:
        _req(isinstance(self.rungs, Sequence) and len(self.rungs) >= 1, "rungs")
        rt = tuple(_require_valid_rung(r) for r in tuple(self.rungs))
        _set(self, "rungs", rt)
        _req_str_in(self.source_frame, ("y_up_rh", "z_up_rh"), "bad source_frame")
        t = _f64_arr(self.time_s, "time_s", ndim=1)
        _req(t.shape[0] >= 2 and bool(np.all(np.diff(t) > 0.0)), "bad time_s")
        _req(t.shape[0] == rt[-1].mesh_intervals + 1, "time_s != N1+1")
        q = _f64_arr(self.q_rad, "q_rad", ndim=2)
        _req(q.shape[0] == t.shape[0] and q.shape[1] >= 1, "bad q_rad")
        _req_str_in(
            self.coordinate_semantics,
            ("z_up_native", "intrinsic_joints_only", "spatial_root_6dof_prefix"),
            "bad coordinate_semantics",
        )
        _req(
            not (
                self.source_frame == "y_up_rh"
                and self.coordinate_semantics == "z_up_native"
            ),
            "y_up_rh requires intrinsic_joints_only/spatial_root_6dof_prefix",
        )
        _req(
            self.coordinate_semantics != "spatial_root_6dof_prefix" or q.shape[1] >= 7,
            "spatial_root_6dof_prefix requires >= 7 columns",
        )
        n_n, n_j = q.shape
        _set(self, "time_s", t)
        _set(self, "q_rad", q)
        for attr, cols in (("u_rad_s", n_j), ("tau_nm", n_j), ("barbell_pos_m", 3)):
            _set(self, attr, _f64_arr(getattr(self, attr), attr, shape=(n_n, cols)))


def _require_valid_stage1(stage1: object) -> Stage1ConvergedTrajectory:
    """Admit only a Stage-1 trajectory whose bounds were established."""
    _req(isinstance(stage1, Stage1ConvergedTrajectory), "invalid stage1")
    return _plain_copy(stage1, Stage1ConvergedTrajectory)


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
        _req(n <= MAX_MESH_INTERVALS, "mesh_intervals above max")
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
        _req(
            a.shape[0] == n + 1
            and a.shape[1] >= 1
            and bool(np.all((a >= 0.0) & (a <= 1.0))),
            "act",
        )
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
        _req(
            isinstance(self.frame_id, str)
            and self.frame_id == "z_up_rh"
            and isinstance(self.units, str)
            and self.units == "SI"
            and isinstance(self.manuscript_label, str)
            and self.manuscript_label == "exploratory",
            "exploratory lock",
        )
        cmp_unset = self.stage2_objective is None
        _req(cmp_unset and self.tracked_comparison_rmse_rad is None, "exploratory lock")
        _req(isinstance(self.handoff_sha256, str), "handoff_sha256 not str")
        _req(self.handoff_sha256 == _seal_sha256(_seal_payload(self)), "seal mismatch")


_SEAL_SKIP: Final = frozenset(
    {"handoff_sha256", "stage2_objective", "tracked_comparison_rmse_rad"}
)


def _canonicalize_json_tree(obj: Any, active: frozenset[int] = frozenset()) -> Any:
    if isinstance(obj, dict):
        _req(id(obj) not in active, "cyclic payload")
        nxt = active | {id(obj)}
        return {str(k): _canonicalize_json_tree(v, nxt) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        _req(id(obj) not in active, "cyclic payload")
        nxt = active | {id(obj)}
        return [_canonicalize_json_tree(v, nxt) for v in obj]
    if isinstance(obj, np.ndarray):
        _req(
            obj.dtype != np.bool_
            and np.issubdtype(obj.dtype, np.number)
            and not np.issubdtype(obj.dtype, np.complexfloating),
            "non-real array in payload",
        )
        _req(bool(np.all(np.isfinite(obj))), "non-finite array in payload")
        return np.where(obj == 0.0, 0.0, obj).tolist()
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        _req(math.isfinite(v), "non-finite float in payload")
        return 0.0 if v == 0.0 else v
    _req(isinstance(obj, str) or obj is None, f"unserialisable payload: {type(obj)}")
    return obj


def _seal_payload(src: Any) -> dict[str, Any]:
    """RFC-8259 payload of every sealed bundle field (``src``: bundle or kwargs)."""
    get = src.get if isinstance(src, dict) else lambda k: getattr(src, k)
    out: dict[str, Any] = {}
    for f in fields(Stage2HandoffBundle):
        if f.name not in _SEAL_SKIP:
            out[f.name] = _canonicalize_json_tree(get(f.name))
    return out


def verify_handoff_seal(bundle: Stage2HandoffBundle) -> bool:
    """Recompute the bundle digest; ``False`` (never raises) when it no longer matches."""
    _req(isinstance(bundle, Stage2HandoffBundle), "not a Stage2HandoffBundle")
    try:
        # A subclass may skip __post_init__, shadow a field with a flipping
        # property, or carry a recomputed seal over out-of-bound fields; judge
        # one plain snapshot rebuilt from raw slot storage, never live reads.
        snapshot = _plain_copy(bundle, Stage2HandoffBundle)
        digest = _seal_sha256(_seal_payload(snapshot))
    except (
        ContinuationContractError,
        TypeError,
        ValueError,
        OverflowError,
        RecursionError,
    ):
        # A tampered field that is non-finite or not JSON-serialisable cannot
        # match the seal written at construction: report a mismatch.
        return False
    return isinstance(snapshot.handoff_sha256, str) and hmac.compare_digest(
        snapshot.handoff_sha256, digest
    )


def convert_kinematics_y_up_to_z_up(
    vectors: np.ndarray, *, source_frame: Literal["y_up_rh", "z_up_rh"] = "y_up_rh"
) -> np.ndarray:
    """Convert spatial 3-vectors from ISB ``y_up_rh`` to canonical ``z_up_rh``."""
    _req_str_in(source_frame, ("y_up_rh", "z_up_rh"), "bad source_frame")
    arr = _f64_arr(vectors, "vectors")
    _req(arr.ndim in (1, 2) and arr.shape[-1] == 3 and arr.size > 0, "shape")
    _req(
        float(np.max(np.abs(arr))) <= MAX_KINEMATIC_COORD_ABS,
        "kinematic coordinate magnitude exceeds overflow-safe bound",
    )
    if source_frame == "z_up_rh":
        out = np.array(arr, dtype=np.float64, copy=True)
    else:
        m = ISB_Y_UP_TO_Z_UP_SO3
        out = np.asarray(m @ arr if arr.ndim == 1 else arr @ m.T, dtype=np.float64)
    out.setflags(write=False)
    _ens(out.shape == arr.shape and not out.flags.writeable, "bad output")
    nrm = np.linalg.norm
    orig_norm = nrm(arr, axis=-1)
    rot_norm = nrm(out, axis=-1)
    _ens(
        not bool(
            np.any(np.abs(rot_norm - orig_norm) > 1e-13 * np.maximum(1.0, orig_norm))
        ),
        "SO(3) rotation violated Euclidean norm preservation",
    )
    return out


def validate_continuation_ledger(
    rungs: Sequence[MeshRungReceipt], *, policy: MeshContinuationPolicy
) -> tuple[int, float]:
    """Validate continuation rung receipts against budget and convergence gates."""
    _bgt, _cvg = ContinuationBudgetExceededError, StageHandoffConvergenceError
    # Every bound below is read off ``policy``; only a validated policy is admitted.
    policy = _require_valid_policy(policy)
    _dbc(require, isinstance(rungs, Sequence) and len(rungs) >= 1, "empty", _cvg)
    # Snapshot once, as plain copies: every read below (schedule, sums, final
    # gate) sees the same validated values, so a flipping sequence or a
    # flipping property cannot change the verdict between validation and use.
    seq = tuple(_require_valid_rung(r) for r in tuple(rungs))
    for idx, rung in enumerate(seq):
        _req(rung.mesh_intervals in policy.mesh_intervals, "rung not in pol")
        if idx > 0:
            _req(seq[idx - 1].mesh_intervals < rung.mesh_intervals, "non-inc")
    it, wl = sum(r.iterations for r in seq), sum(r.wall_clock_s for r in seq)
    _dbc(require, it <= policy.max_total_iterations, "iter", _bgt)
    _dbc(require, wl <= policy.max_total_wall_clock_s, "wall", _bgt)
    fin = seq[-1]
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


@dataclass(frozen=True, slots=True)
class _Stage2Inputs:
    """Validated actuation inputs shared by the Stage-2 seed construction."""

    mesh_intervals: int
    cumulative_iterations: int
    cumulative_wall_clock_s: float
    moment_arm_gain_n: np.ndarray
    actuated_rows: slice
    spatial_root: bool
    stage1: Stage1ConvergedTrajectory
    policy: MeshContinuationPolicy


def _resolve_stage2_inputs(
    *,
    stage1: Stage1ConvergedTrajectory,
    policy: MeshContinuationPolicy,
    target_mesh_intervals: int,
    moment_arm_matrix_m: np.ndarray,
    max_isometric_force_n: np.ndarray,
) -> _Stage2Inputs:
    """Validate the handoff inputs and derive the actuation gain matrix."""
    stage1 = _require_valid_stage1(stage1)
    policy = _require_valid_policy(policy)
    tn = _int(target_mesh_intervals, "target_mesh_intervals")
    _req(tn in policy.mesh_intervals and tn >= stage1.rungs[-1].mesh_intervals, "tn")
    it, wl = validate_continuation_ledger(stage1.rungs, policy=policy)
    r_m = _f64_arr(moment_arm_matrix_m, "moment_arm_matrix_m", ndim=2)
    _req(r_m.shape[0] == stage1.q_rad.shape[1] and r_m.shape[1] >= 1, "bad R_m")
    _req(
        float(np.max(np.abs(r_m))) <= MAX_MOMENT_ARM_ABS_M,
        "moment_arm_matrix_m exceeds 1 m ceiling",
    )
    f_m = _f64_arr(
        max_isometric_force_n, "max_isometric_force_n", shape=(r_m.shape[1],)
    )
    _req(
        bool(np.all((f_m > 0.0) & (f_m <= MAX_ISOMETRIC_FORCE_CEILING_N))),
        "max_isometric_force_n outside (0, 5e4] N",
    )
    spatial = stage1.coordinate_semantics == "spatial_root_6dof_prefix"
    if spatial:
        _req(
            bool(np.all(r_m[:6, :] == 0.0)),
            "spatial root rows of moment_arm_matrix_m must be zero",
        )
    act_slice = slice(6, r_m.shape[0]) if spatial else slice(0, r_m.shape[0])
    j_act = r_m.shape[0] - 6 if spatial else r_m.shape[0]
    gain = r_m * f_m[np.newaxis, :]
    _req(
        bool(np.all(np.isfinite(gain)))
        and int(np.linalg.matrix_rank(r_m[act_slice, :])) >= j_act
        and int(np.linalg.matrix_rank(gain[act_slice, :])) >= j_act,
        "moment_arm_matrix_m is rank-deficient on actuated joints",
    )
    return _Stage2Inputs(
        mesh_intervals=tn,
        cumulative_iterations=it,
        cumulative_wall_clock_s=wl,
        moment_arm_gain_n=gain,
        actuated_rows=act_slice,
        spatial_root=spatial,
        stage1=stage1,
        policy=policy,
    )


@dataclass(frozen=True, slots=True)
class _Stage2Seed:
    """Resampled Stage-1 seed trajectories expressed in the z-up contract frame."""

    time_s: np.ndarray
    q_rad: np.ndarray
    u_rad_s: np.ndarray
    tau_nm: np.ndarray
    barbell_pos_z_up_m: np.ndarray


def _resample_stage2_seed(
    stage1: Stage1ConvergedTrajectory, *, spatial_root: bool, mesh_intervals: int
) -> _Stage2Seed:
    """Resample the Stage-1 trajectories onto the Stage-2 mesh and z-up frame."""
    t0, t1 = float(stage1.time_s[0]), float(stage1.time_s[-1])
    td = np.linspace(t0, t1, mesh_intervals + 1, dtype=np.float64)
    td.setflags(write=False)
    src = (stage1.q_rad, stage1.u_rad_s, stage1.tau_nm, stage1.barbell_pos_m)
    qs, us, taus, bar_r = (_resample_f64(stage1.time_s, x, td) for x in src)
    bar_z = convert_kinematics_y_up_to_z_up(bar_r, source_frame=stage1.source_frame)
    if spatial_root and stage1.source_frame == "y_up_rh":
        rotated: list[np.ndarray] = []
        for arr0 in (qs, us, taus):
            arr = np.array(arr0, dtype=np.float64, copy=True)
            arr[:, 0:3] = convert_kinematics_y_up_to_z_up(arr[:, 0:3])
            arr[:, 3:6] = convert_kinematics_y_up_to_z_up(arr[:, 3:6])
            arr.setflags(write=False)
            rotated.append(arr)
        qs, us, taus = rotated
    return _Stage2Seed(
        time_s=td,
        q_rad=qs,
        u_rad_s=us,
        tau_nm=taus,
        barbell_pos_z_up_m=bar_z,
    )


def _check_stage2_reserve_caps(
    reserve: np.ndarray,
    *,
    spatial_root: bool,
    actuated_rows: slice,
    policy: MeshContinuationPolicy,
) -> None:
    """Fail closed when the Stage-1 residual torque exceeds the Stage-2 caps."""
    if spatial_root:
        _dbc(
            require,
            float(np.max(np.abs(reserve[:, :3]))) <= policy.stage2_max_residual_force_n
            and float(np.max(np.abs(reserve[:, 3:6])))
            <= policy.stage2_max_residual_moment_nm,
            "stage2 root reserve exceeds policy cap",
            StageHandoffConvergenceError,
        )
    _dbc(
        require,
        float(np.max(np.abs(reserve[:, actuated_rows])))
        <= policy.stage2_max_residual_moment_nm,
        "stage2 actuated reserve exceeds policy cap",
        StageHandoffConvergenceError,
    )


def build_stage2_initial_guess(
    *,
    stage1: Stage1ConvergedTrajectory,
    policy: MeshContinuationPolicy,
    target_mesh_intervals: int,
    moment_arm_matrix_m: np.ndarray,
    max_isometric_force_n: np.ndarray,
) -> Stage2HandoffBundle:
    """Build a canonical, sealed Stage-2 muscle-driven initial-guess bundle."""
    inp = _resolve_stage2_inputs(
        stage1=stage1,
        policy=policy,
        target_mesh_intervals=target_mesh_intervals,
        moment_arm_matrix_m=moment_arm_matrix_m,
        max_isometric_force_n=max_isometric_force_n,
    )
    seed = _resample_stage2_seed(
        inp.stage1,
        spatial_root=inp.spatial_root,
        mesh_intervals=inp.mesh_intervals,
    )
    gain = inp.moment_arm_gain_n
    a_raw = seed.tau_nm @ np.linalg.pinv(gain).T
    act = np.clip(a_raw, inp.policy.min_activation, 1.0).astype(np.float64)
    exc = np.array(act, dtype=np.float64, copy=True)
    # Torque the clipped muscles cannot produce is carried by the reserve, never dropped.
    res = np.asarray(seed.tau_nm - act @ gain.T, dtype=np.float64)
    _check_stage2_reserve_caps(
        res,
        spatial_root=inp.spatial_root,
        actuated_rows=inp.actuated_rows,
        policy=inp.policy,
    )
    _muscle_torque = act @ gain.T
    _closure_scale = (
        float(max(np.max(np.abs(seed.tau_nm)), np.max(np.abs(_muscle_torque))))
        if seed.tau_nm.size
        else 0.0
    )
    _closure_err = float(np.max(np.abs(_muscle_torque + res - seed.tau_nm)))
    _ens(
        _closure_err <= 1e-11 * _closure_scale,
        "Stage-2 torque decomposition closure failed",
    )
    for arr in (act, exc, res):
        arr.setflags(write=False)
    kw: dict[str, Any] = {
        "mesh_intervals": inp.mesh_intervals,
        "time_s": seed.time_s,
        "q_seed_rad": seed.q_rad,
        "u_seed_rad_s": seed.u_rad_s,
        "excitation_seed": exc,
        "activation_seed": act,
        "reserve_torque_seed_nm": res,
        "barbell_pos_z_up_m": seed.barbell_pos_z_up_m,
        "cumulative_iterations": inp.cumulative_iterations,
        "cumulative_wall_clock_s": inp.cumulative_wall_clock_s,
        "frame_id": "z_up_rh",
        "units": "SI",
        "manuscript_label": "exploratory",
    }
    b = Stage2HandoffBundle(**kw, handoff_sha256=_seal_sha256(_seal_payload(kw)))
    _ens(b.frame_id == "z_up_rh" and b.units == "SI", "meta")
    _ens(b.manuscript_label == "exploratory", "label")
    _ens(b.stage2_objective is None and b.tracked_comparison_rmse_rad is None, "None")
    lo = inp.policy.min_activation
    ok_a = bool(np.all((act >= lo) & (act <= 1.0)))
    ok_e = bool(np.all((exc >= lo) & (exc <= 1.0)))
    _ens(ok_a and ok_e, "bounds")
    return b
