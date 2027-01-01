"""Evidence-gated forward-dynamics anchor contract (UpstreamDrift#14918).

Admits the Stage 1 anchor tuple (q, v, a, tau, lambda) under the preserved
G1/G2/G3 acceptance locks; admission is fail-closed via typed
:class:`AnchorContractError` subclasses (no silent gate downgrades).
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from dataclasses import dataclass, replace
from typing import Any, Mapping

import numpy as np

from src.shared.python.contracts import ContractViolationError, ensure, require

SCHEMA_VERSION = "stage1-admitted-anchor/1"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
BUFFER_NAMES = ("t_s", "q", "v", "a", "tau", "lam")
STATE_NAMES = ("q", "v", "a", "tau", "lam")
MM_PER_M = 1.0e3


class AnchorContractError(ValueError):
    """Base failure for any Stage 1 anchor contract violation."""


class AnchorShapeOrClockError(AnchorContractError):
    """Dimensions, monotonicity, or clock-rate agreement violated."""


class QuaternionManifoldError(AnchorContractError):
    """Quaternion order, unit-norm, or hemisphere-continuity violated."""


class KinematicConsistencyError(AnchorContractError):
    """q-only fit detected: qdot != N(q) v on the declared manifold."""


class DynamicInfeasibilityError(AnchorContractError):
    """Dynamic closure, contact, COP, or solver-stagnation gate violated."""


class AcceptanceGateViolationError(AnchorContractError):
    """G1/G2/G3 horizon lock or marker-observability gate violated."""


_SHAPE = AnchorShapeOrClockError
_QUAT = QuaternionManifoldError
_KIN = KinematicConsistencyError
_DYN = DynamicInfeasibilityError
_GATE = AcceptanceGateViolationError
_BASE = AnchorContractError

# acceptance.py horizon locks, metres; G1/G2/G3 must never collapse into one.
LOCKED_GATES_M = {
    "g1_whole_rmse_m": 0.025,
    "g1_early_rmse_m": 0.012,
    "g1_terminal_rmse_m": 0.035,
    "g1_club_rmse_m": 0.060,
    "g2_whole_rmse_m": 0.040,
    "g3_whole_driver_rmse_m": 0.060,
    "g3_whole_iron_rmse_m": 0.095,
}


def _pre(condition: bool, message: str, error: type[Exception]) -> None:
    """Route a DbC precondition failure through the typed anchor hierarchy."""
    try:
        require(bool(condition), message)
    except ContractViolationError as exc:
        raise error(str(exc)) from exc


def _as_float64(name: str, raw: Any) -> np.ndarray:
    """Reject bool and non-finite input strictly before any float64 coercion."""
    _pre(not isinstance(raw, (bool, np.bool_)), f"{name}: bool rejected", _BASE)
    arr = np.asarray(raw)
    _pre(arr.dtype.kind in "fiu", f"{name}: float64 array required", _BASE)
    _pre(bool(np.all(np.isfinite(arr))), f"{name}: NaN or +/-Inf sample", _BASE)
    return np.ascontiguousarray(arr, dtype=np.float64)


def _metric(metrics: Mapping[str, Any], key: str, error: type[Exception]) -> float:
    _pre(key in metrics, f"metrics[{key!r}] missing", error)
    arr = _as_float64(f"metrics[{key!r}]", metrics[key])
    _pre(arr.size == 1, f"metrics[{key!r}] must be scalar", error)
    return float(arr.reshape(()))


@dataclass(frozen=True, slots=True)
class AnchorAdmissionConfig:
    """Non-gate admission knobs; horizon locks are not configurable here."""

    eps_quaternion_norm: float = 1.0e-6
    kinematic_tol: float = 1.0e-3
    max_closure_residual: float = 1.0e-6
    max_solver_step_norm: float = 1.0e-2
    min_marker_fraction: float = 0.5


@dataclass(frozen=True, slots=True)
class AnchorProvenance:
    """Immutable provenance record bound into every admitted anchor.

    ``evidence_gate_13777_passed`` and ``promotion_gate_12320_passed`` are
    caller-asserted booleans: admission only requires them to be ``True`` and
    does not independently re-verify the upstream gate evidence, so the
    evidence-gated admission is exactly as strong as the caller.
    """

    capture_id: str
    horizon_gate_id: str
    club_type: str
    engine_id: str
    model_sha256: str
    clock_hz: float
    quaternion_order: str = "wxyz"
    schema_version: str = SCHEMA_VERSION
    evidence_gate_13777_passed: bool = False
    promotion_gate_12320_passed: bool = False
    canonical_sha256: str = ""


@dataclass(frozen=True, slots=True)
class AdmittedAnchor:
    """Sealed (q, v, a, tau, lambda) trajectory; buffers are write-protected."""

    provenance: AnchorProvenance
    t_s: np.ndarray
    q: np.ndarray
    v: np.ndarray
    a: np.ndarray
    tau: np.ndarray
    lam: np.ndarray
    quat_slices: tuple[tuple[int, int], ...]


def verify_horizon_gates_preserved(gates: Any = None) -> None:
    """Fail closed if the acceptance.py G1/G2/G3 locks drifted or collapsed."""
    from src.shared.python.motion_matching.acceptance import AcceptanceGates

    g = AcceptanceGates() if gates is None else gates
    for attr, expected in LOCKED_GATES_M.items():
        drift = abs(float(getattr(g, attr)) - expected)
        _pre(drift < 1.0e-12, f"acceptance lock {attr} altered", _GATE)


def _rmse_locks(p: AnchorProvenance) -> tuple[tuple[str, str], ...]:
    """(metric key, AcceptanceGates attribute) pairs locked for this horizon."""
    if p.horizon_gate_id == "G1":
        return (
            ("whole_rmse_mm", "g1_whole_rmse_m"),
            ("early_rmse_mm", "g1_early_rmse_m"),
            ("terminal_rmse_mm", "g1_terminal_rmse_m"),
            ("club_rmse_mm", "g1_club_rmse_m"),
        )
    if p.horizon_gate_id == "G2":
        return (("whole_rmse_mm", "g2_whole_rmse_m"),)
    whole = (
        "g3_whole_iron_rmse_m" if p.club_type == "iron" else "g3_whole_driver_rmse_m"
    )
    return (("whole_rmse_mm", whole),)


def _quat_kinematic_map_wxyz(quat: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Vectorised qdot = 0.5 * q (x) [0, omega] for scalar-first wxyz input."""
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    ox, oy, oz = omega[:, 0], omega[:, 1], omega[:, 2]
    parts = (
        -(x * ox + y * oy + z * oz),
        w * ox + y * oz - z * oy,
        w * oy + z * ox - x * oz,
        w * oz + x * oy - y * ox,
    )
    return 0.5 * np.stack(parts, axis=1)


def _check_provenance(p: AnchorProvenance) -> None:
    """Validate provenance fields and upstream gate flags."""
    cid = p.capture_id
    bare = bool(
        isinstance(cid, str)
        and cid
        and ".c3d" not in cid
        and "/" not in cid
        and "\\" not in cid
    )
    _pre(p.schema_version == SCHEMA_VERSION, "schema_version mismatch", _BASE)
    _pre(bare, "capture_id must be a bare id, never a raw path", _BASE)
    _pre(p.horizon_gate_id in ("G1", "G2", "G3"), "unknown horizon_gate_id", _BASE)
    _pre(p.club_type in ("driver", "iron"), "club_type must be driver or iron", _BASE)
    _pre(
        isinstance(p.engine_id, str) and bool(p.engine_id), "engine_id required", _BASE
    )
    _pre(
        HEX64.match(p.model_sha256) is not None,
        "model_sha256 must be 64-char hex",
        _BASE,
    )
    _pre(p.evidence_gate_13777_passed, "evidence gate #13777 not passed", _BASE)
    _pre(p.promotion_gate_12320_passed, "promotion gate #12320 not passed", _BASE)


def _check_shapes_and_clock(b: Mapping[str, np.ndarray], p: AnchorProvenance) -> None:
    """Validate buffer dimensions, uniform monotonic clock, and clock_hz."""
    t_s, v, a, tau = b["t_s"], b["v"], b["a"], b["tau"]
    _pre(t_s.ndim == 1 and len(t_s) >= 2, "t_s must be 1-D with >= 2 samples", _SHAPE)
    rows_ok = all(b[n].ndim == 2 and b[n].shape[0] == len(t_s) for n in STATE_NAMES)
    cols_ok = all(b[n].ndim == 2 and b[n].shape[1] >= 1 for n in STATE_NAMES)
    nv = v.shape[1] if v.ndim == 2 else -1
    dims_ok = rows_ok and cols_ok and a.shape[1] == tau.shape[1] == nv
    steps = np.diff(t_s) if t_s.ndim == 1 else np.array([0.0, -1.0])
    dt = float(np.median(steps))
    mono = bool(np.all(steps > 0.0))
    unif = dt > 0.0 and bool(np.all(np.abs(steps - dt) <= 1.0e-9 * dt))
    hz = p.clock_hz > 0.0 and abs(p.clock_hz - 1.0 / dt) <= 1.0e-9 * p.clock_hz
    _pre(dims_ok, "state arrays must be shaped (T, n) with a/tau at nv", _SHAPE)
    _pre(mono and unif, "clock must be strictly monotonic and uniform", _SHAPE)
    _pre(hz, "clock_hz must match 1/dt of the timestamps", _SHAPE)


def _check_quaternion_and_kinematics(
    b: Mapping[str, np.ndarray],
    slices: tuple[tuple[int, int], ...],
    p: AnchorProvenance,
    cfg: AnchorAdmissionConfig,
) -> None:
    """Validate wxyz unit-quaternion manifold and qdot = N(q)v consistency."""
    t_s, q, v = b["t_s"], b["q"], b["v"]
    _pre(p.quaternion_order == "wxyz", "scalar-first wxyz order pinned", _QUAT)
    _pre(bool(slices), "at least one quaternion slice required", _QUAT)
    tol = cfg.eps_quaternion_norm
    for start, stop in slices:
        block = q[:, start:stop]
        window = stop - start == 4 and 0 <= start <= stop <= q.shape[1]
        _pre(window, "quaternion slices must be 4-wide in-window", _QUAT)
        drift = float(np.max(np.abs(np.linalg.norm(block, axis=1) - 1.0)))
        _pre(drift <= tol, f"unit-quaternion manifold broken ({drift:g})", _QUAT)
        dots = np.einsum("ij,ij->i", block[:-1], block[1:])
        _pre(float(np.min(dots)) >= -tol, "hemisphere continuity broken", _QUAT)

    k_tol = cfg.kinematic_tol
    covered = {c for st, sp in slices for c in range(st, sp)}
    free_q = [c for c in range(q.shape[1]) if c not in covered]
    _pre(
        v.shape[1] == 3 * len(slices) + len(free_q),
        "nv must pair all q columns",
        _SHAPE,
    )
    qd = (q[2:] - q[:-2]) / (t_s[2:] - t_s[:-2])[:, None]
    omega = v[1:-1, : 3 * len(slices)]
    for idx, (start, stop) in enumerate(slices):
        cols = slice(3 * idx, 3 * idx + 3)
        mapped = _quat_kinematic_map_wxyz(q[1:-1, start:stop], omega[:, cols])
        defect = float(np.max(np.abs(qd[:, start:stop] - mapped)))
        _pre(
            defect <= k_tol, f"kinematic map violated on slice {idx} ({defect:g})", _KIN
        )
    if free_q:
        defect = float(np.max(np.abs(qd[:, free_q] - v[1:-1, 3 * len(slices) :])))
        _pre(defect <= k_tol, f"q-only fit on free columns ({defect:g})", _KIN)


def _check_dynamics_and_gates(
    lam: np.ndarray,
    p: AnchorProvenance,
    metrics: Mapping[str, Any],
    cfg: AnchorAdmissionConfig,
) -> None:
    """Validate dynamic feasibility and preserved G1/G2/G3 acceptance locks."""
    from src.shared.python.motion_matching.acceptance import AcceptanceGates

    residual = _metric(metrics, "max_dynamic_closure_residual", _DYN)
    cop = _metric(metrics, "cop_margin_m", _DYN)
    step = _metric(metrics, "solver_step_norm", _DYN)
    _pre(float(np.min(lam)) >= 0.0, "contact load must be non-negative", _DYN)
    _pre(residual <= cfg.max_closure_residual, "closure residual exceeds limit", _DYN)
    _pre(cop >= 0.0, "COP outside support hull", _DYN)
    _pre(
        str(metrics.get("solver_status")) == "CONVERGED",
        "solver status not CONVERGED",
        _DYN,
    )
    _pre(0.0 < step <= cfg.max_solver_step_norm, "stagnation labelled converged", _DYN)

    verify_horizon_gates_preserved()
    gates = AcceptanceGates()
    for key, attr in _rmse_locks(p):
        measured = _metric(metrics, key, _GATE)
        limit_mm = float(getattr(gates, attr)) * MM_PER_M
        label = f"{p.horizon_gate_id} lock {key} {measured:g} > {limit_mm:g} mm"
        _pre(measured <= limit_mm, label, _GATE)
    observed = _metric(metrics, "observed_marker_fraction", _GATE)
    _pre(observed >= cfg.min_marker_fraction, "empty or unobserved markers", _GATE)


def _check_anchor(
    b: Mapping[str, np.ndarray],
    slices: tuple[tuple[int, int], ...],
    p: AnchorProvenance,
    metrics: Mapping[str, Any],
    cfg: AnchorAdmissionConfig,
) -> None:
    """Evaluate every DBC-14918-PRE gate in order; fail closed with typed errors."""
    _check_provenance(p)
    _check_shapes_and_clock(b, p)
    _check_quaternion_and_kinematics(b, slices, p, cfg)
    _check_dynamics_and_gates(b["lam"], p, metrics, cfg)


def _canonical_digest(p: AnchorProvenance, buffers: Mapping[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    names = [f.name for f in dataclasses.fields(p) if f.name != "canonical_sha256"]
    for key in sorted(names):
        digest.update(f"{key}={getattr(p, key)!r}\n".encode())
    for name in BUFFER_NAMES:
        normalised = np.ascontiguousarray(buffers[name] + 0.0, dtype="<f8")
        digest.update(name.encode())
        digest.update(normalised.tobytes(order="C"))
    return digest.hexdigest()


def _seal(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, dtype=np.float64, copy=True)
    out.flags.writeable = False
    return out


def admit_forward_dynamics_anchor(
    *,
    provenance: AnchorProvenance,
    buffers: Mapping[str, Any],
    quat_slices: Any,
    metrics: Mapping[str, Any],
    config: AnchorAdmissionConfig | None = None,
) -> AdmittedAnchor:
    """Admit a forward-dynamics anchor or fail closed with a typed error."""
    cfg = AnchorAdmissionConfig() if config is None else config
    for name in BUFFER_NAMES:
        _pre(name in buffers, f"buffers[{name!r}] missing", _BASE)
    sealed_buffers = {n: _as_float64(n, buffers[n]) for n in BUFFER_NAMES}
    slices = tuple((int(pair[0]), int(pair[1])) for pair in quat_slices)
    _check_anchor(sealed_buffers, slices, provenance, metrics, cfg)
    sealed = replace(
        provenance, canonical_sha256=_canonical_digest(provenance, sealed_buffers)
    )
    anchor = AdmittedAnchor(
        provenance=sealed,
        quat_slices=slices,
        **{n: _seal(sealed_buffers[n]) for n in BUFFER_NAMES},
    )
    sealed_ok = all(not getattr(anchor, n).flags.writeable for n in BUFFER_NAMES)
    try:
        ensure(sealed_ok, "anchor buffers must be sealed non-writeable")
    except ContractViolationError as exc:
        raise AnchorContractError(str(exc)) from exc
    return anchor
