"""Trajectory roll-up consistency auditor for shaft-flex and gravity ledgers.

Issue #15824 (slice 5). A pointwise seven-term acceleration ledger
(``a_act, a_coriolis, a_gravity, a_shaft_elastic, a_shaft_damping,
a_constraint, a_other``) can close at every frame and still drift when it is
integrated over a rollout. This module audits the time-integrated invariants:

* AC-01 per-frame closure and trapezoidal velocity roll-up
  ``sum_i int a_i dt == qd[N-1] - qd[0]``;
* AC-02 ZTCF (drift) + ZVCF (control) integrated additivity;
* AC-03/AC-04 gravity-off and shaft-elastic-off counterfactual isolation,
  ``int (a_full - a_off) dt == int a_term dt``;
* AC-05 damping dissipation, elastic power parity and the work-energy
  roll-up ``Delta(T + V_g + U_shaft) == W_act + W_damp + W_constraint +
  W_other``;
* AC-06 a deterministic SHA-256 receipt over RFC-8259 canonical JSON.

Every violated contract raises :class:`RollupContractError` (fail-closed); a
returned receipt therefore always has ``passed is True``. Checks run
regardless of the global contract level so the audit is safe under
``python -O``. Trapezoidal quadrature is O(dt^2): callers with coarse logs or
stiff shafts must pass ``vel_tol`` / ``energy_tol_j`` scaled to their step.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

SCHEMA_VERSION: str = "shaft-flex-gravity-rollup/1"
FRAME_ID: str = "z_up_rh"
CONTACT_CONVENTIONS: frozenset[str] = frozenset({"frozen_reaction", "resolved_contact"})
POINTWISE_REL_TOL: float = 1e-10
ROLLUP_REL_TOL: float = 1e-10
DAMPING_POWER_TOL_W: float = 1e-14
ELASTIC_POWER_REL_TOL: float = 1e-11

ContactConvention = Literal["frozen_reaction", "resolved_contact"]
F64 = NDArray[np.float64]

_LEDGER_TERMS: tuple[str, ...] = (
    "a_act",
    "a_coriolis",
    "a_gravity",
    "a_shaft_elastic",
    "a_shaft_damping",
    "a_constraint",
    "a_other",
)
_MATRIX_FIELDS: tuple[str, ...] = (
    "qd_traj",
    "a_full",
    *_LEDGER_TERMS,
    "a_ztcf",
    "a_zvcf",
    "a_gravity_off",
    "a_shaft_elastic_off",
)
_SERIES_FIELDS: tuple[str, ...] = (
    "ke_j",
    "vg_j",
    "u_shaft_j",
    "p_act_w",
    "p_elastic_w",
    "u_shaft_dot_w",
    "p_damping_w",
    "p_constraint_w",
    "p_other_w",
)
_WORK_FIELDS: tuple[str, ...] = (
    "p_act_w",
    "p_damping_w",
    "p_constraint_w",
    "p_other_w",
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class RollupContractError(ValueError):
    """Fail-closed error for shaft-flex/gravity roll-up contract violations."""


@dataclass(frozen=True, slots=True)
class RollupLedgerInput:
    """One rollout: SI float64 trajectories sampled on ``timestamps_s``.

    Matrix fields have shape ``(N, nv)``; energy/power series have shape
    ``(N,)``. Arrays are read, never mutated.
    """

    timestamps_s: F64
    qd_traj: F64
    a_full: F64
    a_act: F64
    a_coriolis: F64
    a_gravity: F64
    a_shaft_elastic: F64
    a_shaft_damping: F64
    a_constraint: F64
    a_other: F64
    a_ztcf: F64
    a_zvcf: F64
    a_gravity_off: F64
    a_shaft_elastic_off: F64
    ke_j: F64
    vg_j: F64
    u_shaft_j: F64
    p_act_w: F64
    p_elastic_w: F64
    u_shaft_dot_w: F64
    p_damping_w: F64
    p_constraint_w: F64
    p_other_w: F64
    frame_id: str = FRAME_ID
    contact_convention: ContactConvention = "frozen_reaction"


@dataclass(frozen=True, slots=True)
class RollupConsistencyReceiptV1:
    """Immutable audit receipt; ``receipt_sha256`` seals every other field."""

    schema_version: str
    passed: bool
    n_frames: int
    n_dof: int
    max_pointwise_closure_rel: float
    vel_rollup_err_inf: float
    zvcf_ztcf_rollup_err_inf: float
    gravity_cf_rollup_err_inf: float
    shaft_elastic_cf_rollup_err_inf: float
    max_elastic_power_err_w: float
    max_damping_power_w: float
    energy_rollup_err_j: float
    delta_vg_j: float
    receipt_sha256: str


def _require(condition: bool, message: str) -> None:
    """Raise :class:`RollupContractError` unless ``condition`` holds."""
    if not condition:
        raise RollupContractError(message)


def _strict_f64(raw: object, name: str, ndim: int) -> F64:
    """Reject bool/non-finite input *before* coercion; return a float64 copy."""
    _require(not isinstance(raw, (bool, np.bool_)), f"{name}: bool is not numeric")
    arr = np.asarray(raw)
    _require(arr.dtype != np.bool_, f"{name}: bool array is not numeric")
    _require(arr.dtype.kind in "iuf", f"{name}: dtype {arr.dtype} is not real")
    _require(arr.ndim == ndim, f"{name}: expected ndim {ndim}, got {arr.ndim}")
    out = np.array(arr, dtype=np.float64, copy=True)
    _require(bool(np.all(np.isfinite(out))), f"{name}: contains NaN or Inf")
    return out


def _strict_tol(raw: object, name: str) -> float:
    """Require a finite, strictly positive, non-bool real tolerance."""
    _require(
        isinstance(raw, (int, float)) and not isinstance(raw, bool),
        f"{name}: must be a real number",
    )
    value = float(raw)  # type: ignore[arg-type]
    _require(math.isfinite(value) and value > 0.0, f"{name}: must be finite and > 0")
    return value


def _trapz(y: F64, t: F64) -> F64:
    """Trapezoidal integral of ``y`` over axis 0 on the (non-uniform) grid ``t``."""
    dt = np.diff(t).reshape((-1,) + (1,) * (y.ndim - 1))
    return np.asarray(np.sum(0.5 * (y[1:] + y[:-1]) * dt, axis=0), dtype=np.float64)


def _inf(x: F64) -> float:
    return float(np.max(np.abs(x)))


def _check(err: float, bound: float, label: str) -> float:
    """Fail closed when ``err`` exceeds ``bound``; return ``err``."""
    _require(err <= bound, f"{label}: error {err:.3e} exceeds bound {bound:.3e}")
    return err


def _coerce(inp: RollupLedgerInput) -> dict[str, F64]:
    """Validate frame, convention, grid and shapes (DBC-RU-PRE-01/02)."""
    _require(inp.frame_id == FRAME_ID, f"frame_id must be {FRAME_ID!r}")
    _require(
        inp.contact_convention in CONTACT_CONVENTIONS,
        f"contact_convention must be one of {sorted(CONTACT_CONVENTIONS)}",
    )
    t = _strict_f64(inp.timestamps_s, "timestamps_s", 1)
    _require(t.shape[0] >= 2, "timestamps_s: need at least 2 frames")
    _require(bool(np.all(np.diff(t) > 0.0)), "timestamps_s: must strictly increase")
    arrays = {"timestamps_s": t}
    for name in _MATRIX_FIELDS:
        arrays[name] = _strict_f64(getattr(inp, name), name, 2)
    for name in _SERIES_FIELDS:
        arrays[name] = _strict_f64(getattr(inp, name), name, 1)
    shape = arrays["a_full"].shape
    _require(shape[0] == t.shape[0] and shape[1] >= 1, "a_full: shape must be (N, nv)")
    for name in _MATRIX_FIELDS:
        _require(arrays[name].shape == shape, f"{name}: shape must be {shape}")
    for name in _SERIES_FIELDS:
        _require(arrays[name].shape == t.shape, f"{name}: shape must be {t.shape}")
    return arrays


def _seal_receipt_sha256(payload: dict[str, object]) -> str:
    """SHA-256 over RFC-8259 canonical JSON (sorted keys, no NaN)."""
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _acceleration_metrics(a: dict[str, F64]) -> dict[str, float]:
    """AC-01..AC-04 pointwise and integrated acceleration roll-ups."""
    t = a["timestamps_s"]
    full = a["a_full"]
    ledger_sum = np.sum([a[name] for name in _LEDGER_TERMS], axis=0)
    gap = np.linalg.norm(ledger_sum - full, axis=1)
    scale = np.maximum(1.0, np.linalg.norm(full, axis=1))
    pointwise = _check(
        float(np.max(gap / scale)), POINTWISE_REL_TOL, "pointwise_closure"
    )
    int_full = _trapz(full, t)
    vel = _inf(_trapz(ledger_sum, t) - (a["qd_traj"][-1] - a["qd_traj"][0]))
    split = _inf(_trapz(a["a_ztcf"], t) + _trapz(a["a_zvcf"], t) - int_full)
    split_bound = ROLLUP_REL_TOL * max(1.0, _inf(int_full))
    metrics = {
        "max_pointwise_closure_rel": pointwise,
        "vel_rollup_err_inf": vel,
        "zvcf_ztcf_rollup_err_inf": _check(split, split_bound, "zvcf_ztcf_rollup"),
    }
    for term, off, label in (
        ("a_gravity", "a_gravity_off", "gravity_cf_rollup"),
        ("a_shaft_elastic", "a_shaft_elastic_off", "shaft_elastic_cf_rollup"),
    ):
        int_term = _trapz(a[term], t)
        err = _inf(_trapz(full - a[off], t) - int_term)
        bound = ROLLUP_REL_TOL * max(1.0, _inf(int_term))
        metrics[f"{label}_err_inf"] = _check(err, bound, label)
    return metrics


def _energy_metrics(a: dict[str, F64], energy_tol_j: float) -> dict[str, float]:
    """AC-05 dissipation, elastic power parity and work-energy roll-up."""
    p_damp = float(np.max(a["p_damping_w"]))
    _check(p_damp, DAMPING_POWER_TOL_W, "p_damping_w dissipation")
    u_dot = a["u_shaft_dot_w"]
    parity = np.abs(a["p_elastic_w"] + u_dot) / np.maximum(1.0, np.abs(u_dot))
    _check(float(np.max(parity)), ELASTIC_POWER_REL_TOL, "elastic_power parity")
    energy = a["ke_j"] + a["vg_j"] + a["u_shaft_j"]
    work = float(
        _trapz(np.sum([a[n] for n in _WORK_FIELDS], axis=0), a["timestamps_s"])
    )
    err = abs(float(energy[-1] - energy[0]) - work)
    return {
        "max_elastic_power_err_w": _inf(a["p_elastic_w"] + u_dot),
        "max_damping_power_w": p_damp,
        "energy_rollup_err_j": _check(err, energy_tol_j, "energy_rollup"),
        "delta_vg_j": float(a["vg_j"][-1] - a["vg_j"][0]),
    }


def audit_shaft_flex_gravity_rollup(
    inp: RollupLedgerInput, *, vel_tol: float = 1e-6, energy_tol_j: float = 1e-6
) -> RollupConsistencyReceiptV1:
    """Audit trajectory roll-up consistency of a shaft-flex/gravity ledger.

    Preconditions: see module docstring and :func:`_coerce`; violations raise
    :class:`RollupContractError`.
    Postconditions: the returned receipt has ``passed is True``, every metric
    within its bound, and a 64-hex ``receipt_sha256`` that is bit-identical
    for identical inputs. Caller arrays are never mutated.
    """
    vel_tol = _strict_tol(vel_tol, "vel_tol")
    energy_tol_j = _strict_tol(energy_tol_j, "energy_tol_j")
    arrays = _coerce(inp)
    metrics = _acceleration_metrics(arrays)
    _check(metrics["vel_rollup_err_inf"], vel_tol, "vel_rollup")
    metrics.update(_energy_metrics(arrays, energy_tol_j))
    n_frames, n_dof = arrays["a_full"].shape
    body: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "passed": True,
        "n_frames": int(n_frames),
        "n_dof": int(n_dof),
        # ``+ 0.0`` normalises -0.0 to +0.0 so the digest is sign-stable.
        **{key: float(value) + 0.0 for key, value in metrics.items()},
    }
    sealed = {**body, "frame_id": inp.frame_id, "tolerances": [vel_tol, energy_tol_j]}
    sealed["contact_convention"] = inp.contact_convention
    digest = _seal_receipt_sha256(sealed)
    _require(bool(_SHA256_RE.match(digest)), "receipt_sha256: not 64 lowercase hex")
    return RollupConsistencyReceiptV1(**body, receipt_sha256=digest)  # type: ignore[arg-type]


__all__ = [
    "CONTACT_CONVENTIONS",
    "FRAME_ID",
    "SCHEMA_VERSION",
    "ContactConvention",
    "RollupConsistencyReceiptV1",
    "RollupContractError",
    "RollupLedgerInput",
    "audit_shaft_flex_gravity_rollup",
]
