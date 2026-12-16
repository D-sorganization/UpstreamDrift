"""Non-widening residual tolerance gate for kinetic-match bundles (#15685).

A kinetic match tracks a kinematic best match in forward dynamics and is
*one* solution in the closed-loop null space. This module audits the
per-frame residuals such a solution reports — joint torques, grip force,
root (pelvis) residual wrench, Newton-Euler closure and ground contact —
against canonical ceilings that callers may tighten but never widen.

Units are SI (m, s, rad, N, N m) in a right-handed Z-up frame. Every
numeric input is inspected before coercion: booleans, objects, complex
values, NaN and infinities are rejected, never silently cast.

Postconditions of :func:`evaluate_kinetic_residuals`:

* ``verdict == "PASS"`` exactly when ``reasons == ()``;
* every reported scalar is finite and non-negative;
* ``receipt_sha256`` is 64 lowercase hex characters of the canonical
  (sorted-key, ``allow_nan=False``, ``-0.0 -> 0.0``) JSON payload;
* caller arrays are never mutated.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, fields
from typing import Any, Literal

import numpy as np

from src.shared.python.contracts import ensure

SCHEMA_VERSION: str = "kinetic-residual-contract/1"
ALLOWED_ENGINES: frozenset[str] = frozenset({"mujoco", "pinocchio", "drake", "opensim"})
COORDINATE_FRAME: str = "z_up_rh"
UNITS: str = "SI"
#: Normal-force floor below which a loaded contact is treated as pulling.
TENSILE_CONTACT_TOL_N: float = 1e-12
MAX_FRICTION_COEFF: float = 2.0

#: Canonical ceilings. The first three mirror ``src/config/kinetic_match.json``
#: (a unit test pins them against that file so the two cannot drift).
CANONICAL_CEILINGS: dict[str, float] = {
    "root_force_limit_n": 50.0,
    "root_moment_limit_nm": 35.0,
    "max_joint_torque_nm": 500.0,
    "max_grip_force_n": 1500.0,
    "newton_euler_closure_nm": 1e-10,
    "friction_cone_tol_n": 1e-11,
    "unloaded_contact_tol_n": 1e-12,
}


class KineticResidualContractError(ValueError):
    """A kinetic-match residual audit failed or was misused."""


class ResidualHygieneError(KineticResidualContractError):
    """An input series is malformed (type, finiteness, shape, frame, units)."""


class ToleranceWideningError(KineticResidualContractError):
    """A tolerance was set above its canonical ceiling."""


def _require_real_scalar(value: object, name: str) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise KineticResidualContractError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise KineticResidualContractError(f"{name} must be finite and > 0")
    return number


@dataclass(frozen=True, slots=True)
class KineticResidualToleranceContract:
    """Tolerances for the residual gate; tighten only, never widen."""

    root_force_limit_n: float = CANONICAL_CEILINGS["root_force_limit_n"]
    root_moment_limit_nm: float = CANONICAL_CEILINGS["root_moment_limit_nm"]
    max_joint_torque_nm: float = CANONICAL_CEILINGS["max_joint_torque_nm"]
    max_grip_force_n: float = CANONICAL_CEILINGS["max_grip_force_n"]
    newton_euler_closure_nm: float = CANONICAL_CEILINGS["newton_euler_closure_nm"]
    friction_cone_tol_n: float = CANONICAL_CEILINGS["friction_cone_tol_n"]
    unloaded_contact_tol_n: float = CANONICAL_CEILINGS["unloaded_contact_tol_n"]
    friction_coeff: float = 0.8

    def __post_init__(self) -> None:
        for name, ceiling in CANONICAL_CEILINGS.items():
            limit = _require_real_scalar(getattr(self, name), name)
            if limit > ceiling:
                raise ToleranceWideningError(
                    f"{name}={limit!r} widens its canonical ceiling {ceiling!r}"
                )
        mu = _require_real_scalar(self.friction_coeff, "friction_coeff")
        if mu > MAX_FRICTION_COEFF:
            raise KineticResidualContractError(
                f"friction_coeff must be <= {MAX_FRICTION_COEFF}"
            )


@dataclass(frozen=True, slots=True)
class KineticResidualSeries:
    """Per-frame residual series of one kinetic match (leading axis = frame)."""

    timestamps_s: np.ndarray
    newton_euler_residual_nm: np.ndarray
    root_force_residual_n: np.ndarray
    root_moment_residual_nm: np.ndarray
    joint_torques_nm: np.ndarray
    grip_force_n: np.ndarray
    ground_reaction_force_n: np.ndarray
    contact_admitted: np.ndarray
    impact_window_mask: np.ndarray
    engine_id: str
    coordinate_frame: str = COORDINATE_FRAME
    units: str = UNITS


@dataclass(frozen=True, slots=True)
class KineticResidualVerdictV1:
    """Immutable verdict with a canonical SHA-256 receipt."""

    schema_version: str
    engine_id: str
    verdict: Literal["PASS", "FAIL"]
    reasons: tuple[str, ...]
    peak_root_force_outside_impact_n: float
    peak_root_moment_outside_impact_nm: float
    peak_joint_torque_nm: float
    peak_grip_force_n: float
    max_newton_euler_residual_nm: float
    max_friction_cone_violation_n: float
    max_unloaded_contact_force_n: float
    receipt_sha256: str

    def payload(self) -> dict[str, Any]:
        """Return the hashed payload (every field except the receipt)."""
        return {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name != "receipt_sha256"
        }

    def to_canonical_json(self) -> str:
        """Return the RFC-8259 canonical JSON the receipt is computed over."""
        return _canonical_json(self.payload())


def _normalize(value: Any) -> Any:
    if isinstance(value, float):
        return value + 0.0  # -0.0 -> 0.0
    if isinstance(value, tuple | list):
        return [_normalize(v) for v in value]
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in value.items()}
    return value


def _canonical_json(payload: dict[str, Any]) -> str:
    return json.dumps(
        _normalize(payload), sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _seal_verdict_sha256(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _as_clean_float64(raw: object, name: str, ndim: int) -> np.ndarray:
    """Inspect ``raw`` before coercion and return a finite float64 copy."""
    probe = np.asarray(raw)
    if probe.dtype.kind not in "iuf":
        raise ResidualHygieneError(f"{name} must be real-valued, got {probe.dtype}")
    if probe.ndim != ndim:
        raise ResidualHygieneError(f"{name} must be {ndim}-D, got {probe.ndim}-D")
    values = np.array(probe, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(values)):
        raise ResidualHygieneError(f"{name} contains NaN or infinity")
    return values


def _as_mask(raw: object, name: str, n_frames: int) -> np.ndarray:
    probe = np.asarray(raw)
    if probe.dtype != np.bool_ or probe.shape != (n_frames,):
        raise ResidualHygieneError(f"{name} must be a bool array of shape (T,)")
    return probe.copy()


_SERIES_FIELDS: tuple[str, ...] = (
    "newton_euler_residual_nm",
    "root_force_residual_n",
    "root_moment_residual_nm",
    "joint_torques_nm",
    "grip_force_n",
    "ground_reaction_force_n",
)
_VECTOR3_FIELDS: frozenset[str] = frozenset(
    {"root_force_residual_n", "root_moment_residual_nm", "ground_reaction_force_n"}
)


def _clean_inputs(series: KineticResidualSeries) -> dict[str, np.ndarray]:
    """Validate labels, timeline, shapes and masks; return float64 copies."""
    if series.coordinate_frame != COORDINATE_FRAME:
        raise ResidualHygieneError(f"coordinate_frame must be {COORDINATE_FRAME!r}")
    if series.units != UNITS:
        raise ResidualHygieneError(f"units must be {UNITS!r}")
    if series.engine_id not in ALLOWED_ENGINES:
        raise ResidualHygieneError(
            f"engine_id must be one of {sorted(ALLOWED_ENGINES)}"
        )
    t = _as_clean_float64(series.timestamps_s, "timestamps_s", 1)
    if t.size < 2 or not np.all(np.diff(t) > 0.0):
        raise ResidualHygieneError("timestamps_s must hold >= 2 increasing samples")
    clean = {"timestamps_s": t}
    for name in _SERIES_FIELDS:
        arr = _as_clean_float64(getattr(series, name), name, 2)
        width_ok = arr.shape[1] == 3 if name in _VECTOR3_FIELDS else arr.shape[1] > 0
        if arr.shape[0] != t.size or not width_ok:
            raise ResidualHygieneError(f"{name} has shape {arr.shape}; T={t.size}")
        clean[name] = arr
    for name in ("contact_admitted", "impact_window_mask"):
        clean[name] = _as_mask(getattr(series, name), name, t.size)
    if np.all(clean["impact_window_mask"]):
        raise ResidualHygieneError("impact_window_mask may not cover every frame")
    return clean


def _peak(values: np.ndarray) -> float:
    return float(np.max(values)) if values.size else 0.0


def _compute_contact_violations(
    grf: np.ndarray, admitted: np.ndarray, mu: float
) -> tuple[float, float, bool]:
    """Return (max cone violation, max unloaded force, tensile contact)."""
    unloaded = np.linalg.norm(grf[~admitted], axis=1)
    loaded = grf[admitted]
    tangential = np.hypot(loaded[:, 0], loaded[:, 1])
    normal = loaded[:, 2]
    excess = np.maximum(tangential - mu * np.maximum(normal, 0.0), -normal)
    tensile = bool(np.any(normal < -TENSILE_CONTACT_TOL_N))
    return max(_peak(excess), 0.0), _peak(unloaded), tensile


def _peaks(clean: dict[str, np.ndarray], mu: float) -> dict[str, float]:
    outside = ~clean["impact_window_mask"]
    cone, unloaded, tensile = _compute_contact_violations(
        clean["ground_reaction_force_n"], clean["contact_admitted"], mu
    )
    return {
        "peak_root_force_outside_impact_n": _peak(
            np.linalg.norm(clean["root_force_residual_n"][outside], axis=1)
        ),
        "peak_root_moment_outside_impact_nm": _peak(
            np.linalg.norm(clean["root_moment_residual_nm"][outside], axis=1)
        ),
        "peak_joint_torque_nm": _peak(np.abs(clean["joint_torques_nm"])),
        "peak_grip_force_n": _peak(np.linalg.norm(clean["grip_force_n"], axis=1)),
        "max_newton_euler_residual_nm": _peak(
            np.abs(clean["newton_euler_residual_nm"])
        ),
        "max_friction_cone_violation_n": cone,
        "max_unloaded_contact_force_n": unloaded,
        "_tensile_contact": float(tensile),
    }


def _reasons(
    peaks: dict[str, float], contract: KineticResidualToleranceContract
) -> tuple[str, ...]:
    checks = (
        (
            "ROOT_FORCE_EXCEEDED",
            "peak_root_force_outside_impact_n",
            "root_force_limit_n",
        ),
        (
            "ROOT_MOMENT_EXCEEDED",
            "peak_root_moment_outside_impact_nm",
            "root_moment_limit_nm",
        ),
        ("JOINT_TORQUE_EXCEEDED", "peak_joint_torque_nm", "max_joint_torque_nm"),
        ("GRIP_FORCE_EXCEEDED", "peak_grip_force_n", "max_grip_force_n"),
        (
            "NEWTON_EULER_CLOSURE_EXCEEDED",
            "max_newton_euler_residual_nm",
            "newton_euler_closure_nm",
        ),
        (
            "UNLOADED_CONTACT_FORCE",
            "max_unloaded_contact_force_n",
            "unloaded_contact_tol_n",
        ),
    )
    reasons = [
        code for code, peak, limit in checks if peaks[peak] > getattr(contract, limit)
    ]
    cone_breached = (
        peaks["max_friction_cone_violation_n"] > contract.friction_cone_tol_n
    )
    if cone_breached or peaks["_tensile_contact"]:
        reasons.append("FRICTION_CONE_VIOLATION")
    return tuple(reasons)


def evaluate_kinetic_residuals(
    series: KineticResidualSeries,
    contract: KineticResidualToleranceContract | None = None,
    *,
    strict: bool = False,
) -> KineticResidualVerdictV1:
    """Audit one kinetic match against the non-widening residual contract.

    Raises:
        ResidualHygieneError: an input is malformed (see module docstring).
        KineticResidualContractError: ``strict`` and the verdict is FAIL.
    """
    if not isinstance(series, KineticResidualSeries):
        raise TypeError("series must be a KineticResidualSeries")
    limits = contract if contract is not None else KineticResidualToleranceContract()
    peaks = _peaks(_clean_inputs(series), limits.friction_coeff)
    reasons = _reasons(peaks, limits)
    peaks.pop("_tensile_contact")
    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "engine_id": series.engine_id,
        "verdict": "FAIL" if reasons else "PASS",
        "reasons": reasons,
        **{k: v + 0.0 for k, v in peaks.items()},
    }
    verdict = KineticResidualVerdictV1(
        **body, receipt_sha256=_seal_verdict_sha256(body)
    )
    ensure(
        all(math.isfinite(v) and v >= 0.0 for v in peaks.values()),
        "reported residual peaks must be finite and non-negative",
    )
    ensure(len(verdict.receipt_sha256) == 64, "receipt must be a SHA-256 hex digest")
    if strict and reasons:
        raise KineticResidualContractError(
            f"kinetic-match residual gate failed: {', '.join(reasons)}"
        )
    return verdict
