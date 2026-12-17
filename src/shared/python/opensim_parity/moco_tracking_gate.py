"""Track B Moco tracking and holdout gates (UD #15793, Slice A6-2).

Fail-closed gate over a precomputed 80-muscle Rajagopal Moco payload. It never runs
OpenSim and never mutates caller arrays. Right-handed Z-up frame; SI units; float64.
Thresholds are module constants, so callers cannot loosen them.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

TRACK_ID, SOLVER = "track_b_rajagopal_80m", "MocoCasADiSolver"
MUSCLE_MODEL, FRAME, N_MUSCLES = "DeGrooteFregly2016Muscle", "z_up_rh", 80
BOUND_TOL, IMPLICIT_MAX, PEAK_ID_FLOOR_NM = 1e-12, 1e-6, 5.0
TRAIN_LIMITS = {  # receipt field -> maximum
    "reserve_ratio": 0.05,
    "reserve_peak_nm": 10.0,
    "pelvis_force_rms_n": 10.0,
    "pelvis_moment_rms_nm": 5.0,
    "joint_angle_rms_rad": 0.0349,
    "clubhead_rms_m": 0.010,
}
HOLDOUT_LIMITS = {  # clubhead RMS is not gated on holdout
    "reserve_ratio": 0.075,
    "reserve_peak_nm": 20.0,
    "pelvis_force_rms_n": 15.0,
    "pelvis_moment_rms_nm": 5.0,
    "joint_angle_rms_rad": 0.0524,
}
SHA256 = re.compile(r"[0-9a-f]{64}")
Array = NDArray[np.float64]


class MocoGateError(ValueError): ...  # base of every gate contract violation


class MocoNumericContractError(MocoGateError): ...  # type, dtype, shape, id, NaN/inf


class MocoBoundsViolationError(MocoGateError): ...  # residual, excitation, activation


class UnsupportedMocoSolverError(MocoGateError): ...  # only MocoCasADiSolver


class SubjectParameterDriftError(MocoGateError): ...  # holdout subject != train


class HoldoutLeakageError(MocoGateError): ...  # holdout swing == train swing


@dataclass(frozen=True)
class MocoTrackingPayloadV1:
    """Per-node Moco tracking arrays plus identity metadata (never mutated)."""

    track_id: str
    coordinate_frame: str
    regime: str
    swing_id: str
    train_swing_id: str
    subject_params_sha256: str
    train_subject_params_sha256: str
    solver_name: str
    muscle_model: str
    converged: bool
    excitations: Array
    activations: Array
    implicit_tendon_residuals: Array
    reserve_torques_nm: Array
    id_target_torques_nm: Array
    pelvis_residual_force_n: Array
    pelvis_residual_moment_nm: Array
    joint_angle_error_rad: Array
    clubhead_pos_error_m: Array


@dataclass(frozen=True)
class MocoGateReceiptV1:
    """Deterministic verdict; ``receipt_sha256`` hashes every other field."""

    regime: str
    swing_id: str
    n_nodes: int
    passed: bool
    failure_reasons: tuple[str, ...]
    max_implicit_residual: float
    reserve_ratio: float
    reserve_peak_nm: float
    pelvis_force_rms_n: float
    pelvis_moment_rms_nm: float
    joint_angle_rms_rad: float
    clubhead_rms_m: float
    receipt_sha256: str

    def __post_init__(self) -> None:
        if self.passed != (len(self.failure_reasons) == 0):
            raise MocoGateError("passed must equal (no failure_reasons)")
        if not all(math.isfinite(v) for v in vars(self).values() if type(v) is float):
            raise MocoGateError("receipt metrics must be finite")
        if not SHA256.fullmatch(self.receipt_sha256):
            raise MocoGateError("receipt_sha256 must be 64 lowercase hex characters")


def _str(name: str, value: object, allowed: tuple[str, ...] = ()) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MocoNumericContractError(f"{name} must be a non-empty string")
    if allowed and value not in allowed:
        raise MocoNumericContractError(f"{name} must be one of {allowed}: {value!r}")
    return value


def _hash(name: str, value: object) -> str:
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        raise MocoNumericContractError(f"{name} must be 64 lowercase hex characters")
    return value


def _f64(name: str, value: object, columns: int | None = None) -> Array:
    """Float64 copy after rejecting bool, complex, object, NaN and inf."""
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise MocoNumericContractError(f"{name} must be real numeric, got {raw.dtype}")
    if raw.ndim != 2 or raw.shape[1] < 1 or columns not in (None, raw.shape[1]):
        raise MocoNumericContractError(f"{name} has bad shape {raw.shape}")
    out = np.array(raw, dtype=np.float64, copy=True)
    if not np.isfinite(out).all():
        raise MocoNumericContractError(f"{name} contains NaN or inf")
    return out


def _check_identity(p: MocoTrackingPayloadV1) -> str:
    _str("coordinate_frame", p.coordinate_frame, (FRAME,))
    _str("track_id", p.track_id, (TRACK_ID,))
    _str("muscle_model", p.muscle_model, (MUSCLE_MODEL,))
    regime = _str("regime", p.regime, ("train", "holdout"))
    if p.solver_name != SOLVER:
        raise UnsupportedMocoSolverError(f"solver must be {SOLVER}: {p.solver_name!r}")
    if type(p.converged) is not bool:
        raise MocoNumericContractError("converged must be a bool")
    swing, train_swing = (
        _str("swing_id", p.swing_id),
        _str("train_swing_id", p.train_swing_id),
    )
    subject = _hash("subject_params_sha256", p.subject_params_sha256)
    train_subject = _hash("train_subject_params_sha256", p.train_subject_params_sha256)
    if regime == "holdout" and subject != train_subject:
        raise SubjectParameterDriftError(
            "holdout subject differs from the train subject"
        )
    if regime == "holdout" and swing == train_swing:
        raise HoldoutLeakageError("holdout swing_id must differ from train_swing_id")
    return regime


def _load_arrays(p: MocoTrackingPayloadV1) -> dict[str, Array]:
    names = ("excitations", "activations", "implicit_tendon_residuals")
    arrays = {n: _f64(n, getattr(p, n), N_MUSCLES) for n in names}
    for n in (
        "pelvis_residual_force_n",
        "pelvis_residual_moment_nm",
        "clubhead_pos_error_m",
    ):
        arrays[n] = _f64(n, getattr(p, n), 3)
    arrays["reserve_torques_nm"] = _f64("reserve_torques_nm", p.reserve_torques_nm)
    joints = arrays["reserve_torques_nm"].shape[1]
    arrays["id_target_torques_nm"] = _f64(
        "id_target_torques_nm", p.id_target_torques_nm, joints
    )
    arrays["joint_angle_error_rad"] = _f64(
        "joint_angle_error_rad", p.joint_angle_error_rad
    )
    rows = {a.shape[0] for a in arrays.values()}
    if len(rows) != 1 or min(rows) < 2:
        raise MocoNumericContractError("all arrays must share the same N >= 2 nodes")
    return arrays


def _check_bounds(a: dict[str, Array], a_min: float) -> float:
    implicit = float(np.max(np.abs(a["implicit_tendon_residuals"])))
    if implicit > IMPLICIT_MAX + BOUND_TOL:
        raise MocoBoundsViolationError(f"implicit tendon residual {implicit} too large")
    if a["excitations"].min() < -BOUND_TOL or a["excitations"].max() > 1.0 + BOUND_TOL:
        raise MocoBoundsViolationError("excitation outside [0, 1]")
    if (
        a["activations"].min() < a_min - BOUND_TOL
        or a["activations"].max() > 1.0 + BOUND_TOL
    ):
        raise MocoBoundsViolationError(f"activation outside [{a_min}, 1]")
    return implicit


def _metrics(a: dict[str, Array], implicit: float) -> dict[str, float]:
    def rms(x: Array) -> float:
        return float(np.sqrt(np.mean(np.square(x))))

    def row_rms(x: Array) -> float:  # RMS of per-row vector norms
        return float(np.sqrt(np.mean(np.sum(np.square(x), axis=1))))

    peak_id = float(np.max(np.abs(a["id_target_torques_nm"])))
    return {
        "max_implicit_residual": implicit,
        "reserve_ratio": rms(a["reserve_torques_nm"]) / max(peak_id, PEAK_ID_FLOOR_NM),
        "reserve_peak_nm": float(np.max(np.abs(a["reserve_torques_nm"]))),
        "pelvis_force_rms_n": row_rms(a["pelvis_residual_force_n"]),
        "pelvis_moment_rms_nm": row_rms(a["pelvis_residual_moment_nm"]),
        "joint_angle_rms_rad": rms(a["joint_angle_error_rad"]),
        "clubhead_rms_m": row_rms(a["clubhead_pos_error_m"]),
    }


def _failures(m: dict[str, float], regime: str, converged: bool) -> tuple[str, ...]:
    limits = TRAIN_LIMITS if regime == "train" else HOLDOUT_LIMITS
    reasons = [] if converged else ["not_converged: solver did not converge"]
    reasons += [f"{k}: {m[k]:.12g} > {v}" for k, v in limits.items() if m[k] > v]
    return tuple(reasons)


def _receipt_hash(body: dict[str, object]) -> str:
    def norm(v: object) -> object:  # -0.0 -> +0.0, tuples -> lists
        if isinstance(v, float):
            return v + 0.0
        return [norm(i) for i in v] if isinstance(v, tuple) else v

    text = json.dumps(
        {k: norm(v) for k, v in body.items()}, sort_keys=True, allow_nan=False
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def evaluate_track_b_moco_gate(
    payload: MocoTrackingPayloadV1, *, a_min: float = 0.01
) -> MocoGateReceiptV1:
    """Gate one Track B payload; raise a ``MocoGateError`` subclass on a contract breach."""
    if isinstance(a_min, bool) or not isinstance(a_min, (int, float)):
        raise MocoNumericContractError(f"a_min must be a float in (0, 1]: {a_min!r}")
    if not 0.0 < a_min <= 1.0:
        raise MocoNumericContractError(f"a_min must be in (0, 1]: {a_min!r}")
    regime = _check_identity(payload)
    arrays = _load_arrays(payload)
    metrics = _metrics(arrays, _check_bounds(arrays, float(a_min)))
    reasons = _failures(metrics, regime, payload.converged)
    body: dict[str, object] = {
        "regime": regime,
        "swing_id": payload.swing_id,
        "n_nodes": int(arrays["excitations"].shape[0]),
        "passed": not reasons,
        "failure_reasons": reasons,
        **metrics,
    }
    digest = _receipt_hash({**body, "a_min": float(a_min)})
    return MocoGateReceiptV1(**body, receipt_sha256=digest)  # type: ignore[arg-type]
