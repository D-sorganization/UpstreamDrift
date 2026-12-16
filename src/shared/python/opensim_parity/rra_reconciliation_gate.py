"""Track B RRA mass & residual reconciliation gate (UD #15793, A5).

Fail-closed gate over a precomputed Track B Residual Reduction Algorithm (RRA)
reconciliation payload. It never runs OpenSim and never mutates caller arrays.
Right-handed Z-up frame; SI units (kg, m, N, N*m); float64.
All thresholds and bounds are configurable via :class:`RraReconciliationSettings`.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

SHA256_RE = re.compile(r"[0-9a-f]{64}")
Array = NDArray[np.float64]


class RraGateError(ValueError):
    """Base error for RRA reconciliation gate contract violations."""


class RraNumericContractError(RraGateError):
    """Raised on invalid type, dtype, shape, identity, or non-finite numeric values."""


class RraSettingsError(RraGateError):
    """Raised when RRA reconciliation settings violate preconditions."""


def _require_non_empty_str(
    name: str, value: object, expected: str | None = None
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RraNumericContractError(f"{name} must be a non-empty string")
    if expected is not None and value != expected:
        raise RraNumericContractError(f"{name} must be {expected!r}, got {value!r}")
    return value


def _require_sha256(name: str, value: object) -> str:
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise RraNumericContractError(f"{name} must be 64 lowercase hex characters")
    return value


def _require_positive_finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RraSettingsError(f"{name} must be a finite positive number: {value!r}")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise RraSettingsError(f"{name} must be finite and > 0: {value!r}")
    return val


def _f64_array(
    name: str,
    value: object,
    *,
    ndim: int,
    shape_prefix: tuple[int, ...] = (),
    cols: int | None = None,
    strictly_positive: bool = False,
) -> Array:
    """Return a float64 copy after rejecting bool, complex, object, NaN, and inf."""
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise RraNumericContractError(f"{name} must be real numeric, got {raw.dtype}")
    if raw.ndim != ndim:
        raise RraNumericContractError(f"{name} must be {ndim}D, got shape {raw.shape}")
    if shape_prefix and raw.shape[: len(shape_prefix)] != shape_prefix:
        raise RraNumericContractError(
            f"{name} shape {raw.shape} does not match prefix {shape_prefix}"
        )
    if cols is not None and raw.shape[1] != cols:
        raise RraNumericContractError(
            f"{name} must have {cols} columns, got {raw.shape}"
        )
    out = np.array(raw, dtype=np.float64, copy=True)
    if not np.isfinite(out).all():
        raise RraNumericContractError(f"{name} contains NaN or inf")
    if strictly_positive and (out <= 0.0).any():
        raise RraNumericContractError(f"{name} must be strictly positive (> 0)")
    return out


@dataclass(frozen=True)
class RraReconciliationSettings:
    """Configurable thresholds and identity settings for Track B RRA gating."""

    track_id: str = "track_b_rajagopal_80m"
    coordinate_frame: str = "z_up_rh"
    min_nodes: int = 2
    max_segment_mass_rel_delta: float = 0.05
    max_total_mass_rel_delta: float = 0.02
    max_total_mass_abs_delta_kg: float = 1.5
    max_com_shift_m: float = 0.025
    max_pelvis_force_rms_n: float = 10.0
    max_pelvis_force_peak_n: float = 25.0
    max_pelvis_moment_rms_nm: float = 5.0
    max_pelvis_moment_peak_nm: float = 15.0

    def __post_init__(self) -> None:
        if not isinstance(self.track_id, str) or not self.track_id.strip():
            raise RraSettingsError("track_id must be a non-empty string")
        if (
            not isinstance(self.coordinate_frame, str)
            or not self.coordinate_frame.strip()
        ):
            raise RraSettingsError("coordinate_frame must be a non-empty string")
        if isinstance(self.min_nodes, bool) or not isinstance(self.min_nodes, int):
            raise RraSettingsError("min_nodes must be an integer >= 2")
        if self.min_nodes < 2:
            raise RraSettingsError(f"min_nodes must be >= 2, got {self.min_nodes}")
        for field_name in (
            "max_segment_mass_rel_delta",
            "max_total_mass_rel_delta",
            "max_total_mass_abs_delta_kg",
            "max_com_shift_m",
            "max_pelvis_force_rms_n",
            "max_pelvis_force_peak_n",
            "max_pelvis_moment_rms_nm",
            "max_pelvis_moment_peak_nm",
        ):
            _require_positive_finite(field_name, getattr(self, field_name))


@dataclass(frozen=True)
class RraPayloadV1:
    """Precomputed Track B RRA mass adjustments and pelvis residual loads."""

    track_id: str
    coordinate_frame: str
    swing_id: str
    model_sha256: str
    converged: bool
    segment_names: tuple[str, ...]
    pre_rra_masses_kg: Array
    post_rra_masses_kg: Array
    com_shift_m: Array
    pelvis_residual_force_n: Array
    pelvis_residual_moment_nm: Array


@dataclass(frozen=True)
class RraGateReceiptV1:
    """Deterministic RRA reconciliation verdict; ``receipt_sha256`` hashes all fields."""

    swing_id: str
    n_segments: int
    n_nodes: int
    passed: bool
    failure_reasons: tuple[str, ...]
    max_segment_mass_rel_delta: float
    total_mass_rel_delta: float
    total_mass_abs_delta_kg: float
    max_com_shift_m: float
    pelvis_force_rms_n: float
    pelvis_force_peak_n: float
    pelvis_moment_rms_nm: float
    pelvis_moment_peak_nm: float
    receipt_sha256: str

    def __post_init__(self) -> None:
        if self.passed != (len(self.failure_reasons) == 0):
            raise RraGateError("passed must equal (len(failure_reasons) == 0)")
        if not all(math.isfinite(v) for v in vars(self).values() if type(v) is float):
            raise RraGateError("receipt metrics must be finite")
        if not SHA256_RE.fullmatch(self.receipt_sha256):
            raise RraGateError("receipt_sha256 must be 64 lowercase hex characters")


def _validate_identity(
    payload: RraPayloadV1, settings: RraReconciliationSettings
) -> None:
    _require_non_empty_str("track_id", payload.track_id, settings.track_id)
    _require_non_empty_str(
        "coordinate_frame", payload.coordinate_frame, settings.coordinate_frame
    )
    _require_non_empty_str("swing_id", payload.swing_id)
    _require_sha256("model_sha256", payload.model_sha256)
    if type(payload.converged) is not bool:
        raise RraNumericContractError("converged must be a bool")
    if not payload.segment_names:
        raise RraNumericContractError("segment_names must be non-empty")
    cleaned = [
        _require_non_empty_str(f"segment_names[{idx}]", name)
        for idx, name in enumerate(payload.segment_names)
    ]
    if len(set(cleaned)) != len(cleaned):
        raise RraNumericContractError("segment_names must be unique")


def _receipt_hash(body: dict[str, object], settings: RraReconciliationSettings) -> str:
    def _norm(val: object) -> object:
        if isinstance(val, float):
            return val + 0.0
        if isinstance(val, tuple):
            return [_norm(item) for item in val]
        if isinstance(val, dict):
            return {k: _norm(v) for k, v in val.items()}
        return val

    encoded = json.dumps(
        {"body": _norm(body), "settings": _norm(asdict(settings))},
        sort_keys=True,
        allow_nan=False,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _extract_numeric_arrays(
    payload: RraPayloadV1,
    cfg: RraReconciliationSettings,
    n_segments: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pre_masses = _f64_array(
        "pre_rra_masses_kg",
        payload.pre_rra_masses_kg,
        ndim=1,
        shape_prefix=(n_segments,),
        strictly_positive=True,
    )
    post_masses = _f64_array(
        "post_rra_masses_kg",
        payload.post_rra_masses_kg,
        ndim=1,
        shape_prefix=(n_segments,),
        strictly_positive=True,
    )
    com_shift = _f64_array(
        "com_shift_m",
        payload.com_shift_m,
        ndim=2,
        shape_prefix=(n_segments,),
        cols=3,
    )
    force_n = _f64_array(
        "pelvis_residual_force_n",
        payload.pelvis_residual_force_n,
        ndim=2,
        cols=3,
    )
    moment_nm = _f64_array(
        "pelvis_residual_moment_nm",
        payload.pelvis_residual_moment_nm,
        ndim=2,
        cols=3,
    )
    if force_n.shape[0] != moment_nm.shape[0] or force_n.shape[0] < cfg.min_nodes:
        raise RraNumericContractError(
            f"pelvis residual arrays must share N >= {cfg.min_nodes} nodes"
        )
    return pre_masses, post_masses, com_shift, force_n, moment_nm


def _compute_rra_metrics(
    pre_masses: np.ndarray,
    post_masses: np.ndarray,
    com_shift: np.ndarray,
    force_n: np.ndarray,
    moment_nm: np.ndarray,
) -> dict[str, float]:
    pre_total = float(np.sum(pre_masses))
    post_total = float(np.sum(post_masses))
    total_abs_delta = abs(post_total - pre_total)
    force_norms = np.linalg.norm(force_n, axis=1)
    moment_norms = np.linalg.norm(moment_nm, axis=1)
    return {
        "max_segment_mass_rel_delta": float(
            np.max(np.abs(post_masses - pre_masses) / pre_masses)
        ),
        "total_mass_rel_delta": total_abs_delta / pre_total,
        "total_mass_abs_delta_kg": total_abs_delta,
        "max_com_shift_m": float(np.max(np.linalg.norm(com_shift, axis=1))),
        "pelvis_force_rms_n": float(np.sqrt(np.mean(np.square(force_norms)))),
        "pelvis_force_peak_n": float(np.max(force_norms)),
        "pelvis_moment_rms_nm": float(np.sqrt(np.mean(np.square(moment_norms)))),
        "pelvis_moment_peak_nm": float(np.max(moment_norms)),
    }


def _collect_failure_reasons(
    converged: bool,
    metrics: dict[str, float],
    cfg: RraReconciliationSettings,
) -> tuple[str, ...]:
    reasons: list[str] = []
    if not converged:
        reasons.append("not_converged: RRA solver did not converge")
    checks = (
        (
            "max_segment_mass_rel_delta",
            metrics["max_segment_mass_rel_delta"],
            cfg.max_segment_mass_rel_delta,
        ),
        (
            "max_total_mass_rel_delta",
            metrics["total_mass_rel_delta"],
            cfg.max_total_mass_rel_delta,
        ),
        (
            "max_total_mass_abs_delta_kg",
            metrics["total_mass_abs_delta_kg"],
            cfg.max_total_mass_abs_delta_kg,
        ),
        ("max_com_shift_m", metrics["max_com_shift_m"], cfg.max_com_shift_m),
        (
            "pelvis_force_rms_n",
            metrics["pelvis_force_rms_n"],
            cfg.max_pelvis_force_rms_n,
        ),
        (
            "pelvis_force_peak_n",
            metrics["pelvis_force_peak_n"],
            cfg.max_pelvis_force_peak_n,
        ),
        (
            "pelvis_moment_rms_nm",
            metrics["pelvis_moment_rms_nm"],
            cfg.max_pelvis_moment_rms_nm,
        ),
        (
            "pelvis_moment_peak_nm",
            metrics["pelvis_moment_peak_nm"],
            cfg.max_pelvis_moment_peak_nm,
        ),
    )
    for label, measured, limit in checks:
        if measured > limit:
            reasons.append(f"{label}: {measured:.12g} > {limit}")
    return tuple(reasons)


def evaluate_track_b_rra_gate(
    payload: RraPayloadV1,
    *,
    settings: RraReconciliationSettings | None = None,
) -> RraGateReceiptV1:
    """Gate Track B RRA mass adjustments and pelvis residual loads.

    Raises:
        RraSettingsError: If ``settings`` is not a valid :class:`RraReconciliationSettings`.
        RraNumericContractError: If payload identity, shapes, dtypes, or values violate DbC.
        RraGateError: If receipt postconditions fail.
    """
    cfg = RraReconciliationSettings() if settings is None else settings
    if not isinstance(cfg, RraReconciliationSettings):
        raise RraSettingsError("settings must be an RraReconciliationSettings instance")

    _validate_identity(payload, cfg)
    n_segments = len(payload.segment_names)
    pre_masses, post_masses, com_shift, force_n, moment_nm = _extract_numeric_arrays(
        payload, cfg, n_segments
    )
    metrics = _compute_rra_metrics(
        pre_masses, post_masses, com_shift, force_n, moment_nm
    )
    reasons = _collect_failure_reasons(payload.converged, metrics, cfg)

    body: dict[str, object] = {
        "swing_id": payload.swing_id,
        "n_segments": n_segments,
        "n_nodes": int(force_n.shape[0]),
        "passed": len(reasons) == 0,
        "failure_reasons": reasons,
        **metrics,
    }
    digest = _receipt_hash(body, cfg)
    return RraGateReceiptV1(**body, receipt_sha256=digest)  # type: ignore[arg-type]
