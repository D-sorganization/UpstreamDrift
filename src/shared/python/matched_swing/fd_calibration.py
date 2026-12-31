"""P17-P24 FD threshold calibration API (#18103).

Fits ``*_p17_p24_v2`` profiles from grouped train samples, scores disjoint
hold-out samples, enforces physical ceilings, keeps v1 profiles immutable.
Thresholds use ``tau = round(max(q99, 1.05 * q95), 6)``.

No v2 profile ships here: calibration against the WP4 batch (#18024) is still
outstanding, so the spec-supplied v1 profiles remain the only defaults.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from types import MappingProxyType
from typing import Final, Literal

import numpy as np

from src.shared.python.matched_swing import quality_gates as qg
from src.shared.python.matched_swing.quality_gates import (
    ForwardDynamicsGateInput,
    ForwardDynamicsThresholds,
    QualityGateError,
    register_calibrated_fd_profile,
)

Modality = Literal["optical", "multimodal"]

_UPPER_BOUNDED: Final[tuple[str, ...]] = (
    "energy_drift_ratio",
    "momentum_error_ratio",
    "replay_joint_rms_rad",
    "max_friction_cone_excess_n",
    "residual_force_rms_n",
    "residual_moment_rms_nm",
)


@dataclass(frozen=True, slots=True)
class FdCalibrationSample:
    """One grouped forward-dynamics sample for calibration."""

    subject_id: str
    swing_id: str
    modality: Modality
    fd_input: ForwardDynamicsGateInput


@dataclass(frozen=True, slots=True)
class FdPhysicalCeilings:
    """Hard physical safety caps a calibrated profile must not exceed."""

    max_energy_drift_ratio: float = 0.05
    max_momentum_error_ratio: float = 0.06
    max_replay_joint_rms_rad: float = 0.0873
    max_friction_cone_excess_n: float = 15.0
    max_residual_force_rms_n: float = 60.0
    max_residual_moment_rms_nm: float = 40.0
    min_normal_grf_floor_n: float = -1e-3


@dataclass(frozen=True, slots=True)
class FdCalibrationResult:
    """Calibrated v2 thresholds plus train/hold-out provenance counts."""

    profile_version: str
    thresholds: ForwardDynamicsThresholds
    train_count: int
    holdout_count: int
    holdout_pass_ratio: float
    quantiles_p95: Mapping[str, float]
    quantiles_p99: Mapping[str, float]


def _err(message: str, code: str) -> QualityGateError:
    return QualityGateError(message, code=code)


def _validate_ceilings(ceilings: object) -> FdPhysicalCeilings:
    """Return finite float caps; NaN or inf would disable every comparison."""
    if not isinstance(ceilings, FdPhysicalCeilings):
        raise _err("Expected FdPhysicalCeilings", "INVALID_MEASUREMENT_TYPE")
    limits: dict[str, float] = {}
    for name in (field.name for field in fields(FdPhysicalCeilings)):
        try:
            limit = qg._number(getattr(ceilings, name))
        except QualityGateError as exc:
            raise _err(f"Invalid physical ceiling {name}: {exc}", exc.code) from exc
        if limit <= 0 and name != "min_normal_grf_floor_n":
            raise _err(f"Physical ceiling must be positive: {name}", "INVALID_DOMAIN")
        limits[name] = limit
    return FdPhysicalCeilings(**limits)


def _validate_sample(sample: object, modality: str) -> FdCalibrationSample:
    """Return the sample with stripped IDs so padding cannot hide leakage."""
    if not isinstance(sample, FdCalibrationSample):
        raise _err("Expected FdCalibrationSample", "INVALID_MEASUREMENT_TYPE")
    for name in ("subject_id", "swing_id"):
        value = getattr(sample, name)
        if not isinstance(value, str) or not value.strip():
            raise _err(f"{name} must be a non-empty str", "INVALID_MEASUREMENT_TYPE")
    if sample.modality != modality:
        raise _err("Calibration modality mismatch", "INVALID_MEASUREMENT_TYPE")
    if not isinstance(sample.fd_input, ForwardDynamicsGateInput):
        raise _err("Expected ForwardDynamicsGateInput", "INVALID_MEASUREMENT_TYPE")
    contact = sample.fd_input.contact_plausible
    if contact is None:
        raise _err(
            "Missing required measurement: contact_plausible",
            "MISSING_REQUIRED_MEASUREMENT",
        )
    if not isinstance(contact, (bool, np.bool_)) or not bool(contact):
        raise _err("Calibration samples require contact_plausible", "INVALID_DOMAIN")
    return replace(
        sample,
        subject_id=sample.subject_id.strip(),
        swing_id=sample.swing_id.strip(),
    )


def _series(
    samples: Sequence[FdCalibrationSample], v1: ForwardDynamicsThresholds
) -> dict[str, np.ndarray]:
    """Validate every sample via ``_metrics`` and build bounded series."""
    columns: dict[str, list[float]] = {name: [] for name in _UPPER_BOUNDED}
    grf: list[float] = []
    for sample in samples:
        metrics = qg._metrics(sample.fd_input, v1, qg._FD_METRICS)  # noqa: SLF001
        for name in _UPPER_BOUNDED:
            value = (
                abs(metrics[name]) if name == "energy_drift_ratio" else metrics[name]
            )
            columns[name].append(float(value))
        grf.append(float(metrics["min_normal_grf_n"]))
    columns["min_normal_grf_n"] = grf
    return {name: np.asarray(values, dtype=float) for name, values in columns.items()}


def _thresholds(
    series: Mapping[str, np.ndarray], ceilings: FdPhysicalCeilings
) -> tuple[ForwardDynamicsThresholds, dict[str, float], dict[str, float]]:
    """Apply the tau formula, ceiling enforcement, and GRF tolerance pin."""
    if float(np.min(series["min_normal_grf_n"])) < ceilings.min_normal_grf_floor_n:
        raise _err("min_normal_grf below physical floor", "CALIBRATION_CEILING_BREACH")
    p95: dict[str, float] = {}
    p99: dict[str, float] = {}
    taus: list[float] = []
    ceiling_values = (ceilings.max_energy_drift_ratio, ceilings.max_momentum_error_ratio, ceilings.max_replay_joint_rms_rad, ceilings.max_friction_cone_excess_n, ceilings.max_residual_force_rms_n, ceilings.max_residual_moment_rms_nm)  # fmt: skip
    for name, ceiling in zip(_UPPER_BOUNDED, ceiling_values, strict=True):
        p95[name] = float(np.quantile(series[name], 0.95, method="linear"))
        p99[name] = float(np.quantile(series[name], 0.99, method="linear"))
        tau = round(max(p99[name], 1.05 * p95[name]), 6)
        if tau > ceiling:
            raise _err(
                f"Threshold exceeds ceiling: {name}", "CALIBRATION_CEILING_BREACH"
            )
        if tau <= 0:
            raise _err(name, "INVALID_DOMAIN")
        taus.append(tau)
    q01 = float(np.quantile(series["min_normal_grf_n"], 0.01, method="linear"))
    tolerance = max(min(0.0, q01), -1e-6)
    thresholds = ForwardDynamicsThresholds(*taus, float(tolerance))  # type: ignore[call-arg]
    return thresholds, p95, p99


def calibrate_fd_thresholds(
    train_samples: Sequence[FdCalibrationSample],
    holdout_samples: Sequence[FdCalibrationSample],
    *,
    modality: Modality,
    ceilings: FdPhysicalCeilings = FdPhysicalCeilings(),
    min_train_samples: int = 8,
    min_holdout_samples: int = 4,
) -> FdCalibrationResult:
    """Fit a v2 FD profile on train samples and score disjoint hold-out samples.

    Raises:
        QualityGateError: On leakage, ceiling breach, missing/invalid
            measurements or ceilings, or undersized/mismatched cohorts.
    """
    if modality not in ("optical", "multimodal"):
        raise _err("Unknown calibration modality", "UNKNOWN_MODALITY_VERSION")
    limits = _validate_ceilings(ceilings)
    train = [_validate_sample(s, modality) for s in train_samples]
    holdout = [_validate_sample(s, modality) for s in holdout_samples]
    counts_ok = all(isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in (min_train_samples, min_holdout_samples))  # fmt: skip
    if (
        not counts_ok
        or len(train) < min_train_samples
        or len(holdout) < min_holdout_samples
    ):
        raise _err("Insufficient calibration samples", "INVALID_DOMAIN")
    if {s.subject_id for s in train} & {s.subject_id for s in holdout} or {s.swing_id for s in train} & {s.swing_id for s in holdout}:  # fmt: skip
        raise _err("Train/holdout subject or swing leakage", "COHORT_LEAKAGE")
    v1 = qg.get_fd_thresholds(f"{modality}_p17_p24_v1")
    series = _series(train, v1)
    _series(holdout, v1)  # validate hold-out measurements fail-closed
    thresholds, p95, p99 = _thresholds(series, limits)
    version = f"{modality}_p17_p24_v2"
    register_calibrated_fd_profile(version, thresholds)
    passed = sum(qg.evaluate_fd_gate(s.fd_input, version).passed for s in holdout)
    return FdCalibrationResult(
        version,
        thresholds,
        len(train),
        len(holdout),
        float(passed) / len(holdout),
        MappingProxyType(p95),
        MappingProxyType(p99),
    )
