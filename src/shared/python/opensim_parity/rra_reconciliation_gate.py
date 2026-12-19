"""Track B RRA mass & residual reconciliation gate (UD #15793, A5).

Fail-closed gate over a precomputed Track B Residual Reduction Algorithm (RRA)
reconciliation payload. It never runs OpenSim and never mutates caller arrays.
Right-handed Z-up frame; SI units (kg, m, N, N*m); float64.

All thresholds are settings on :class:`RraReconciliationSettings`. Their
equations, provenance and limitations are in the calculation reference
``docs/development/opensim_parity/rra_reconciliation_gate.md``. The default
bounds have no cited source yet: they are marked ``provisional``, every
receipt carries that status, and a receipt made with provisional bounds is not
A5 acceptance evidence.

Every contract check raises explicitly, so it also holds under ``python -O``.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import asdict, dataclass, replace

import numpy as np

from .gate_common import (
    SHA256_RE,
    Array,
    limit_failures,
    real_f64_copy,
    receipt_sha256,
    require_non_empty_str,
    require_sha256,
    row_norm_peak,
    row_norm_rms,
)

__all__ = [
    "BOUNDS_STATUSES",
    "CALCULATION_REFERENCE",
    "MOMENT_REFERENCE_POINTS",
    "SHA256_RE",
    "RraGateError",
    "RraGateReceiptV1",
    "RraNumericContractError",
    "RraPayloadV1",
    "RraReconciliationSettings",
    "RraSettingsError",
    "evaluate_track_b_rra_gate",
    "verify_rra_receipt",
]

CALCULATION_REFERENCE = "docs/development/opensim_parity/rra_reconciliation_gate.md"
BOUNDS_STATUSES = ("provisional",)
# Well-formed placeholder replaced by the real digest once every field is known.
_UNSEALED_DIGEST = "0" * 64
_MAX_RELATIVE_DELTA = 1.0  # a relative mass change is a fraction of the mass
_MIN_NODES = 2  # an RMS over residual nodes needs at least two samples
MOMENT_REFERENCE_POINTS = ("pelvis_origin", "pelvis_com")
_RELATIVE_FIELDS = ("max_segment_mass_rel_delta", "max_total_mass_rel_delta")
_LIMIT_FIELDS = (
    *_RELATIVE_FIELDS,
    "max_total_mass_abs_delta_kg",
    "max_com_shift_m",
    "max_pelvis_force_rms_n",
    "max_pelvis_force_peak_n",
    "max_pelvis_moment_rms_nm",
    "max_pelvis_moment_peak_nm",
)
_RMS_PEAK_PAIRS = (
    ("max_pelvis_force_rms_n", "max_pelvis_force_peak_n"),
    ("max_pelvis_moment_rms_nm", "max_pelvis_moment_peak_nm"),
)


class RraGateError(ValueError):
    """Base error for RRA reconciliation gate contract violations."""


class RraNumericContractError(RraGateError):
    """Raised on invalid type, dtype, shape, identity, or non-finite numeric values."""


class RraSettingsError(RraGateError):
    """Raised when RRA reconciliation settings violate preconditions."""


def _unpadded_str(name: str, value: object, error: type[Exception]) -> str:
    """Return a non-blank ``str`` with no leading or trailing whitespace."""
    text = require_non_empty_str(name, value, error)
    if text != text.strip():
        raise error(f"{name} must not be padded with whitespace: {text!r}")
    return text


def _segment_names(value: object, error: type[Exception]) -> tuple[str, ...]:
    """Return ``value`` if it is a non-empty tuple of unique, unpadded names."""
    if not isinstance(value, tuple) or not value:
        raise error(
            "segment_names must be a non-empty tuple of str, got "
            f"{type(value).__name__}"
        )
    names = [
        _unpadded_str(f"segment_names[{i}]", name, error)
        for i, name in enumerate(value)
    ]
    if len(set(names)) != len(names):
        raise error("segment_names must be unique")
    return tuple(names)


def _identity_fields(
    obj: RraPayloadV1 | RraGateReceiptV1, error: type[Exception]
) -> None:
    """Check the identity fields shared by the payload and the receipt."""
    for name in ("track_id", "coordinate_frame", "swing_id"):
        _unpadded_str(name, getattr(obj, name), error)
    require_sha256("model_sha256", obj.model_sha256, error)
    _segment_names(obj.segment_names, error)


def _is_bool(value: object) -> bool:
    return isinstance(value, (bool, np.bool_))


def _settings_float(name: str, value: object) -> float:
    """Return ``value`` as a finite float > 0; reject bool and non-real values."""
    if _is_bool(value) or not isinstance(value, numbers.Real):
        raise RraSettingsError(f"{name} must be a finite positive number: {value!r}")
    try:
        val = float(value)
    except OverflowError as error:
        raise RraSettingsError(f"{name} does not fit in a float: {value!r}") from error
    if not math.isfinite(val) or val <= 0.0:
        raise RraSettingsError(f"{name} must be finite and > 0: {value!r}")
    return val


@dataclass(frozen=True)
class RraReconciliationSettings:
    """Thresholds and identity settings for Track B RRA gating.

    Defaults and their provenance: see ``CALCULATION_REFERENCE``.
    Postconditions: numeric limits are plain finite positive floats, relative
    limits are at most 1, each RMS limit is at most its peak limit, and
    ``min_nodes`` is a plain ``int`` >= 2.
    """

    track_id: str = "track_b_rajagopal_80m"
    coordinate_frame: str = "z_up_rh"
    bounds_status: str = "provisional"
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
        for name in ("track_id", "coordinate_frame"):
            _unpadded_str(name, getattr(self, name), RraSettingsError)
        require_non_empty_str(
            "bounds_status", self.bounds_status, RraSettingsError, BOUNDS_STATUSES
        )
        nodes = self.min_nodes
        if _is_bool(nodes) or not isinstance(nodes, numbers.Integral):
            raise RraSettingsError(f"min_nodes must be an integer >= 2: {nodes!r}")
        if int(nodes) < _MIN_NODES:
            raise RraSettingsError(f"min_nodes must be >= {_MIN_NODES}, got {nodes}")
        object.__setattr__(self, "min_nodes", int(nodes))
        for name in _LIMIT_FIELDS:
            object.__setattr__(self, name, _settings_float(name, getattr(self, name)))
        for name in _RELATIVE_FIELDS:
            if getattr(self, name) > _MAX_RELATIVE_DELTA:
                raise RraSettingsError(
                    f"{name} is a relative change and must be <= "
                    f"{_MAX_RELATIVE_DELTA}: {getattr(self, name)!r}"
                )
        for rms_name, peak_name in _RMS_PEAK_PAIRS:
            if getattr(self, rms_name) > getattr(self, peak_name):
                raise RraSettingsError(
                    f"{rms_name} must not exceed {peak_name}: an RMS is never "
                    "larger than the peak it summarises"
                )


def _f64_array(
    name: str,
    value: object,
    *,
    shape: tuple[int | None, ...],
    strictly_positive: bool = False,
) -> Array:
    """Float64 copy of a real, finite array of ``shape`` (``None`` = any size)."""
    out = real_f64_copy(name, value, RraNumericContractError)
    if out.ndim != len(shape) or any(
        want is not None and got != want
        for got, want in zip(out.shape, shape, strict=True)
    ):
        raise RraNumericContractError(
            f"{name} must have shape {shape}, got {out.shape}"
        )
    if strictly_positive and (out <= 0.0).any():
        raise RraNumericContractError(f"{name} must be strictly positive (> 0)")
    return out


@dataclass(frozen=True)
class RraPayloadV1:
    """Precomputed Track B RRA mass adjustments and pelvis residual loads.

    Validated on construction: identity strings are non-blank and unpadded,
    ``model_sha256`` is a lowercase hex SHA-256, ``converged`` is a ``bool``,
    ``segment_names`` is a non-empty tuple of unique names, and every array
    is real, finite and of matching shape. Caller arrays are never mutated.
    """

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
    moment_reference_point: str = "pelvis_origin"

    def __post_init__(self) -> None:
        _identity_fields(self, RraNumericContractError)
        if type(self.converged) is not bool:
            raise RraNumericContractError("converged must be a bool")
        require_non_empty_str(
            "moment_reference_point",
            self.moment_reference_point,
            RraNumericContractError,
            MOMENT_REFERENCE_POINTS,
        )
        arrays = _extract_arrays(self)
        for name, arr in zip(
            (
                "pre_rra_masses_kg",
                "post_rra_masses_kg",
                "com_shift_m",
                "pelvis_residual_force_n",
                "pelvis_residual_moment_nm",
            ),
            arrays,
            strict=True,
        ):
            arr.flags.writeable = False
            object.__setattr__(self, name, arr)


@dataclass(frozen=True)
class RraGateReceiptV1:
    """Deterministic RRA verdict bound to the model, track, frame and segments.

    ``settings_sha256`` is the digest of the settings used and
    ``receipt_sha256`` the digest of every other field, so the receipt can be
    re-checked from itself alone; :func:`verify_rra_receipt` also re-derives
    the verdict from the metrics and the settings.

    Postconditions: ``passed`` and ``converged`` are ``bool``, a receipt that
    did not converge never passes, ``passed`` matches ``failure_reasons``,
    ``bounds_status`` is a known status, the identity fields hold the same
    contract as the payload's, ``failure_reasons`` is a tuple of ``str``,
    every metric is a finite float >= 0, ``n_nodes >= 2`` and
    ``n_segments == len(segment_names)``.
    """

    track_id: str
    coordinate_frame: str
    swing_id: str
    model_sha256: str
    converged: bool
    segment_names: tuple[str, ...]
    bounds_status: str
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
    settings_sha256: str
    receipt_sha256: str
    moment_reference_point: str = "pelvis_origin"

    def __post_init__(self) -> None:
        for name in ("passed", "converged"):
            if type(getattr(self, name)) is not bool:
                raise RraGateError(f"{name} must be a bool")
        # Runs before any len()/iteration so an unsized payload fails with
        # RraGateError, not a raw TypeError.
        if not isinstance(self.failure_reasons, tuple) or any(
            not isinstance(reason, str) for reason in self.failure_reasons
        ):
            raise RraGateError("failure_reasons must be a tuple of str")
        if self.passed != (len(self.failure_reasons) == 0):
            raise RraGateError("passed must equal (len(failure_reasons) == 0)")
        if self.passed and not self.converged:
            raise RraGateError("a receipt for a non-converged RRA solve cannot pass")
        require_non_empty_str(
            "bounds_status", self.bounds_status, RraGateError, BOUNDS_STATUSES
        )
        _identity_fields(self, RraGateError)
        for name in _METRIC_FIELDS:
            value = getattr(self, name)
            if not isinstance(value, float) or not value >= 0.0 or value == math.inf:
                raise RraGateError(f"{name} must be a finite float >= 0: {value!r}")
        for name in ("n_segments", "n_nodes"):
            if _is_bool(getattr(self, name)) or type(getattr(self, name)) is not int:
                raise RraGateError(f"{name} must be an int")
        if self.n_nodes < _MIN_NODES:
            raise RraGateError(f"n_nodes must be >= {_MIN_NODES}, got {self.n_nodes}")
        require_non_empty_str(
            "moment_reference_point",
            self.moment_reference_point,
            RraGateError,
            MOMENT_REFERENCE_POINTS,
        )
        _check_receipt_metric_relations(self)
        for name in ("settings_sha256", "receipt_sha256"):
            require_sha256(name, getattr(self, name), RraGateError)
        if self.n_segments != len(self.segment_names):
            raise RraGateError("n_segments must equal len(segment_names)")


def _exceeds(value: float, bound: float) -> bool:
    """``value > bound`` allowing 1e-12 relative float64 rounding slack.

    The slack scales with the larger operand only, never an absolute floor,
    so tiny-magnitude metrics keep the same relative protection.
    """
    return value > bound + 1e-12 * max(abs(value), abs(bound))


def _check_receipt_metric_relations(receipt: RraGateReceiptV1) -> None:
    """Cross-metric conservation invariants every genuine receipt satisfies."""
    for rms_name, peak_name in (
        ("pelvis_force_rms_n", "pelvis_force_peak_n"),
        ("pelvis_moment_rms_nm", "pelvis_moment_peak_nm"),
    ):
        if _exceeds(getattr(receipt, rms_name), getattr(receipt, peak_name)):
            raise RraGateError(f"{rms_name} must not exceed {peak_name}")
    if _exceeds(receipt.total_mass_rel_delta, receipt.max_segment_mass_rel_delta):
        raise RraGateError(
            "total_mass_rel_delta must not exceed max_segment_mass_rel_delta"
        )
    if (receipt.total_mass_abs_delta_kg == 0.0) != (
        receipt.total_mass_rel_delta == 0.0
    ):
        raise RraGateError(
            "total_mass_abs_delta_kg and total_mass_rel_delta must both be "
            "zero or both be non-zero"
        )


def _extract_arrays(payload: RraPayloadV1) -> tuple[Array, Array, Array, Array, Array]:
    n_seg = len(payload.segment_names)
    pre = _f64_array(
        "pre_rra_masses_kg",
        payload.pre_rra_masses_kg,
        shape=(n_seg,),
        strictly_positive=True,
    )
    post = _f64_array(
        "post_rra_masses_kg",
        payload.post_rra_masses_kg,
        shape=(n_seg,),
        strictly_positive=True,
    )
    com = _f64_array("com_shift_m", payload.com_shift_m, shape=(n_seg, 3))
    force = _f64_array(
        "pelvis_residual_force_n", payload.pelvis_residual_force_n, shape=(None, 3)
    )
    if force.shape[0] < _MIN_NODES:
        raise RraNumericContractError(
            f"pelvis_residual_force_n needs >= {_MIN_NODES} nodes, got {force.shape[0]}"
        )
    moment = _f64_array(
        "pelvis_residual_moment_nm",
        payload.pelvis_residual_moment_nm,
        shape=(force.shape[0], 3),
    )
    return pre, post, com, force, moment


_MASS_INPUTS = "pre_rra_masses_kg and post_rra_masses_kg"
# Input fields each metric is computed from, named when a metric overflows.
_METRIC_SOURCES = {
    "max_segment_mass_rel_delta": _MASS_INPUTS,
    "total_mass_rel_delta": _MASS_INPUTS,
    "total_mass_abs_delta_kg": _MASS_INPUTS,
    "max_com_shift_m": "com_shift_m",
    "pelvis_force_rms_n": "pelvis_residual_force_n",
    "pelvis_force_peak_n": "pelvis_residual_force_n",
    "pelvis_moment_rms_nm": "pelvis_residual_moment_nm",
    "pelvis_moment_peak_nm": "pelvis_residual_moment_nm",
}
_METRIC_FIELDS = tuple(_METRIC_SOURCES)


def _compute_rra_metrics(
    pre: Array, post: Array, com: Array, force: Array, moment: Array
) -> dict[str, float]:
    """Gate metrics; raises if a finite but extreme input overflows float64."""
    with np.errstate(over="ignore", invalid="ignore"):
        pre_total, post_total = float(np.sum(pre)), float(np.sum(post))
        total_abs_delta = abs(post_total - pre_total)
        metrics = {
            "max_segment_mass_rel_delta": float(np.max(np.abs(post - pre) / pre)),
            "total_mass_rel_delta": total_abs_delta / pre_total,
            "total_mass_abs_delta_kg": total_abs_delta,
            "max_com_shift_m": row_norm_peak(com),
            "pelvis_force_rms_n": row_norm_rms(force),
            "pelvis_force_peak_n": row_norm_peak(force),
            "pelvis_moment_rms_nm": row_norm_rms(moment),
            "pelvis_moment_peak_nm": row_norm_peak(moment),
        }
    for key, value in metrics.items():
        if not math.isfinite(value):
            raise RraNumericContractError(
                f"{key} is not finite: {_METRIC_SOURCES[key]} overflow float64"
            )
    return metrics


# (failure label, metric key, settings limit field)
_CHECKS = (
    (
        "max_segment_mass_rel_delta",
        "max_segment_mass_rel_delta",
        "max_segment_mass_rel_delta",
    ),
    ("max_total_mass_rel_delta", "total_mass_rel_delta", "max_total_mass_rel_delta"),
    (
        "max_total_mass_abs_delta_kg",
        "total_mass_abs_delta_kg",
        "max_total_mass_abs_delta_kg",
    ),
    ("max_com_shift_m", "max_com_shift_m", "max_com_shift_m"),
    ("pelvis_force_rms_n", "pelvis_force_rms_n", "max_pelvis_force_rms_n"),
    ("pelvis_force_peak_n", "pelvis_force_peak_n", "max_pelvis_force_peak_n"),
    ("pelvis_moment_rms_nm", "pelvis_moment_rms_nm", "max_pelvis_moment_rms_nm"),
    ("pelvis_moment_peak_nm", "pelvis_moment_peak_nm", "max_pelvis_moment_peak_nm"),
)


def _collect_failure_reasons(
    converged: bool, metrics: dict[str, float], cfg: RraReconciliationSettings
) -> tuple[str, ...]:
    reasons = () if converged else ("not_converged: RRA solver did not converge",)
    return reasons + limit_failures(
        (label, metrics[key], getattr(cfg, limit)) for label, key, limit in _CHECKS
    )


def _check_against_settings(
    payload: object, cfg: object
) -> tuple[RraPayloadV1, RraReconciliationSettings]:
    """Return ``(payload, cfg)`` after type and identity-match checks."""
    if not isinstance(cfg, RraReconciliationSettings):
        raise RraSettingsError("settings must be an RraReconciliationSettings instance")
    if not isinstance(payload, RraPayloadV1):
        raise RraNumericContractError(
            f"payload must be an RraPayloadV1, got {type(payload).__name__}"
        )
    for name in ("track_id", "coordinate_frame"):
        expected, got = getattr(cfg, name), getattr(payload, name)
        if got != expected:
            raise RraNumericContractError(f"{name} must be {expected!r}, got {got!r}")
    return payload, cfg


def _settings_digest(cfg: RraReconciliationSettings) -> str:
    return receipt_sha256(asdict(cfg))


def _receipt_digest(receipt: RraGateReceiptV1) -> str:
    body = {k: v for k, v in asdict(receipt).items() if k != "receipt_sha256"}
    return receipt_sha256(body)


def evaluate_track_b_rra_gate(
    payload: RraPayloadV1,
    *,
    settings: RraReconciliationSettings | None = None,
) -> RraGateReceiptV1:
    """Gate Track B RRA mass adjustments and pelvis residual loads.

    Raises:
        RraSettingsError: If ``settings`` is not an :class:`RraReconciliationSettings`.
        RraNumericContractError: If ``payload`` is not an :class:`RraPayloadV1`,
            its track or frame does not match ``settings``, it has fewer
            than ``settings.min_nodes`` residual nodes, or a finite input is
            so extreme that a metric overflows float64 (the error names it).
        RraGateError: If receipt postconditions fail.
    """
    payload, cfg = _check_against_settings(
        payload, RraReconciliationSettings() if settings is None else settings
    )
    pre, post, com, force, moment = _extract_arrays(payload)
    n_nodes = int(force.shape[0])
    if n_nodes < cfg.min_nodes:
        raise RraNumericContractError(
            f"pelvis residual arrays need >= min_nodes={cfg.min_nodes} nodes, "
            f"got {n_nodes}"
        )
    metrics = _compute_rra_metrics(pre, post, com, force, moment)
    reasons = _collect_failure_reasons(payload.converged, metrics, cfg)
    receipt = RraGateReceiptV1(
        track_id=payload.track_id,
        coordinate_frame=payload.coordinate_frame,
        swing_id=payload.swing_id,
        model_sha256=payload.model_sha256,
        converged=payload.converged,
        segment_names=payload.segment_names,
        bounds_status=cfg.bounds_status,
        n_segments=len(payload.segment_names),
        n_nodes=n_nodes,
        passed=not reasons,
        failure_reasons=reasons,
        max_segment_mass_rel_delta=metrics["max_segment_mass_rel_delta"],
        total_mass_rel_delta=metrics["total_mass_rel_delta"],
        total_mass_abs_delta_kg=metrics["total_mass_abs_delta_kg"],
        max_com_shift_m=metrics["max_com_shift_m"],
        pelvis_force_rms_n=metrics["pelvis_force_rms_n"],
        pelvis_force_peak_n=metrics["pelvis_force_peak_n"],
        pelvis_moment_rms_nm=metrics["pelvis_moment_rms_nm"],
        pelvis_moment_peak_nm=metrics["pelvis_moment_peak_nm"],
        settings_sha256=_settings_digest(cfg),
        receipt_sha256=_UNSEALED_DIGEST,
        moment_reference_point=payload.moment_reference_point,
    )
    return replace(receipt, receipt_sha256=_receipt_digest(receipt))


def verify_rra_receipt(
    receipt: RraGateReceiptV1,
    *,
    settings: RraReconciliationSettings | None = None,
) -> None:
    """Re-check a receipt against its own digest and the given settings.

    Raises:
        RraSettingsError: If ``settings`` is not an :class:`RraReconciliationSettings`.
        RraGateError: If ``receipt`` is not an :class:`RraGateReceiptV1`, was
            made with other settings or another track or frame, has fewer
            nodes than ``settings.min_nodes``, its ``receipt_sha256`` does not
            match its fields, or its verdict does not follow from its metrics
            under ``settings``.
    """
    cfg = RraReconciliationSettings() if settings is None else settings
    if not isinstance(cfg, RraReconciliationSettings):
        raise RraSettingsError("settings must be an RraReconciliationSettings instance")
    if not isinstance(receipt, RraGateReceiptV1):
        raise RraGateError(
            f"receipt must be an RraGateReceiptV1, got {type(receipt).__name__}"
        )
    if receipt.settings_sha256 != _settings_digest(cfg):
        raise RraGateError("receipt was not made with these settings")
    for name in ("track_id", "coordinate_frame", "bounds_status"):
        if getattr(receipt, name) != getattr(cfg, name):
            raise RraGateError(f"receipt {name} does not match the settings")
    if receipt.n_nodes < cfg.min_nodes:
        raise RraGateError(
            f"receipt n_nodes={receipt.n_nodes} is below min_nodes={cfg.min_nodes}"
        )
    _check_receipt_metric_relations(receipt)
    if receipt.receipt_sha256 != _receipt_digest(receipt):
        raise RraGateError("receipt_sha256 does not match the receipt fields")
    metrics = {name: getattr(receipt, name) for name in _METRIC_FIELDS}
    if _collect_failure_reasons(receipt.converged, metrics, cfg) != (
        receipt.failure_reasons
    ):
        raise RraGateError("receipt verdict does not follow from its metrics")
