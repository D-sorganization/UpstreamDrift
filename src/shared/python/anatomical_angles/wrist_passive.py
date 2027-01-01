"""Sourced wrist limit envelope and passive tissue torque (#18297).

Pure, opt-in functions: no model or solver state changes. Every numeric limit
carries a :class:`SourceTag`; the limits are the #17982 panel defaults in
``wrist_rom``. Stiffness and damping have no default: the repository holds no
measured wrist tissue law (``estimation.dime_contracts``). The generalised
passive torque is an engineering model (C2 potential plus viscous damping),
not a measured tissue property.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from src.shared.python.anatomical_angles.wrist_rom import (
    COUPLED_ONSET_Q,
    COUPLING_COEFFICIENT,
    FREE_LIMITS_DEG,
    HARD_LIMITS_DEG,
    LIMIT_SOURCE,
    coupled_ellipse,
    wrist_array,
)

Array = NDArray[np.float64]
AXES: tuple[str, str, str] = ("flexion", "radial_deviation", "pronation")
_SOURCE_KINDS = ("engineering_default", "literature", "measured", "caller_supplied")
SourceKind = Literal["engineering_default", "literature", "measured", "caller_supplied"]
LimitVerdict = Literal["limit_determined", "limit_independent"]
SweepKind = Literal["envelope_limits", "stiffness_damping", "joint"]


@dataclass(frozen=True, slots=True)
class SourceTag:
    """Provenance attached to a limit or tissue parameter."""

    kind: SourceKind
    reference: str

    def __post_init__(self) -> None:
        if self.kind not in _SOURCE_KINDS:
            raise ValueError(f"Unknown source kind: {self.kind!r}")
        if not self.reference.strip():
            raise ValueError("A limit or parameter must name its source")


@dataclass(frozen=True, slots=True)
class WristLimitEnvelope:
    """Coupled envelope with one provenance tag per limit; inclusive (low, high) deg."""

    hard_deg: tuple[tuple[float, float], ...]
    free_deg: tuple[tuple[float, float], ...]
    coupling: float
    onset_q: float
    source: SourceTag

    def __post_init__(self) -> None:
        if not len(self.hard_deg) == len(self.free_deg) == 3:
            raise ValueError("Expected hard and free limits for three wrist axes")
        for hard, free in zip(self.hard_deg, self.free_deg, strict=True):
            if not all(math.isfinite(v) for v in (*hard, *free)) or not (
                hard[0] < free[0] < 0.0 < free[1] < hard[1]
            ):
                raise ValueError(
                    "Expected finite hard_low < free_low < 0 < free_high < hard_high"
                )
        if not (math.isfinite(self.coupling) and abs(self.coupling) < 2.0):
            raise ValueError("Coupling must be finite with |coupling| < 2")
        if not (math.isfinite(self.onset_q) and 0.0 <= self.onset_q < 1.0):
            raise ValueError("onset_q must be finite and in [0, 1)")

    def labelled_limits(self) -> tuple[tuple[str, float, str, SourceTag], ...]:
        """Every numeric limit as (name, value, unit, source)."""
        edges = ("hard_low", "hard_high", "free_low", "free_high")
        rows = [
            (f"{axis}.{edge}", value, "deg", self.source)
            for axis, hard, free in zip(AXES, self.hard_deg, self.free_deg, strict=True)
            for edge, value in zip(edges, (*hard, *free), strict=True)
        ]
        rows += [
            ("flexion_deviation.coupling", self.coupling, "1", self.source),
            ("flexion_deviation.onset_q", self.onset_q, "1", self.source),
        ]
        return tuple(rows)


def engineering_envelope() -> WristLimitEnvelope:
    """The #17982 panel-default envelope, every limit tagged engineering_default."""
    tag = SourceTag("engineering_default", LIMIT_SOURCE)
    return WristLimitEnvelope(
        HARD_LIMITS_DEG, FREE_LIMITS_DEG, COUPLING_COEFFICIENT, COUPLED_ONSET_Q, tag
    )


@dataclass(frozen=True, slots=True)
class PassiveWristParams:
    """Declared tissue parameters: no numeric default is invented.

    Torque (N m) at each hard bound, scale (N m) at q = 1, damping (N m s/rad);
    all finite and non-negative.
    """

    axis_stiffness_nm: tuple[float, float, float]
    coupled_stiffness_nm: float
    damping_nm_s_rad: tuple[float, float, float]
    source: SourceTag

    def __post_init__(self) -> None:
        triples = (self.axis_stiffness_nm, self.damping_nm_s_rad)
        if any(
            len(v) != 3 or not all(math.isfinite(x) and x >= 0.0 for x in v)
            for v in triples
        ):
            raise ValueError(
                "Expected finite non-negative stiffness and damping triplets"
            )
        if not (
            math.isfinite(self.coupled_stiffness_nm) and self.coupled_stiffness_nm >= 0
        ):
            raise ValueError("coupled_stiffness_nm must be finite and non-negative")


def passive_wrist_torque(
    angles_rad: Array,
    rates_rad_s: Array,
    *,
    envelope: WristLimitEnvelope,
    params: PassiveWristParams,
) -> Array:
    """Generalised passive wrist torque (N m), shape (N, 3).

    Requires aligned finite (N, 3) angles and rates, principal angles and a
    sourced envelope and params; elastic torque is -dU/d(angle), damping -b*rate.
    """
    angles = wrist_array(angles_rad, "wrist angles")
    rates = wrist_array(rates_rad_s, "wrist rates")
    if angles.shape != rates.shape or angles.shape[1:] != (3,):
        raise ValueError("Expected aligned (N, 3) wrist angles and rates")
    if np.any(np.abs(angles) > np.pi):
        raise ValueError("Expected principal wrist angles in radians")
    hard = np.deg2rad(np.asarray(envelope.hard_deg, dtype=float))
    free = np.deg2rad(np.asarray(envelope.free_deg, dtype=float))
    positive = angles >= 0.0
    free_mag = np.where(positive, free[:, 1], -free[:, 0])
    hard_mag = np.where(positive, hard[:, 1], -hard[:, 0])
    u = np.maximum(0.0, np.abs(angles) - free_mag) / (hard_mag - free_mag)
    axis = -np.sign(angles) * np.asarray(params.axis_stiffness_nm, dtype=float) * u**3
    q, grad = coupled_ellipse(
        angles, hard_deg=envelope.hard_deg, coupling=envelope.coupling
    )
    s = np.maximum(0.0, (q - envelope.onset_q) / (1.0 - envelope.onset_q))
    coupled = -params.coupled_stiffness_nm * (s**3)[:, None] * grad
    return axis + coupled - np.asarray(params.damping_nm_s_rad, dtype=float) * rates


def _validate_tolerance(value: float, name: str) -> float:
    """Return *value* as a finite non-negative float, rejecting bools and non-reals."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, not {type(value).__name__}")
    try:
        tol = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite and non-negative") from exc
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return tol


def _validate_tolerances(rtol: float, atol: float) -> tuple[float, float]:
    """Validate both sensitivity tolerances centrally before classification."""
    return _validate_tolerance(rtol, "rtol"), _validate_tolerance(atol, "atol")


def _exceeds_tolerance(series: Array, *, rtol: float, atol: float) -> bool:
    """Return True when range across variants (axis 0) exceeds ``atol + rtol * max|v|``."""
    spread = series.max(axis=0) - series.min(axis=0)
    threshold = atol + rtol * np.abs(series).max(axis=0)
    return bool(np.any(spread > threshold))


def classify_sensitivity(
    sweep: Mapping[str, Sequence[float]],
    *,
    rtol: float,
    atol: float,
) -> dict[str, LimitVerdict]:
    """Label each result ``limit_determined`` when its sweep range exceeds tolerance.

    Needs >= 2 finite values per entry and finite non-negative tolerances;
    range > ``atol + rtol * max|value|`` is ``limit_determined``.
    """
    rtol_f, atol_f = _validate_tolerances(rtol, atol)
    if not sweep:
        raise ValueError("Expected at least one swept result")
    labels: dict[str, LimitVerdict] = {}
    for name, raw in sweep.items():
        values = np.asarray(raw, dtype=float)
        if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
            raise ValueError(f"Expected at least two finite sweep values for {name}")
        labels[name] = (
            "limit_determined"
            if _exceeds_tolerance(values, rtol=rtol_f, atol=atol_f)
            else "limit_independent"
        )
    return labels


@dataclass(frozen=True, slots=True)
class EnvelopeViolationReport:
    """Explicit out-of-envelope audit flags; input angles are never clipped."""

    any_violation: bool
    violation_count: int
    axis_violation_counts: tuple[int, int, int]
    coupled_violation_count: int
    max_axis_excess_deg: tuple[float, float, float]
    max_q: float
    out_of_envelope_indices: tuple[int, ...]


def audit_envelope_violations(
    angles_rad: Array,
    *,
    envelope: WristLimitEnvelope,
) -> EnvelopeViolationReport:
    """Flag frames outside hard axis bounds or the coupled ellipse without clipping.

    Requires finite (N, 3) principal wrist angles in radians and a sourced envelope.
    Limits never mask a frame, sign, or grip error: every violating frame index
    and excess magnitude is reported explicitly.
    """
    angles = wrist_array(angles_rad, "wrist angles")
    if angles.ndim != 2 or angles.shape[1] != 3:
        raise ValueError("Expected (N, 3) wrist angles")
    if np.any(np.abs(angles) > np.pi):
        raise ValueError("Expected principal wrist angles in radians")
    hard = np.deg2rad(np.asarray(envelope.hard_deg, dtype=float))
    low_excess = np.maximum(0.0, hard[:, 0] - angles)
    high_excess = np.maximum(0.0, angles - hard[:, 1])
    axis_excess_deg = np.rad2deg(np.maximum(low_excess, high_excess))
    axis_violated = axis_excess_deg > 0.0
    q, _ = coupled_ellipse(
        angles, hard_deg=envelope.hard_deg, coupling=envelope.coupling
    )
    coupled_violated = q > 1.0
    frame_violated = axis_violated.any(axis=1) | coupled_violated
    indices = tuple(int(i) for i in np.flatnonzero(frame_violated))
    axis_counts = tuple(int(c) for c in axis_violated.sum(axis=0))
    max_excess = tuple(float(v) for v in axis_excess_deg.max(axis=0))
    return EnvelopeViolationReport(
        any_violation=bool(indices),
        violation_count=len(indices),
        axis_violation_counts=(axis_counts[0], axis_counts[1], axis_counts[2]),
        coupled_violation_count=int(coupled_violated.sum()),
        max_axis_excess_deg=(max_excess[0], max_excess[1], max_excess[2]),
        max_q=float(q.max()),
        out_of_envelope_indices=indices,
    )


@dataclass(frozen=True, slots=True)
class SweepResult:
    """One swept torque metric labelled ``limit_determined`` or ``limit_independent``.

    ``values``, ``min_value``, ``max_value``, and ``spread`` report each
    variant's whole-trajectory peak magnitude (``max |tau_i|`` per axis and
    ``max ||tau||`` for ``total_nm``). ``label`` is classified from per-frame
    torque differences across variants so a constant dominant frame cannot mask
    changes at other frames.
    """

    name: str
    values: tuple[float, ...]
    min_value: float
    max_value: float
    spread: float
    label: LimitVerdict
    envelope_sources: tuple[SourceTag, ...]
    param_sources: tuple[SourceTag, ...]


@dataclass(frozen=True, slots=True)
class SensitivitySweepReport:
    """Sensitivity sweep report carrying verdicts, source tags, and violation flags."""

    sweep_kind: SweepKind
    variant_labels: tuple[str, ...]
    results: dict[str, SweepResult]
    envelope_sources: tuple[SourceTag, ...]
    param_sources: tuple[SourceTag, ...]
    envelope_violations: tuple[EnvelopeViolationReport, ...]
    any_out_of_envelope: bool
    rtol: float
    atol: float

    def labels(self) -> dict[str, LimitVerdict]:
        """Return ``{metric_name: verdict}`` for all swept results."""
        return {name: res.label for name, res in self.results.items()}


def _unique_sources(tags: Sequence[SourceTag]) -> tuple[SourceTag, ...]:
    return tuple(dict.fromkeys(tags))


def run_sensitivity_sweep(
    angles_rad: Array,
    rates_rad_s: Array,
    *,
    envelopes: Sequence[WristLimitEnvelope],
    params_list: Sequence[PassiveWristParams],
    rtol: float,
    atol: float,
    sweep_kind: SweepKind = "joint",
    variant_labels: Sequence[str] | None = None,
) -> SensitivitySweepReport:
    """Evaluate paired envelopes and caller-supplied tissue params across a trajectory.

    Requires at least two aligned ``(envelope, params)`` pairs, no invented
    defaults, and explicit non-negative tolerances. Verdicts are classified
    from per-frame torque differences across variants (any frame whose range
    exceeds ``atol + rtol * max|value|``, and for ``total_nm`` also any axis
    being ``limit_determined``), while ``SweepResult.values`` keeps each
    variant's whole-trajectory peak magnitude for reporting. Out-of-envelope
    inputs are flagged per variant and never clipped silently.
    """
    rtol_f, atol_f = _validate_tolerances(rtol, atol)
    n = len(envelopes)
    if n < 2 or len(params_list) != n:
        raise ValueError("Expected at least two aligned envelope/params variants")
    if variant_labels is None:
        resolved_labels = tuple(f"variant_{i}" for i in range(n))
    else:
        if len(variant_labels) != n:
            raise ValueError("variant_labels length must match number of variants")
        resolved_labels = tuple(variant_labels)

    violations: list[EnvelopeViolationReport] = []
    tau_variants: list[Array] = []
    metric_rows: dict[str, list[float]] = {
        **{f"{axis}_nm": [] for axis in AXES},
        "total_nm": [],
    }
    for env, params in zip(envelopes, params_list, strict=True):
        tau = passive_wrist_torque(angles_rad, rates_rad_s, envelope=env, params=params)
        tau_variants.append(tau)
        violations.append(audit_envelope_violations(angles_rad, envelope=env))
        for i, axis in enumerate(AXES):
            metric_rows[f"{axis}_nm"].append(float(np.max(np.abs(tau[:, i]))))
        metric_rows["total_nm"].append(float(np.max(np.linalg.norm(tau, axis=1))))

    taus = np.stack(tau_variants, axis=0)
    verdicts: dict[str, LimitVerdict] = {}
    for i, axis in enumerate(AXES):
        axis_det = _exceeds_tolerance(taus[:, :, i], rtol=rtol_f, atol=atol_f)
        verdicts[f"{axis}_nm"] = "limit_determined" if axis_det else "limit_independent"
    norms = np.linalg.norm(taus, axis=2)
    norm_det = _exceeds_tolerance(norms, rtol=rtol_f, atol=atol_f)
    any_axis_det = any(verdicts[f"{axis}_nm"] == "limit_determined" for axis in AXES)
    verdicts["total_nm"] = (
        "limit_determined" if (any_axis_det or norm_det) else "limit_independent"
    )
    env_sources = _unique_sources([env.source for env in envelopes])
    param_sources = _unique_sources([p.source for p in params_list])
    results = {
        name: SweepResult(
            name=name,
            values=(values := tuple(raw)),
            min_value=(lo := min(values)),
            max_value=(hi := max(values)),
            spread=hi - lo,
            label=verdicts[name],
            envelope_sources=env_sources,
            param_sources=param_sources,
        )
        for name, raw in metric_rows.items()
    }
    return SensitivitySweepReport(
        sweep_kind=sweep_kind,
        variant_labels=resolved_labels,
        results=results,
        envelope_sources=env_sources,
        param_sources=param_sources,
        envelope_violations=tuple(violations),
        any_out_of_envelope=any(v.any_violation for v in violations),
        rtol=rtol_f,
        atol=atol_f,
    )


def sweep_envelope_limits(
    angles_rad: Array,
    rates_rad_s: Array,
    *,
    envelopes: Sequence[WristLimitEnvelope],
    params: PassiveWristParams,
    rtol: float,
    atol: float,
    variant_labels: Sequence[str] | None = None,
) -> SensitivitySweepReport:
    """Sweep over at least two limit envelopes with caller-supplied ``params``."""
    return run_sensitivity_sweep(
        angles_rad,
        rates_rad_s,
        envelopes=envelopes,
        params_list=[params] * len(envelopes),
        rtol=rtol,
        atol=atol,
        sweep_kind="envelope_limits",
        variant_labels=variant_labels,
    )


def sweep_passive_params(
    angles_rad: Array,
    rates_rad_s: Array,
    *,
    envelope: WristLimitEnvelope,
    params_list: Sequence[PassiveWristParams],
    rtol: float,
    atol: float,
    variant_labels: Sequence[str] | None = None,
) -> SensitivitySweepReport:
    """Sweep over at least two caller-supplied stiffness/damping parameter sets."""
    return run_sensitivity_sweep(
        angles_rad,
        rates_rad_s,
        envelopes=[envelope] * len(params_list),
        params_list=params_list,
        rtol=rtol,
        atol=atol,
        sweep_kind="stiffness_damping",
        variant_labels=variant_labels,
    )
