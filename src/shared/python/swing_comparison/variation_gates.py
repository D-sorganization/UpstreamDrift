"""Trajectory acceptance and peak torque diagnostics for flexible swings (#17877)."""

from __future__ import annotations

from math import isclose, isfinite
from typing import Annotated, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from src.shared.python.swing_comparison.variation import SwingVariationBundle

Magnitude = Annotated[float, Field(ge=0)]
Vector = tuple[float, ...]
History = tuple[Vector, ...]
PEAK_FLOOR_NM = 1e-9


class Residuals(BaseModel):
    """Nonnegative frame maxima or their inclusive tolerances in SI units."""

    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
        revalidate_instances="always",
    )

    shaft_nm: Magnitude
    grip_m: Magnitude
    contact_n: Magnitude
    force_n: Magnitude
    moment_nm: Magnitude


class PhysicsLimits(BaseModel):
    """Model-specific bounds in body coordinate and actuator order."""

    model_config = Residuals.model_config

    residuals: Residuals
    body_lower: Vector
    body_upper: Vector
    strength_nm: tuple[Annotated[float, Field(gt=0)], ...]


class TorqueScaling(NamedTuple):
    """Absolute peak ratios and measured minus reference peak in N m."""

    measured_ratio: float | None
    reference_ratio: float | None
    deviation_nm: float | None


def _loaded(bundle: SwingVariationBundle) -> SwingVariationBundle:
    if not isinstance(bundle, SwingVariationBundle):
        raise ValueError("Expected a swing variation bundle")
    checked = SwingVariationBundle.model_validate(bundle.model_dump(warnings=False))
    if not checked.samples or checked.samples[0].loads is None:
        raise ValueError("Expected solved samples with joint torques")
    return checked


def _torques(bundle: SwingVariationBundle) -> History:
    return tuple(
        s.loads.joint_torques_nm for s in bundle.samples if s.loads is not None
    )


def _residual_failures(row: Residuals, limits: Residuals) -> list[str]:
    failures = []
    if row.shaft_nm > limits.shaft_nm:
        failures.append("shaft")
    if row.grip_m > limits.grip_m:
        failures.append("grip")
    if row.contact_n > limits.contact_n:
        failures.append("contact")
    if row.force_n > limits.force_n or row.moment_nm > limits.moment_nm:
        failures.append("momentum")
    return failures


def check_realizability(
    bundle: SwingVariationBundle,
    evidence_sha256: str,
    residuals: tuple[Residuals, ...],
    limits: PhysicsLimits,
) -> tuple[tuple[int, str], ...]:
    """Return every failed (frame, gate). Missing or mismatched evidence is an error."""
    run = _loaded(bundle)
    if run.source != "solver" or run.content_sha256() != evidence_sha256:
        raise ValueError("Expected residuals for this solver bundle")
    if not isinstance(residuals, tuple) or len(residuals) != len(run.samples):
        raise ValueError("Expected one residual record per sample")
    limits = PhysicsLimits.model_validate(limits)
    bounds = tuple(zip(limits.body_lower, limits.body_upper, strict=True))
    body_size, _, actuator_count = run.samples[0].dimensions()
    if len(bounds) != body_size or len(limits.strength_nm) != actuator_count:
        raise ValueError("Expected one bound per body coordinate and actuator")
    if any(lo > hi for lo, hi in bounds):
        raise ValueError("Reversed body bounds")
    failures: list[tuple[int, str]] = []
    frames = zip(run.samples, _torques(run), residuals, strict=True)
    for index, (sample, torques, row) in enumerate(frames):
        failed = _residual_failures(Residuals.model_validate(row), limits.residuals)
        positions = zip(sample.body_q, bounds, strict=True)
        if any(not lo <= q <= hi for q, (lo, hi) in positions):
            failed.append("joint")
        efforts = zip(torques, limits.strength_nm, strict=True)
        if any(abs(tau) > capacity for tau, capacity in efforts):
            failed.append("strength")
        failures.extend((index, gate) for gate in failed)
    return tuple(failures)


def _uniform_tempo(
    base: SwingVariationBundle, run: SwingVariationBundle
) -> float | None:
    if base.arc_length_scale != 1 or run.arc_length_scale != 1:
        return None
    a, b = base.samples, run.samples
    if len(a) != len(b) or base.top_index != run.top_index:
        return None
    duration = a[-1].time_s - a[0].time_s
    other = b[-1].time_s - b[0].time_s
    for x, y in zip(a, b, strict=True):
        if x.body_q != y.body_q or not isclose(x.phase, y.phase, abs_tol=1e-12):
            return None
        if not isclose(
            (x.time_s - a[0].time_s) / duration,
            (y.time_s - b[0].time_s) / other,
            abs_tol=1e-12,
        ):
            return None
    return duration / other


def _peaks(history: History) -> Vector:
    return tuple(max(map(abs, series)) for series in zip(*history, strict=True))


def _reference(torques: History, gravity: History, alpha: float) -> Vector:
    gravity = TypeAdapter(
        History, config=ConfigDict(strict=True, allow_inf_nan=False)
    ).validate_python(gravity)
    # At unchanged tempo the identity is exact. Still validate every row and column.
    scaled = tuple(
        tuple(
            tau if alpha == 1.0 else alpha * alpha * (tau - g) + g
            for tau, g in zip(row, bias, strict=True)
        )
        for row, bias in zip(torques, gravity, strict=True)
    )
    if not all(isfinite(x) for row in scaled for x in row):
        raise ValueError("Nonfinite torque reference")
    return _peaks(scaled)


def torque_scaling(
    baseline: SwingVariationBundle,
    variant: SwingVariationBundle,
    gravity_nm: History | None = None,
) -> tuple[TorqueScaling, ...]:
    """Compare each actuator to baseline. Only uniform same-path runs get a reference."""
    base, run = _loaded(baseline), _loaded(variant)
    if (
        base.baseline_id != run.baseline_id
        or base.shaft_model_id != run.shaft_model_id
        or base.source != run.source
        or base.samples[0].dimensions() != run.samples[0].dimensions()
    ):
        raise ValueError("Incompatible swing provenance or dimensions")
    original = _torques(base)
    alpha = _uniform_tempo(base, run)
    reference = (
        _reference(original, gravity_nm, alpha)
        if alpha is not None and gravity_nm is not None
        else None
    )
    result = []
    for i, (peak, actual) in enumerate(
        zip(_peaks(original), _peaks(_torques(run)), strict=True)
    ):
        measured = actual / peak if peak > PEAK_FLOOR_NM else None
        ratio = deviation = None
        if reference is not None:
            deviation = actual - reference[i]
            if measured is not None:
                ratio = reference[i] / peak
                if not isfinite(ratio):
                    raise ValueError("Nonfinite reference ratio")
        result.append(TorqueScaling(measured, ratio, deviation))
    return tuple(result)
