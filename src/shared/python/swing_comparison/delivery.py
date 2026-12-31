"""Terminal impact-pose trim and coupled flexible-head speed closure (#17886)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import Annotated, Literal, Protocol, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.optimize import brentq

from src.shared.python.core.error_utils import PhysicsSimulationError
from src.shared.python.swing_comparison.swing_family import SwingFamilySpec

Positive = Annotated[float, Field(gt=0)]
Nonnegative = Annotated[float, Field(ge=0)]
ModelId = Annotated[str, Field(pattern=r"\S")]
SPEED_TOLERANCE_MPH = 0.1
#: Search resolution in tempo, about 1e-4 mph. Speed is checked separately.
TEMPO_RESOLUTION = 1e-6


class DeliveryFailure(ValueError):
    """No admissible delivery. Record solver_failed and withhold solution data."""


class _Contract(BaseModel):
    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
        revalidate_instances="always",
    )


class GeometrySettings(_Contract):
    """Club-calibrated impact limits for closing strike and face."""

    spec: SwingFamilySpec
    shaft_model_id: ModelId
    step_s: Positive
    strike_tolerance_mm: Positive
    face_tolerance_deg: Positive
    max_offset_mm: Positive
    max_angle_deg: Positive
    damping: Positive = Field(default=0.5, lt=1)
    max_iterations: int = Field(default=16, gt=0)

    @model_validator(mode="after")
    def check_request(self) -> Self:
        SwingFamilySpec.model_validate(self.spec.model_dump())
        if self.step_s / 2 == 0:
            raise ValueError("Expected a refinable step")
        return self

    @property
    def diagnostic_club(self) -> str:
        """WP-20 indexes club_models.CLUBS, where the iron key is iron7."""
        return "iron7" if self.spec.club == "7iron" else "driver"


class DeliverySettings(GeometrySettings):
    """Add a bracket on uniform retiming to reach the requested speed."""

    bracket: tuple[Positive, Positive]

    @model_validator(mode="after")
    def check_search(self) -> Self:
        if self.spec.target_chs_mph is None:
            raise ValueError("Delivery closure requires target_chs_mph")
        if self.bracket[0] >= self.bracket[1]:
            raise ValueError("Expected an increasing bracket")
        return self


class ImpactTrim(_Contract):
    """Absolute IK correction from the projected pose, in the impact frame."""

    x_mm: float = 0
    y_mm: float = 0
    face_deg: float = 0


class DeliveredHead(_Contract):
    """WP-20 outcome plus signed delivered-minus-target errors at pre-contact."""

    shaft_model: Literal["flexible"]
    shaft_model_id: ModelId
    head_speed_mph: Positive
    strike_error_mm: tuple[float, float]
    face_error_deg: float = Field(ge=-180, le=180)
    peak_strain: Nonnegative
    peak_joint_loads_nm: tuple[Nonnegative, ...] = Field(min_length=1)
    max_frequency_hz: Positive


class HalvingReport(Protocol):
    """Fields consumed from WP-20's timestep_halving result."""

    @property
    def club(self) -> str: ...

    @property
    def step_s(self) -> float: ...

    @property
    def passed(self) -> bool: ...


Replay = Callable[[ImpactTrim, float, float], DeliveredHead]
Halving = Callable[[str, Callable[[float], DeliveredHead], float], HalvingReport]


@dataclass(frozen=True)
class Delivery:
    """Refined solution and diagnostics. No realizability promotion is implied."""

    head: DeliveredHead
    trim: ImpactTrim
    achieved_retiming_alpha: float
    report: HalvingReport
    iterations: int


def _correct(
    cfg: GeometrySettings, trim: ImpactTrim, head: DeliveredHead
) -> ImpactTrim:
    dx, dy = head.strike_error_mm
    x = trim.x_mm - cfg.damping * dx
    y = trim.y_mm - cfg.damping * dy
    radius = math.hypot(x, y)
    if radius > cfg.max_offset_mm:
        x, y = x / radius * cfg.max_offset_mm, y / radius * cfg.max_offset_mm
    angle = trim.face_deg - cfg.damping * head.face_error_deg
    limit = cfg.max_angle_deg
    return ImpactTrim(x_mm=x, y_mm=y, face_deg=max(-limit, min(limit, angle)))


Trial = Callable[[float, float], DeliveredHead]
Closed = tuple[float, DeliveredHead, HalvingReport]


def _trials(cfg: GeometrySettings, trim: ImpactTrim, replay: Replay) -> Trial:
    """Run each tempo and step once at this pose, always with the same shaft."""

    @cache
    def trial(alpha: float, step: float) -> DeliveredHead:
        head = DeliveredHead.model_validate(replay(trim, alpha, step))
        if head.shaft_model_id != cfg.shaft_model_id:
            raise DeliveryFailure("Shaft changed during delivery search")
        return head

    return trial


def _refine(
    cfg: GeometrySettings, trial: Trial, alpha: float, halving: Halving
) -> tuple[dict[float, DeliveredHead], HalvingReport]:
    """Require a complete, passing step-halving report at this tempo."""
    results: dict[float, DeliveredHead] = {}

    def solve(step: float) -> DeliveredHead:
        results[step] = trial(alpha, step)
        return results[step]

    club = cfg.diagnostic_club
    report = halving(club, solve, cfg.step_s)
    if (
        report.club != club
        or report.step_s != cfg.step_s
        or not isinstance(report.passed, (bool, np.bool_))
        or not report.passed
        or results.keys() != {cfg.step_s, cfg.step_s / 2}
    ):
        raise DeliveryFailure(f"Timestep halving failed or incomplete: {report}")
    return results, report


def _close_speed(
    cfg: DeliverySettings, trim: ImpactTrim, replay: Replay, halving: Halving
) -> Closed:
    target = cfg.spec.target_chs_mph
    if target is None:
        raise ValueError("Missing speed target")
    trial = _trials(cfg, trim, replay)

    def residual(alpha: float) -> float:
        return trial(alpha, cfg.step_s).head_speed_mph - target

    lo, hi = cfg.bracket
    if residual(lo) * residual(hi) > 0:
        raise DeliveryFailure("Target speed outside tempo bracket")
    alpha = float(brentq(residual, lo, hi, xtol=TEMPO_RESOLUTION))
    results, report = _refine(cfg, trial, alpha, halving)
    for head in results.values():
        if abs(head.head_speed_mph - target) > SPEED_TOLERANCE_MPH:
            raise DeliveryFailure("Delivered speed outside tolerance")
    return alpha, results[cfg.step_s / 2], report


def converge_delivery(
    settings: DeliverySettings, replay: Replay, halving: Halving
) -> Delivery:
    """Return only a simultaneous speed, strike and face solution.

    replay(trim, alpha, step_s) must apply bounded IK to the same WP-16a path,
    solve the coupled flexible shaft, and raise on a missed impact or failed IK.
    Pass WP-20 timestep_halving as halving. Numerical failures abort the loop.
    """
    cfg = DeliverySettings.model_validate(settings)
    _check_callbacks(replay, halving)
    return _converge(cfg, lambda trim: _close_speed(cfg, trim, replay, halving))


def converge_at_tempo(
    settings: GeometrySettings, alpha: float, replay: Replay, halving: Halving
) -> Delivery:
    """Close strike and face without a speed target, at one uniform tempo.

    Use this for native timing (alpha 1) or a prescribed tempo_scale. The
    callbacks and failures are those of converge_delivery.
    """
    cfg = GeometrySettings.model_validate(settings.model_dump(exclude={"bracket"}))
    if cfg.spec.target_chs_mph is not None:
        raise ValueError("A speed target requires converge_delivery")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Expected a positive finite tempo")
    _check_callbacks(replay, halving)

    def close(trim: ImpactTrim) -> Closed:
        results, report = _refine(cfg, _trials(cfg, trim, replay), alpha, halving)
        return alpha, results[cfg.step_s / 2], report

    return _converge(cfg, close)


def _check_callbacks(replay: Replay, halving: Halving) -> None:
    if not callable(replay) or not callable(halving):
        raise TypeError("Expected replay and timestep halving callbacks")


def _converge(cfg: GeometrySettings, close: Callable[[ImpactTrim], Closed]) -> Delivery:
    """Repeat the closure on trimmed poses until strike and face also agree."""
    trim = ImpactTrim()
    for iteration in range(1, cfg.max_iterations + 1):
        try:
            alpha, head, report = close(trim)
        except (
            ArithmeticError,
            LookupError,
            ValueError,
            RuntimeError,
            PhysicsSimulationError,
        ) as exc:
            raise DeliveryFailure(str(exc)) from exc
        if (
            math.hypot(*head.strike_error_mm) <= cfg.strike_tolerance_mm
            and abs(head.face_error_deg) <= cfg.face_tolerance_deg
        ):
            return Delivery(head, trim, alpha, report, iteration)
        updated = _correct(cfg, trim, head)
        # Reprojecting onto the same bound can move the final bit.
        if all(
            abs(a - b) <= max(math.ulp(a), math.ulp(b))
            for a, b in (
                (trim.x_mm, updated.x_mm),
                (trim.y_mm, updated.y_mm),
                (trim.face_deg, updated.face_deg),
            )
        ):
            raise DeliveryFailure("Impact trim saturated")
        trim = updated
    raise DeliveryFailure("Delivery iteration limit reached")
