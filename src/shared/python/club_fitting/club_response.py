"""Synthetic planar delivery plugin. Equations and limits in docs/research/adaptive_delivery.md."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import cos, degrees, hypot, isfinite, sin
from typing import ClassVar, Literal, Protocol, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, model_validator
from scipy.integrate import solve_ivp

from src.shared.python.club_data.assemble import AssembledClub as AssembledClub
from src.shared.python.core.physics_constants import GRAVITY_M_S2

_LENGTH, _MASS = 0.65, 3.0
_START = (-1.7, -1.15, 0.0, 0.0)


class _Contract(BaseModel):
    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
        revalidate_instances="always",
    )


class Drive(_Contract):
    """Actuator envelope for one joint, with full torque available to brake."""

    stall_nm: PositiveFloat
    free_rad_s: PositiveFloat
    lower_rad: float
    upper_rad: float

    @model_validator(mode="after")
    def _envelope(self) -> Self:
        if self.lower_rad >= self.upper_rad:
            raise ValueError("Expected increasing ROM bounds")
        return self

    def limit(self, command: float, rate: float) -> float:
        """Clip a signed torque command at this angular speed."""
        if not isfinite(command) or not isfinite(rate):
            raise ValueError("Expected finite torque and angular speed")
        driving = max(0.0, rate if command > 0 else -rate)
        cap = self.stall_nm * max(0.0, 1 - driving / self.free_rad_s)
        return max(-cap, min(command, cap))


class Trajectory(_Contract):
    """Downswing metrics and poses at eighths of elapsed time to impact."""

    tempo_s: PositiveFloat
    release_s: PositiveFloat
    impact_speed_mps: PositiveFloat
    arm_rad: tuple[float, ...] = Field(min_length=9, max_length=9)
    wrist_rad: tuple[float, ...] = Field(min_length=9, max_length=9)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.release_s >= self.tempo_s:
            raise ValueError("Expected release before impact")
        return self


@dataclass(frozen=True)
class Delivery:
    """Pre-contact response and sampled engineering demands."""

    trajectory: Trajectory
    peak_torque_nm: float
    torque_limit_nm: float
    rom_deg: float
    rom_limit_deg: float
    input_hash: str


class ClubResponse(Protocol):
    """One fixed controller across designs, with no access to observation data."""

    @property
    def delivery_model(self) -> Literal["adaptive"]: ...

    def predict(self, club: AssembledClub) -> Delivery: ...


class _Design(_Contract):
    total_mass_kg: PositiveFloat
    balance_point_m: PositiveFloat
    moi_butt_kg_m2: PositiveFloat
    trimmed_length_m: PositiveFloat


def parameters(club: AssembledClub) -> _Design:
    """Only the four inputs visible to this rigid model define a distinct design."""
    design = _Design.model_validate(club, from_attributes=True)
    if design.moi_butt_kg_m2 < design.total_mass_kg * design.balance_point_m**2:
        raise ValueError("Expected physical butt inertia")
    return design


@dataclass(frozen=True)
class _Crossing:
    value: Callable[[np.ndarray], float]
    terminal: bool = True
    direction: int = 1

    def __call__(self, t: float, y: np.ndarray) -> float:
        return self.value(y)


class AdaptiveDelivery(_Contract):
    """Forward dynamics with velocity-limited joint feedback and hard ROM screens."""

    delivery_model: ClassVar[Literal["adaptive"]] = "adaptive"
    arm: Drive = Drive(stall_nm=100, free_rad_s=18, lower_rad=-2.3, upper_rad=1.4)
    wrist: Drive = Drive(stall_nm=23, free_rad_s=30, lower_rad=-2.2, upper_rad=1)

    def _torques(self, q: float, w: float, u: float, v: float) -> tuple[float, float]:
        arm = self.arm.limit(110 * (0.35 - q) - 7 * u, u)
        return arm, self.wrist.limit(28 * (0.15 - w) - 1.5 * v, v)

    def _margin(self, y: Sequence[float] | np.ndarray) -> float:
        q, w = y[:2]
        return min(
            q - self.arm.lower_rad,
            self.arm.upper_rad - q,
            w - self.wrist.lower_rad,
            self.wrist.upper_rad - w,
        )

    def predict(self, club: AssembledClub) -> Delivery:
        """Stop at the first upward vertical crossing. Never clamp or extrapolate poses."""
        design = parameters(club)
        m, r = design.total_mass_kg, design.balance_point_m
        j, length = design.moi_butt_kg_m2, design.trimmed_length_m
        h = _LENGTH * m * r
        if self._margin(_START) <= 0:
            raise ValueError("Start outside ROM envelope")

        def rates(t: float, y: np.ndarray) -> tuple[float, ...]:
            q, w, u, v = y
            arm, wrist = self._torques(q, w, u, v)
            # Relative wrist coordinate. Butt inertia already includes translation from CG.
            a = (_MASS / 3 + m) * _LENGTH**2 + j + 2 * h * cos(w)
            b = j + h * cos(w)
            gravity = GRAVITY_M_S2 * m * r * sin(q + w)
            p = (
                arm
                + h * sin(w) * v * (2 * u + v)
                - gravity
                - GRAVITY_M_S2 * (_MASS / 2 + m) * _LENGTH * sin(q)
            )
            d = wrist - h * sin(w) * u * u - gravity
            det = a * j - b * b
            if not isfinite(det) or det <= 0:
                raise ValueError("Invalid mass matrix")
            return u, v, (j * p - b * d) / det, (a * d - b * p) / det

        events = (
            _Crossing(lambda y: y[0] + y[1]),
            _Crossing(lambda y: y[1] - _START[1] / 2, terminal=False),
            _Crossing(lambda y: -self._margin(y)),
        )
        run = solve_ivp(
            rates,
            (0, 1),
            _START,
            events=events,
            dense_output=True,
            max_step=0.001,
            rtol=1e-9,
            atol=1e-11,
        )
        if not run.success or run.sol is None or run.t_events is None:
            raise ValueError("Integration did not return a trajectory and events")
        impact, release, violation = run.t_events
        if len(violation) or any(self._margin(y) <= 0 for y in run.y.T):
            raise ValueError("Delivery reached ROM envelope")
        if len(impact) != 1 or len(release) != 1:
            raise ValueError("Expected one release and impact within one second")
        q, w, u, v = run.y[:, -1]
        tip = length * (u + v)
        speed = hypot(
            _LENGTH * u * cos(q) + tip * cos(q + w),
            _LENGTH * u * sin(q) + tip * sin(q + w),
        )
        poses = run.sol(np.linspace(0, impact[0], 9))
        trace = Trajectory(
            tempo_s=impact[0],
            release_s=release[0],
            impact_speed_mps=speed,
            arm_rad=tuple(poses[0]),
            wrist_rad=tuple(poses[1]),
        )
        drives = self.arm, self.wrist
        key = f"planar-v1|{design.model_dump_json()}|{self.model_dump_json()}"
        return Delivery(
            trajectory=trace,
            peak_torque_nm=max(abs(t) for y in run.y.T for t in self._torques(*y)),
            torque_limit_nm=max(d.stall_nm for d in drives),
            rom_deg=degrees(max(np.ptp(run.y[:2], axis=1))),
            rom_limit_deg=degrees(max(d.upper_rad - d.lower_rad for d in drives)),
            input_hash=sha256(key.encode()).hexdigest(),
        )


@dataclass(frozen=True)
class ChangeScore:
    """Worst channel over all held-out clubs relative to unchanged delivery."""

    worst_relative_error: float

    @property
    def passed(self) -> bool:
        return self.worst_relative_error < 0.5


Trial = tuple[AssembledClub, Trajectory]


def assess_changes(
    response: ClubResponse,
    reference: Trial,
    held_out: Sequence[Trial],
    *,
    calibration: Sequence[AssembledClub] = (),
) -> ChangeScore:
    """Compare paired changes, withholding entire physical builds from calibration."""
    baseline, observed = reference
    seen = {parameters(c) for c in (*calibration, baseline)}
    if len(held_out) < 2:
        raise ValueError("Expected at least two held-out clubs")
    for club, _ in held_out:
        key = parameters(club)
        if key in seen:
            raise ValueError("Expected disjoint held-out clubs")
        seen.add(key)
    predicted = response.predict(baseline).trajectory
    worst = 0.0
    for club, actual in held_out:
        estimate = response.predict(club).trajectory
        for channel in Trajectory.model_fields:
            expected = np.subtract(getattr(actual, channel), getattr(observed, channel))
            delta = np.subtract(getattr(estimate, channel), getattr(predicted, channel))
            signal = np.linalg.norm(expected)
            if signal <= 1e-9 or not isfinite(signal):
                raise ValueError(f"Insufficient change signal in {channel}")
            error = float(np.linalg.norm(delta - expected) / signal)
            if not isfinite(error):
                raise ValueError("Non-finite change error")
            worst = max(worst, error)
    return ChangeScore(worst)
