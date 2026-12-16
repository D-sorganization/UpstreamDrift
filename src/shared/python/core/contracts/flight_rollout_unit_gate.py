"""Fail-closed SI ↔ imperial dimensional gate for flight and rollout results.

Issue #15443 (parent #15150). The solvers work in SI (m, s, rad, m/s, rad/s);
the display surfaces show yards, mph, degrees and rpm. This module is the one
boundary between the two:

- :func:`admit_si_flight_rollout` admits a mapping tagged ``unit_system="SI"``
  and returns an immutable float64 :class:`SiFlightRolloutRecord`.
- :func:`project_to_imperial_display` turns an SI record into a terminal
  :class:`ImperialFlightRolloutDisplay` DTO.
- :func:`reconstruct_si_from_imperial_display` inverts the projection exactly
  (``rtol=1e-12``) and re-admits the result through the same SI gate.

Every check is an explicit ``if``/``raise`` so enforcement survives
``python -O``. The SI envelope doubles as a unit-leak sentinel: an mph value in
an m/s field, degrees in a radian field, rpm in a rad/s field or a yards-scale
distance past 450 m all fall outside it.

Conversion factors are reused from :mod:`src.shared.python.core.physics_constants`
(NIST exact definitions) rather than redefined; only rpm → rad/s is new here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np

from src.shared.python.core import physics_constants as _pc

__all__ = [
    "DEG_TO_RAD",
    "DISTANCE_CLOSURE_ATOL",
    "MPH_TO_MPS",
    "RPM_TO_RAD_S",
    "YD_TO_M",
    "DimensionalGateError",
    "ImperialFlightRolloutDisplay",
    "SiFlightRolloutRecord",
    "admit_si_flight_rollout",
    "project_to_imperial_display",
    "reconstruct_si_from_imperial_display",
]

# Exact conversion factors (single authority; inverted by division, never by
# a separately rounded reciprocal, so the round trip is exact to 1e-12).
MPH_TO_MPS: float = float(_pc.MPH_TO_MPS)  # 0.44704 m/s per mph (exact)
YD_TO_M: float = float(_pc.YARD_TO_M)  # 0.9144 m per yd (exact)
DEG_TO_RAD: float = float(_pc.DEG_TO_RAD)  # pi / 180
RPM_TO_RAD_S: float = 2.0 * math.pi / 60.0  # one revolution per minute

# Additive closure tolerance for total = carry + roll, in the record's unit.
DISTANCE_CLOSURE_ATOL: float = 1e-9

# SI envelope / unit-leak sentinels (#15443 slice 3). Each ceiling sits above
# World Long Drive extremes but below the value an un-converted imperial
# number of a normal shot would carry into the SI field.
_MAX_CLUB_SPEED_MPS: float = 75.0  # ~167.8 mph; a 112 mph leak reads 112
_MAX_BALL_SPEED_MPS: float = 110.0  # ~246 mph; a 167 mph leak reads 167
_MAX_ABS_LAUNCH_RAD: float = math.pi / 2  # exclusive; a 10.9 deg leak reads 10.9
_MAX_ABS_SPIN_RAD_S: float = 2000.0  # ~19 100 rpm; a 2680 rpm leak reads 2680
_MAX_DISTANCE_M: float = 450.0  # ~492 yd; beyond any carry plus roll

_SI_TAG = "SI"
_DISPLAY_TAG = "IMPERIAL_DISPLAY"


class DimensionalGateError(ValueError):
    """An API-boundary payload violated the SI / imperial dimensional contract."""


@dataclass(frozen=True, slots=True)
class SiFlightRolloutRecord:
    """Admitted SI flight and rollout result; all fields are builtin floats."""

    unit_system: Literal["SI"]
    club_speed_mps: float
    ball_speed_mps: float
    launch_angle_rad: float
    backspin_rad_s: float
    sidespin_rad_s: float
    carry_m: float
    roll_m: float
    total_m: float
    smash_factor: float


@dataclass(frozen=True, slots=True)
class ImperialFlightRolloutDisplay:
    """Terminal display DTO; solvers never consume it."""

    unit_system: Literal["IMPERIAL_DISPLAY"]
    club_speed_mph: float
    ball_speed_mph: float
    launch_angle_deg: float
    backspin_rpm: float
    sidespin_rpm: float
    carry_yd: float
    roll_yd: float
    total_yd: float
    smash_factor: float


def _require_finite_float(
    raw: object, name: str, lo: float, hi: float, *, strict_hi: bool = False
) -> float:
    """Return ``raw`` as a finite builtin float inside ``[lo, hi]``.

    Booleans (``bool`` and ``np.bool_``) and non-real types are rejected before
    any coercion. ``strict_hi`` makes the upper bound exclusive.
    """
    if isinstance(raw, (bool, np.bool_)):
        raise DimensionalGateError(f"{name} must be a real number, got a boolean")
    if not isinstance(raw, (int, float, np.integer, np.floating)):
        raise DimensionalGateError(
            f"{name} must be a real number, got {type(raw).__name__}"
        )
    value = float(raw)
    if not math.isfinite(value):
        raise DimensionalGateError(f"{name} must be finite, got {value!r}")
    above = value >= hi if strict_hi else value > hi
    if value < lo or above:
        bracket = ")" if strict_hi else "]"
        raise DimensionalGateError(
            f"{name}={value!r} outside SI envelope [{lo}, {hi}{bracket}; "
            "check for an un-converted imperial value"
        )
    return value


def _require_distance_closure(
    carry: float, roll: float, total: float, unit: str
) -> None:
    """Require ``carry, roll >= 0``, ``carry <= total`` and ``total == carry + roll``."""
    if carry < 0.0 or roll < 0.0:
        raise DimensionalGateError(
            f"carry and roll must be non-negative, got {carry!r}, {roll!r} {unit}"
        )
    if carry > total:
        raise DimensionalGateError(f"carry {carry!r} exceeds total {total!r} {unit}")
    gap = abs(total - (carry + roll))
    if gap > DISTANCE_CLOSURE_ATOL:
        raise DimensionalGateError(
            f"distance closure failed: |total - (carry + roll)| = {gap!r} {unit} "
            f"> {DISTANCE_CLOSURE_ATOL}"
        )


def _require_tag(value: object, expected: str) -> None:
    if value != expected or not isinstance(value, str):
        raise DimensionalGateError(f"unit_system must be {expected!r}, got {value!r}")


def _field(payload: Mapping[str, object], name: str) -> object:
    if name not in payload:
        raise DimensionalGateError(f"missing required field {name}")
    return payload[name]


def _smash_factor(ball_speed: float, club_speed: float) -> float:
    return ball_speed / club_speed if club_speed > 0.0 else 0.0


def admit_si_flight_rollout(payload: Mapping[str, object]) -> SiFlightRolloutRecord:
    """Admit an SI-tagged flight/rollout payload at the API boundary.

    Preconditions: ``payload`` is a mapping with ``unit_system == "SI"``; every
    scalar is a finite real number inside the SI envelope; a ball speed above
    zero requires a club speed above zero.

    Postconditions: the record holds builtin floats, ``total_m`` equals
    ``carry_m + roll_m`` within :data:`DISTANCE_CLOSURE_ATOL`, ``smash_factor``
    is ``ball/club`` (``0.0`` when the club speed is zero), and ``payload`` is
    not mutated.
    """
    if not isinstance(payload, Mapping):
        raise DimensionalGateError(
            f"payload must be a mapping, got {type(payload).__name__}"
        )
    _require_tag(payload.get("unit_system"), _SI_TAG)

    def get(name: str, lo: float, hi: float, *, strict_hi: bool = False) -> float:
        return _require_finite_float(
            _field(payload, name), name, lo, hi, strict_hi=strict_hi
        )

    club = get("club_speed_mps", 0.0, _MAX_CLUB_SPEED_MPS)
    ball = get("ball_speed_mps", 0.0, _MAX_BALL_SPEED_MPS)
    launch = get(
        "launch_angle_rad", -_MAX_ABS_LAUNCH_RAD, _MAX_ABS_LAUNCH_RAD, strict_hi=True
    )
    if launch <= -_MAX_ABS_LAUNCH_RAD:
        raise DimensionalGateError(f"launch_angle_rad={launch!r} must exceed -pi/2")
    backspin = get("backspin_rad_s", -_MAX_ABS_SPIN_RAD_S, _MAX_ABS_SPIN_RAD_S)
    sidespin = get("sidespin_rad_s", -_MAX_ABS_SPIN_RAD_S, _MAX_ABS_SPIN_RAD_S)
    carry = get("carry_m", 0.0, _MAX_DISTANCE_M)
    roll = get("roll_m", 0.0, _MAX_DISTANCE_M)
    total = get("total_m", 0.0, _MAX_DISTANCE_M)

    if club == 0.0 and ball != 0.0:
        raise DimensionalGateError(
            "club_speed_mps is zero but ball_speed_mps is not; smash factor undefined"
        )
    _require_distance_closure(carry, roll, total, "m")

    return SiFlightRolloutRecord(
        unit_system="SI",
        club_speed_mps=club,
        ball_speed_mps=ball,
        launch_angle_rad=launch,
        backspin_rad_s=backspin,
        sidespin_rad_s=sidespin,
        carry_m=carry,
        roll_m=roll,
        total_m=total,
        smash_factor=_smash_factor(ball, club),
    )


def project_to_imperial_display(
    record: SiFlightRolloutRecord,
) -> ImperialFlightRolloutDisplay:
    """Project an admitted SI record to the yards / mph / deg / rpm display DTO.

    Postconditions: ``total_yd == carry_yd + roll_yd`` within
    :data:`DISTANCE_CLOSURE_ATOL`; ``smash_factor`` is carried unchanged.
    """
    if not isinstance(record, SiFlightRolloutRecord):
        raise DimensionalGateError(
            f"record must be a SiFlightRolloutRecord, got {type(record).__name__}"
        )
    _require_tag(record.unit_system, _SI_TAG)
    display = ImperialFlightRolloutDisplay(
        unit_system="IMPERIAL_DISPLAY",
        club_speed_mph=record.club_speed_mps / MPH_TO_MPS,
        ball_speed_mph=record.ball_speed_mps / MPH_TO_MPS,
        launch_angle_deg=record.launch_angle_rad / DEG_TO_RAD,
        backspin_rpm=record.backspin_rad_s / RPM_TO_RAD_S,
        sidespin_rpm=record.sidespin_rad_s / RPM_TO_RAD_S,
        carry_yd=record.carry_m / YD_TO_M,
        roll_yd=record.roll_m / YD_TO_M,
        total_yd=record.total_m / YD_TO_M,
        smash_factor=record.smash_factor,
    )
    _require_distance_closure(display.carry_yd, display.roll_yd, display.total_yd, "yd")
    return display


def reconstruct_si_from_imperial_display(
    display: ImperialFlightRolloutDisplay,
) -> SiFlightRolloutRecord:
    """Invert :func:`project_to_imperial_display` and re-admit through the SI gate.

    Preconditions: ``display`` is tagged ``"IMPERIAL_DISPLAY"`` and its
    distances close. Postcondition: the SI record satisfies every
    :func:`admit_si_flight_rollout` contract.
    """
    if not isinstance(display, ImperialFlightRolloutDisplay):
        raise DimensionalGateError(
            "display must be an ImperialFlightRolloutDisplay, got "
            f"{type(display).__name__}"
        )
    _require_tag(display.unit_system, _DISPLAY_TAG)
    _require_distance_closure(display.carry_yd, display.roll_yd, display.total_yd, "yd")
    return admit_si_flight_rollout(
        {
            "unit_system": _SI_TAG,
            "club_speed_mps": display.club_speed_mph * MPH_TO_MPS,
            "ball_speed_mps": display.ball_speed_mph * MPH_TO_MPS,
            "launch_angle_rad": display.launch_angle_deg * DEG_TO_RAD,
            "backspin_rad_s": display.backspin_rpm * RPM_TO_RAD_S,
            "sidespin_rad_s": display.sidespin_rpm * RPM_TO_RAD_S,
            "carry_m": display.carry_yd * YD_TO_M,
            "roll_m": display.roll_yd * YD_TO_M,
            "total_m": display.total_yd * YD_TO_M,
        }
    )
