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
    if not (math.isfinite(rtol) and math.isfinite(atol)) or rtol < 0.0 or atol < 0.0:
        raise ValueError("Tolerances must be finite and non-negative")
    if not sweep:
        raise ValueError("Expected at least one swept result")
    labels: dict[str, LimitVerdict] = {}
    for name, raw in sweep.items():
        values = np.asarray(raw, dtype=float)
        if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
            raise ValueError(f"Expected at least two finite sweep values for {name}")
        spread = float(values.max() - values.min())
        threshold = atol + rtol * float(np.abs(values).max())
        labels[name] = "limit_determined" if spread > threshold else "limit_independent"
    return labels
