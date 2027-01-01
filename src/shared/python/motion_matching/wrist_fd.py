"""Hold-level wrist actuator constraints for same-input FD matching (#18298)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.biomechanics.grip_wrench import GripAnalysis

Array = NDArray[np.float64]
Passive = Callable[[Array, Array], Array]


def _positive(*values: float) -> None:
    if any(
        isinstance(x, (bool, np.bool_))
        or not isinstance(x, (float, int, np.floating))
        or not np.isfinite(x)
        or x <= 0
        for x in values
    ):
        raise ValueError("expected positive finite physical limits")


@dataclass(frozen=True)
class WristLimits:
    """Spec-ordered, signed joint-axis efforts. Passive receives full q and v."""

    coordinates: tuple[str, ...]
    torque_nm: float
    slew_nm_s: float
    passive_nm: float
    impulse_nms: float
    source: str
    passive: Passive | None = None

    def __post_init__(self) -> None:
        _positive(self.torque_nm, self.slew_nm_s, self.passive_nm, self.impulse_nms)
        if (
            not isinstance(self.coordinates, tuple)
            or not self.coordinates
            or len(set(self.coordinates)) != len(self.coordinates)
            or any(not isinstance(c, str) or not c.strip() for c in self.coordinates)
        ):
            raise ValueError("expected unique wrist coordinates")
        if not self.source.strip():
            raise ValueError("limit and calibration source required")

    def manifest(self) -> dict[str, Any]:
        """Record caps, calibration and passive mode for replay."""
        return {**vars(self), "passive": self.passive is not None}


def bounded_source(
    controller: Callable[[float, Array, Array], Array],
    order: tuple[str, ...],
    dt: float,
    limits: WristLimits,
) -> Callable[[int, float, Array, Array], Array]:
    """Create fresh hold history for one rollout, including impact holds."""
    _positive(dt)
    cols = np.array([order.index(c) for c in limits.coordinates])
    previous = np.zeros(len(cols))
    delta = dt * limits.slew_nm_s
    impulse_cap = limits.impulse_nms / dt
    index = 0

    def source(j: int, t: float, q: Array, v: Array) -> Array:
        nonlocal previous, index
        if j != index or t != j * dt:
            raise ValueError("nonconsecutive effort hold")
        raw = np.asarray(controller(t, q, v))
        if (
            raw.shape != (len(order),)
            or raw.dtype.kind not in "iuf"
            or not np.isfinite(raw).all()
        ):
            raise ValueError("invalid controller effort")
        effort = raw.astype(float)
        passive: Array = np.zeros_like(previous)
        if limits.passive is not None:
            passive = np.asarray(limits.passive(q, v))
            if (
                passive.shape != previous.shape
                or passive.dtype.kind not in "iuf"
                or not np.isfinite(passive).all()
                or np.any(np.abs(passive.astype(float)) > limits.passive_nm)
            ):
                raise ValueError("invalid or excessive passive wrist torque")
        # Bound total internal impulse as well as motor torque. Empty feasible
        # sets are refusals, never a silent relaxation at a blurred sample.
        lo = np.maximum(
            np.maximum(previous - delta, -limits.torque_nm), -impulse_cap - passive
        )
        hi = np.minimum(
            np.minimum(previous + delta, limits.torque_nm), impulse_cap - passive
        )
        if np.any(lo > hi):
            raise ValueError("infeasible wrist impulse and slew bounds")
        motor = np.clip(effort[cols] - passive, lo, hi)
        effort[cols] = motor + passive
        previous = motor
        index += 1
        return effort

    return source


def wrist_report(
    grip: GripAnalysis, *, lead_side: str, force_n: float, torque_nm: float
) -> dict[str, Any]:
    """Net world-frame club wrench first, then feasible free-moment intervals."""
    from src.shared.python.estimation.wrist_identifiability import hand_load_ambiguity

    _positive(force_n, torque_nm)
    if (
        lead_side not in ("L", "R")
        or grip.left is None
        or grip.right is None
        or grip.midpoint_m is None
        or grip.net_force_n is None
        or grip.couple_at_midpoint_nm is None
    ):
        raise ValueError("both grip points, lead side and net wrench required")
    lead, trail = (
        (grip.left, grip.right) if lead_side == "L" else (grip.right, grip.left)
    )
    origin = np.asarray(grip.midpoint_m)
    wrench = np.array([*grip.net_force_n, *grip.couple_at_midpoint_nm])
    load = hand_load_ambiguity(
        np.asarray(lead.point_m) - origin,
        np.asarray(trail.point_m) - origin,
        wrench,
        force_n,
        torque_nm,
    )
    return {
        "net_wrench_at_midpoint": wrench.tolist(),
        "midpoint_m": origin.tolist(),
        "torque_intervals_nm": {k: v for k, v in load.intervals.items() if "_t" in k},
        "nullity": load.nullity,
    }
