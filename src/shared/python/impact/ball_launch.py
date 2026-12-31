"""Verified outgoing velocity/spin for real ball flight (#16082 PR-C1).

Turns one :class:`ResolvedImpact` into the flight simulator's init DTO
(:class:`physics.ball_launch_conditions.LaunchConditions`) only after the
impulse-balance ledger closes and the launch itself passes its gates.
A failed gate returns an unverified record with ``launch_conditions is
None`` and names every violated check — callers must request the state
through :meth:`VerifiedBallLaunch.require_verified`, so a fabricated
outgoing velocity can never initialise a flight silently.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from src.shared.python.impact.impulse_balance import (
    ImpulseBalanceLedger,
    ResolvedImpact,
    audit_impulse_balance,
)
from src.shared.python.physics.ball_launch_conditions import LaunchConditions

Array = NDArray[np.float64]


class BallLaunchError(RuntimeError):
    """Raised when qualified launch state is requested from a failed gate."""


@dataclass(frozen=True)
class VerifiedBallLaunch:
    """Outcome of gating one impact's outgoing state for flight init."""

    time_s: float
    ball_centre_m: Array
    velocity_mps: Array
    spin_radps: Array
    ledger: ImpulseBalanceLedger
    verified: bool
    failures: tuple[str, ...]
    launch_conditions: LaunchConditions | None = field(default=None)

    def require_verified(self) -> LaunchConditions:
        """Return the flight init DTO, failing closed on an unverified event."""
        if not self.verified or self.launch_conditions is None:
            raise BallLaunchError(
                "impact launch state is unverified: " + "; ".join(self.failures)
            )
        return self.launch_conditions


def verified_ball_launch(
    impact: ResolvedImpact,
    ledger: ImpulseBalanceLedger | None = None,
) -> VerifiedBallLaunch:
    """Gate the impact's outgoing velocity/spin into flight init state.

    Preconditions: none beyond the dataclass contracts. Postconditions:
    ``verified`` is True only when the impulse-balance ledger closes, the
    ball leaves the face with positive speed and positive normal
    separation, and the decomposition into speed / launch angle /
    azimuth / spin rate / spin axis is finite; ``launch_conditions``
    carries SI speeds and radian angles with spin rate in RPM (the
    simulator's frozen unit contract). An optional ledger must agree with
    an independent audit of the current outgoing state.
    """
    current = audit_impulse_balance(impact)
    velocity = impact.ball_velocity_after_mps.copy()
    spin = impact.ball_spin_after_radps.copy()
    speed = float(np.linalg.norm(velocity))
    spin_rate = float(np.linalg.norm(spin))

    failures = list(current.failures)
    if ledger is not None and ledger != current:
        failures.append("supplied ledger differs from the current impulse balance")
    if not math.isfinite(spin_rate):
        failures.append("nonfinite outgoing ball spin")
    if not math.isfinite(speed) or speed <= 0.0:
        failures.append(f"no outgoing ball speed (|v| = {speed:.3e} m/s)")
    if impact.separation_speed_mps <= 0.0:
        failures.append(
            f"ball does not separate from the face (v_rel.n = "
            f"{impact.separation_speed_mps:.3e} m/s)"
        )

    launch_conditions: LaunchConditions | None = None
    if not failures:
        axis = spin / spin_rate if spin_rate > 1e-12 else np.array([0.0, -1.0, 0.0])
        launch_conditions = LaunchConditions(
            velocity=speed,
            launch_angle=math.asin(float(np.clip(velocity[2] / speed, -1.0, 1.0))),
            azimuth_angle=math.atan2(float(velocity[1]), float(velocity[0])),
            spin_rate=spin_rate * 60.0 / (2.0 * math.pi),
            spin_axis=axis,
        )
    return VerifiedBallLaunch(
        time_s=impact.contact.time_s,
        ball_centre_m=impact.contact.ball_centre_m.copy(),
        velocity_mps=velocity,
        spin_radps=spin,
        ledger=current,
        verified=not failures,
        failures=tuple(failures),
        launch_conditions=launch_conditions,
    )


__all__ = ["BallLaunchError", "VerifiedBallLaunch", "verified_ball_launch"]
