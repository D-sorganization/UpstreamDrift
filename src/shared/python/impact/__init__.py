"""Swept face-ball impact for sampled motions (Epic #16082, PR-C1).

Pipeline: locate the swept face/ball contact *between* motion samples
(``dt <= 1/60 s``, :func:`sweep_face_ball_contact`), resolve it as a
single linear-and-angular impulse (:func:`resolve_single_impact`), audit
the impulse balance independently from the emitted states
(:func:`audit_impulse_balance`) and only then initialize ball flight from
the verified outgoing velocity and spin (:func:`verified_ball_launch`).

Engine-agnostic: it consumes face poses and emits the shared
``LaunchConditions`` DTO; it never runs a simulator itself.
"""

from __future__ import annotations

from dataclasses import dataclass

from .ball_launch import BallLaunchError, VerifiedBallLaunch, verified_ball_launch
from .impulse_balance import (
    ImpactModelParams,
    ImpulseBalanceLedger,
    ResolvedImpact,
    audit_impulse_balance,
    resolve_single_impact,
)
from .swept_contact import (
    MAX_SAMPLE_INTERVAL_S,
    FaceSample,
    SweptContact,
    Vector,
    sweep_face_ball_contact,
)


@dataclass(frozen=True)
class SweptImpactEvent:
    """One face/ball event: located contact, impulse, ledger, launch."""

    contact: SweptContact
    impact: ResolvedImpact
    ledger: ImpulseBalanceLedger
    launch: VerifiedBallLaunch


def impact_event_from_samples(
    before: FaceSample,
    after: FaceSample,
    ball_centre_m: Vector,
    params: ImpactModelParams | None = None,
    *,
    club_angular_velocity_radps: Vector = (0.0, 0.0, 0.0),
    swing_span_s: tuple[float, float] | None = None,
) -> SweptImpactEvent | None:
    """Detect the swept contact in ``[before, after]`` and resolve it.

    Returns ``None`` when the swept face never reaches the ball inside
    the sample interval; otherwise the event always carries the ledger
    and the gated launch record (check ``launch.verified`` before
    consuming ``launch.launch_conditions``).
    """
    if params is None:
        params = ImpactModelParams()
    contact = sweep_face_ball_contact(
        before,
        after,
        ball_centre_m=ball_centre_m,
        ball_radius_m=params.ball_radius_m,
    )
    if contact is None:
        return None
    impact = resolve_single_impact(
        contact,
        params,
        club_angular_velocity_radps=club_angular_velocity_radps,
        swing_span_s=swing_span_s,
    )
    ledger = audit_impulse_balance(impact)
    launch = verified_ball_launch(impact, ledger)
    return SweptImpactEvent(
        contact=contact, impact=impact, ledger=ledger, launch=launch
    )


__all__ = [
    "MAX_SAMPLE_INTERVAL_S",
    "BallLaunchError",
    "FaceSample",
    "ImpactModelParams",
    "ImpulseBalanceLedger",
    "ResolvedImpact",
    "SweptContact",
    "SweptImpactEvent",
    "VerifiedBallLaunch",
    "audit_impulse_balance",
    "impact_event_from_samples",
    "resolve_single_impact",
    "sweep_face_ball_contact",
    "verified_ball_launch",
]
