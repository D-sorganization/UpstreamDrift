"""Single-impulse impact resolution with a linear/angular balance audit (#16082 PR-C1).

The swept contact is resolved as ONE impulsive exchange at the contact
point, applied equal-and-opposite to ball and face. The normal part
delegates to the governed primitive
(:func:`impact_parameters.ball_impact.collision_impulse`) so the club-side
replay force stays identical across engines (DRY). The tangential part is
the standard sliding/sticking friction impulse

    j_t = min(mu * j_n, |u| / (1/m_b + |r_cb x t|^2/I_b + 1/m_eff + |r_c x t|^2/I_c))

with ``u`` the face's in-plane slip velocity at the contact point (the
ball starts at rest). The stick branch extinguishes the slip; the slide
branch saturates the friction cone. Ball spin follows from the angular
impulse ``I_b d omega = r_cb x J`` about the ball centre, which is what
turns loft into backspin.

Model idealizations (audited, not hidden): the club head enters as a
point mass ``m_eff`` (the plant's effective mass along the normal, owned
by the caller) plus a scalar MOI about its centre, whose rotational
compliance |r_c x d|^2/I_c enters both the normal and stick denominators
(#16259); positions are frozen
during the 0.45 ms impulse; the head's twist response is not fed back
into the slip solve; the ball is initially at rest with no spin.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.shared.python.core.contracts import ensure
from src.shared.python.core.physics_constants import (
    DRIVER_COR,
    DRIVER_MOI_KG_M2,
    GOLF_BALL_MOMENT_OF_INERTIA_KG_M2,
)
from src.shared.python.impact.swept_contact import SweptContact, Vector
from src.shared.python.impact_parameters.ball_impact import (
    BALL_MASS_KG,
    CONTACT_DURATION_S,
    BallSpec,
    FaceContact,
    collision_impulse,
)
from src.shared.python.model_appearance.ball import BALL_RADIUS_M

Array = NDArray[np.float64]


def _kinetic(mass: float, velocity: Array) -> float:
    return 0.5 * mass * float(velocity @ velocity)


def _rotational_compliance(lever: Array, direction: Array, moi: float) -> float:
    """Spin-induced compliance ``|r x d|^2 / I`` along unit ``direction``."""
    arm = np.cross(lever, direction)
    return float(arm @ arm) / moi


def _stick_impulse(
    slip_dir: Array,
    slip_speed: float,
    params: ImpactModelParams,
    lever_ball: Array,
    lever_club: Array,
) -> float:
    """Tangential impulse that extinguishes the slip (sticking branch)."""
    compliance = (
        1.0 / params.ball_mass_kg
        + _rotational_compliance(lever_ball, slip_dir, params.ball_moi_kg_m2)
        + 1.0 / params.club_effective_mass_kg
        + _rotational_compliance(lever_club, slip_dir, params.club_moi_kg_m2)
    )
    return slip_speed / compliance


def _tangential_impulse(
    face_point_velocity: Array,
    normal: Array,
    normal_impulse_n_s: float,
    params: ImpactModelParams,
    lever_ball: Array,
    lever_club: Array,
) -> tuple[Array, str]:
    """Return the friction impulse and its stick/slide state."""
    slip = face_point_velocity - float(face_point_velocity @ normal) * normal
    slip_speed = float(np.linalg.norm(slip))
    if slip_speed <= 1e-12:
        return np.zeros(3), "stick"
    slip_dir = slip / slip_speed
    stick = _stick_impulse(slip_dir, slip_speed, params, lever_ball, lever_club)
    cone = params.friction_coefficient * normal_impulse_n_s
    tangent = np.asarray(slip_dir * min(cone, stick), dtype=float)
    return tangent, "slide" if cone < stick else "stick"


@dataclass(frozen=True)
class ImpactModelParams:
    """SI parameters for one face/ball impulse (defaults: driver)."""

    cor: float = float(DRIVER_COR)
    friction_coefficient: float = 0.4
    ball_mass_kg: float = BALL_MASS_KG
    ball_radius_m: float = BALL_RADIUS_M
    ball_moi_kg_m2: float = float(GOLF_BALL_MOMENT_OF_INERTIA_KG_M2)
    club_effective_mass_kg: float = 0.200
    club_moi_kg_m2: float = float(DRIVER_MOI_KG_M2)

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = float(getattr(self, name))
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, value)
        if not 0.0 < self.cor <= 1.0:
            raise ValueError("cor must lie in (0, 1]")
        if not 0.0 <= self.friction_coefficient <= 1.0:
            raise ValueError("friction_coefficient must lie in [0, 1]")
        for name in (
            "ball_mass_kg",
            "ball_radius_m",
            "ball_moi_kg_m2",
            "club_effective_mass_kg",
            "club_moi_kg_m2",
        ):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class ResolvedImpact:
    """One impulse event: the exchange, pre/post states, energy book."""

    contact: SweptContact
    params: ImpactModelParams
    normal_impulse_n_s: float
    tangent_impulse_n_s: Array
    friction_state: str
    club_spin_before_radps: Array
    ball_velocity_after_mps: Array
    ball_spin_after_radps: Array
    club_velocity_after_mps: Array
    club_spin_after_radps: Array
    closing_speed_mps: float
    separation_speed_mps: float
    energy_before_j: float
    energy_after_j: float

    def __post_init__(self) -> None:
        for name in (
            "tangent_impulse_n_s",
            "club_spin_before_radps",
            "ball_velocity_after_mps",
            "ball_spin_after_radps",
            "club_velocity_after_mps",
            "club_spin_after_radps",
        ):
            arr = np.asarray(getattr(self, name), dtype=float).reshape(-1)
            if arr.shape != (3,) or not np.isfinite(arr).all():
                raise ValueError(f"{name} must be a finite 3-vector")
            object.__setattr__(self, name, arr)
        for name in (
            "normal_impulse_n_s",
            "closing_speed_mps",
            "separation_speed_mps",
            "energy_before_j",
            "energy_after_j",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, value)
        if self.normal_impulse_n_s < 0.0:
            raise ValueError("normal_impulse_n_s must be non-negative")
        if self.closing_speed_mps <= 0.0:
            raise ValueError("closing_speed_mps must be positive")
        if self.separation_speed_mps < 0.0:
            raise ValueError("separation_speed_mps must be non-negative")
        if self.energy_before_j < 0.0 or self.energy_after_j < 0.0:
            raise ValueError("energies must be non-negative")

    @property
    def impulse_on_ball_n_s(self) -> Array:
        """The single impulse applied to the ball at the contact point."""
        return (
            self.normal_impulse_n_s * self.contact.contact_normal_m
            + self.tangent_impulse_n_s
        )

    @property
    def impulse_on_club_n_s(self) -> Array:
        """The reaction impulse on the club: equal and opposite to the ball's."""
        return -self.impulse_on_ball_n_s


def _ensure_contact_point_separation(impact: ResolvedImpact, lever_club: Array) -> None:
    """Enforce the emitted separation speed is the contact-point normal velocity."""
    normal = impact.contact.contact_normal_m
    ensure(
        impact.separation_speed_mps > 0.0,
        "the ball must separate from the face at the contact point "
        f"(separation {impact.separation_speed_mps:.6f} m/s)",
        value=impact.separation_speed_mps,
    )
    club_point_after = impact.club_velocity_after_mps + np.cross(
        impact.club_spin_after_radps, lever_club
    )
    ensure(
        abs(
            impact.separation_speed_mps
            - float((impact.ball_velocity_after_mps - club_point_after) @ normal)
        )
        <= 1e-9,
        "separation_speed_mps must be the contact-point relative normal velocity, "
        "not the club centre-of-mass velocity",
        value=impact.separation_speed_mps,
    )


def resolve_single_impact(
    contact: SweptContact,
    params: ImpactModelParams | None = None,
    *,
    club_angular_velocity_radps: Vector = (0.0, 0.0, 0.0),
    swing_span_s: tuple[float, float] | None = None,
) -> ResolvedImpact:
    """Apply one linear-and-angular impulse at the swept contact.

    Preconditions: ``contact.closing_speed_mps > 0`` (the face moves into
    the ball) and the ball at rest (the epic's tee-shot scope).
    Postconditions: the normal magnitude equals the governed primitive's
    for the same face state; the tangential impulse respects the friction
    cone; ``separation_speed_mps`` is the relative normal velocity at the
    contact point (including the head's post-impact spin), not at the club
    centre of mass; the emitted states satisfy
    :func:`audit_impulse_balance` to floating point.
    """
    params = ImpactModelParams() if params is None else params
    if contact.closing_speed_mps <= 0.0:
        raise ValueError(
            f"the face must be closing on the ball (closing speed "
            f"{contact.closing_speed_mps:.6f} m/s)"
        )
    normal = contact.contact_normal_m
    club_velocity = np.asarray(contact.face_velocity_mps, dtype=float)
    club_spin = np.asarray(club_angular_velocity_radps, dtype=float).reshape(-1)
    if club_spin.shape != (3,) or not np.isfinite(club_spin).all():
        raise ValueError("club_angular_velocity_radps must be a finite 3-vector")
    lever_club = contact.contact_point_m - contact.face_centre_m
    lever_ball = contact.contact_point_m - contact.ball_centre_m
    face_point_velocity = club_velocity + np.cross(club_spin, lever_club)

    m_ball, m_eff = params.ball_mass_kg, params.club_effective_mass_kg
    i_ball, i_club = params.ball_moi_kg_m2, params.club_moi_kg_m2

    span = swing_span_s or (
        contact.sample_interval_s[0],
        contact.time_s + CONTACT_DURATION_S + 1e-9,
    )
    # Normal compliance of the club at the contact point: translation plus
    # the rotation the off-centre lever excites, 1/m_eff + |r_c x n|^2 / I_c.
    # Using 1/m_eff alone lets the head spin up for free (#16259).
    normal_compliance = 1.0 / m_eff + _rotational_compliance(lever_club, normal, i_club)
    collision = collision_impulse(
        FaceContact(
            face_normal=normal,
            face_velocity_mps=face_point_velocity,
            application_point_m=contact.contact_point_m,
            effective_mass_kg=1.0 / normal_compliance,
        ),
        time_s=contact.time_s,
        swing_span_s=span,
        ball=BallSpec(mass_kg=m_ball, cor=params.cor, centre_m=contact.ball_centre_m),
    )
    j_normal = collision.impulse_magnitude_n_s

    tangent, friction_state = _tangential_impulse(
        face_point_velocity, normal, j_normal, params, lever_ball, lever_club
    )

    impulse_on_ball = j_normal * normal + tangent
    ball_velocity_after = impulse_on_ball / m_ball
    ball_spin_after: Array = np.asarray(
        np.cross(lever_ball, impulse_on_ball) / i_ball, dtype=float
    )
    club_velocity_after = club_velocity - impulse_on_ball / m_eff
    club_spin_after = club_spin - np.cross(lever_club, impulse_on_ball) / i_club
    club_point_velocity_after = club_velocity_after + np.cross(
        club_spin_after, lever_club
    )
    impact = ResolvedImpact(
        contact=contact,
        params=params,
        normal_impulse_n_s=j_normal,
        tangent_impulse_n_s=tangent,
        friction_state=friction_state,
        club_spin_before_radps=club_spin,
        ball_velocity_after_mps=ball_velocity_after,
        ball_spin_after_radps=ball_spin_after,
        club_velocity_after_mps=club_velocity_after,
        club_spin_after_radps=club_spin_after,
        closing_speed_mps=float(face_point_velocity @ normal),
        separation_speed_mps=float(
            (ball_velocity_after - club_point_velocity_after) @ normal
        ),
        energy_before_j=_kinetic(m_eff, club_velocity) + _kinetic(i_club, club_spin),
        energy_after_j=(
            _kinetic(m_ball, ball_velocity_after)
            + _kinetic(i_ball, ball_spin_after)
            + _kinetic(m_eff, club_velocity_after)
            + _kinetic(i_club, club_spin_after)
        ),
    )
    _ensure_contact_point_separation(impact, lever_club)
    return impact


@dataclass(frozen=True)
class ImpulseBalanceLedger:
    """Independent re-derivation of the impulse balance across one impact."""

    linear_residual_n_s: float
    angular_residual_n_m_s: float
    ball_angular_residual_n_m_s: float
    club_angular_residual_n_m_s: float
    energy_delta_j: float
    friction_cone_margin_n_s: float
    balanced: bool
    failures: tuple[str, ...]


def audit_impulse_balance(
    impact: ResolvedImpact, tolerance: float = 1e-9
) -> ImpulseBalanceLedger:
    """Re-derive the balance from the emitted pre/post states, not the solver.

    The ball enters at rest, so the exchanged impulses are recovered as
    ``J = m * delta v`` from the state changes themselves and the levers
    are the frozen contact geometry. ``balanced`` is True only when the
    linear balance closes (equal-and-opposite exchange), each body's
    angular-impulse identity closes, total angular momentum about the
    world origin is conserved, the recomputed system energy did not rise,
    and the tangential impulse stayed inside the friction cone.
    """
    if tolerance <= 0.0 or not np.isfinite(tolerance):
        raise ValueError("tolerance must be positive and finite")
    contact, params = impact.contact, impact.params
    m_ball, m_eff = params.ball_mass_kg, params.club_effective_mass_kg
    i_ball, i_club = params.ball_moi_kg_m2, params.club_moi_kg_m2
    pre_spin = impact.club_spin_before_radps

    j_ball = m_ball * impact.ball_velocity_after_mps
    j_club = m_eff * (impact.club_velocity_after_mps - contact.face_velocity_mps)
    lever_ball = contact.contact_point_m - contact.ball_centre_m
    lever_club = contact.contact_point_m - contact.face_centre_m
    spin_delta_ball = i_ball * impact.ball_spin_after_radps
    spin_delta_club = i_club * (impact.club_spin_after_radps - pre_spin)

    j_normal = float(j_ball @ contact.contact_normal_m)
    j_tangent = j_ball - j_normal * contact.contact_normal_m
    energy_delta = (
        _kinetic(m_ball, impact.ball_velocity_after_mps)
        + _kinetic(i_ball, impact.ball_spin_after_radps)
        + _kinetic(m_eff, impact.club_velocity_after_mps)
        + _kinetic(i_club, impact.club_spin_after_radps)
        - _kinetic(m_eff, contact.face_velocity_mps)
        - _kinetic(i_club, pre_spin)
    )
    residuals = (
        ("linear momentum", float(np.linalg.norm(j_ball + j_club)), "N s"),
        (
            "angular momentum",
            float(
                np.linalg.norm(
                    np.cross(contact.ball_centre_m, j_ball)
                    + np.cross(contact.face_centre_m, j_club)
                    + spin_delta_ball
                    + spin_delta_club
                )
            ),
            "N m s",
        ),
        (
            "ball angular-impulse",
            float(np.linalg.norm(spin_delta_ball - np.cross(lever_ball, j_ball))),
            "N m s",
        ),
        (
            "club angular-impulse",
            float(np.linalg.norm(spin_delta_club - np.cross(lever_club, j_club))),
            "N m s",
        ),
        ("energy rise", energy_delta, "J"),
        (
            "friction cone margin",
            float(np.linalg.norm(j_tangent)) - params.friction_coefficient * j_normal,
            "N s",
        ),
    )
    failures = tuple(
        f"{name} failed by {value:.3e} {unit}"
        for name, value, unit in residuals
        if not np.isfinite(value) or value > tolerance
    )
    return ImpulseBalanceLedger(
        linear_residual_n_s=residuals[0][1],
        angular_residual_n_m_s=residuals[1][1],
        ball_angular_residual_n_m_s=residuals[2][1],
        club_angular_residual_n_m_s=residuals[3][1],
        energy_delta_j=energy_delta,
        friction_cone_margin_n_s=residuals[5][1],
        balanced=not failures,
        failures=failures,
    )


__all__ = [
    "ImpactModelParams",
    "ImpulseBalanceLedger",
    "ResolvedImpact",
    "audit_impulse_balance",
    "resolve_single_impact",
]
