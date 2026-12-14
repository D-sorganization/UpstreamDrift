import math
from abc import ABC, abstractmethod

import numpy as np

from src.shared.python.contracts import ensure, require, require_finite
from src.shared.python.core.contracts import precondition
from src.shared.python.core.physics_constants import (
    GOLF_BALL_MASS_KG,
    GOLF_BALL_MOMENT_OF_INERTIA_KG_M2,
    GOLF_BALL_RADIUS_M,
)

from .types import ImpactModelType, ImpactParameters, PostImpactState, PreImpactState
from .contact_kinematics import (
    impact_offset_vector_3d,
    normal_effective_inverse_mass,
    pre_impact_contact_relative_velocity,
    reduced_normal_effective_mass,
)
from .utils import compute_effective_club_mass

# Rolling-without-slip tangential-impulse factor for a uniform solid sphere.
#
# Derivation (#7054). A tangential friction impulse ``J_f`` applied at the
# ball surface (lever arm = radius R) changes the contact-point tangential
# velocity by both a linear and an angular contribution:
#   * CoM tangential velocity change:        ΔV   = J_f / m
#   * surface speed from spin-up:            R·ΔΩ = J_f·R² / I
# Rolling without slip is reached when the contact point stops sliding, i.e.
# when ΔV + R·ΔΩ equals the effective tangential approach speed v_t:
#   J_f·(1/m + R²/I) = v_t   ⇒   J_f = v_t / (1/m + R²/I).
# For a uniform solid sphere I = (2/5)·m·R², so R²/I = 5/(2m) and
#   J_f = v_t / (1/m + 5/(2m)) = m·v_t · (2/7).
# Hence the rolling cap factor is 2/7 ≈ 0.2857 in the infinite-club-mass
# limit. The finite-club collision below also includes 1/m_club.
# Ref: classic rigid-body collision of a sphere, e.g. Cross, "Grip-slip
# behavior of a bouncing ball", Am. J. Phys. 70, 1093 (2002).
SPHERE_ROLLING_CAP_FACTOR = 2.0 / 7.0


def kelvin_voigt_damping_for_cor(
    stiffness: float, reduced_mass: float, cor: float
) -> float:
    """Damping coefficient c [N*s/m] giving a Kelvin-Voigt contact a given COR.

    For the linear oscillator ``mu*x'' + c*x' + k*x = 0`` released at first
    contact, the restitution is ``e = exp(-pi*zeta/sqrt(1 - zeta**2))`` with
    damping ratio ``zeta = c / (2*sqrt(k*mu))``. Inverting gives
    ``zeta = -ln(e) / sqrt(pi**2 + ln(e)**2)`` (Lankarani and Nikravesh,
    "A contact force model with hysteresis damping", Nonlinear Dyn. 5, 1994;
    Marhefka and Orin, "A compliant contact model with nonlinear damping",
    ICRA 1996).

    Preconditions:
        ``stiffness > 0``, ``reduced_mass > 0`` and ``0 < cor < 1``.
    Postconditions:
        Returns ``c > 0``; ``c`` grows as ``cor`` falls.
    """
    if stiffness <= 0.0 or reduced_mass <= 0.0:
        raise ValueError("stiffness and reduced_mass must be positive")
    if not 0.0 < cor < 1.0:
        raise ValueError(f"cor must lie strictly between 0 and 1, got {cor}")
    ln_e = math.log(cor)
    zeta = -ln_e / math.sqrt(math.pi**2 + ln_e**2)
    return 2.0 * zeta * math.sqrt(stiffness * reduced_mass)


class ImpactModel(ABC):
    """Abstract base class for impact models."""

    @abstractmethod
    def solve(
        self,
        pre_state: PreImpactState,
        params: ImpactParameters,
    ) -> PostImpactState:
        """Solve the impact and return post-impact state.

        Args:
            pre_state: Pre-impact state of ball and clubhead
            params: Impact model parameters

        Returns:
            Post-impact state
        """
        ...


class RigidBodyImpactModel(ImpactModel):
    """Rigid body collision with coefficient of restitution.

    Uses instantaneous impulse-momentum equations with COR
    to compute post-impact velocities. Off-center normal and tangential impulses
    apply a scalar-MOI torque impulse about the clubhead CG. Tangential contact
    still uses a translating club face normal; full gear-effect spin remains a
    separate heuristic layer.
    """

    def _compute_effective_club_mass(self, pre_state: PreImpactState) -> float:
        """Delegate to the shared scalar effective-mass helper at the contact point."""
        return compute_effective_club_mass(pre_state)

    def _compute_impulse(
        self,
        v_rel: np.ndarray,
        n: np.ndarray,
        reduced_normal_mass: float,
        cor: float,
    ) -> tuple[float, float]:
        """COR normal impulse ``j = (1 + e) * mu * (v_rel . n)``.

        Preconditions: ``0 <= cor <= 1`` (finite), effective reduced mass
        ``> 0`` (finite), and approaching contact ``v_rel . n >= 0``.
        Postcondition: ``j`` is finite and ``>= 0``.
        """
        if v_rel is None:
            raise ValueError("v_rel must be provided")
        require(
            math.isfinite(cor) and 0.0 <= cor <= 1.0,
            "Coefficient of restitution must be between 0 and 1",
            cor,
        )
        require(
            math.isfinite(reduced_normal_mass) and reduced_normal_mass > 0.0,
            "effective clubhead mass (reduced_normal_mass) must be positive",
            reduced_normal_mass,
        )
        v_approach = float(np.dot(v_rel, n))
        require(
            math.isfinite(v_approach) and v_approach >= 0.0,
            "clubhead and ball must be approaching at contact",
            v_approach,
        )
        j = float((1.0 + cor) * reduced_normal_mass * v_approach)
        ensure(
            math.isfinite(j) and j >= 0.0,
            "normal impulse must be finite and non-negative",
            j,
        )
        return j, v_approach

    def _compute_friction_impulse(
        self,
        pre_state: PreImpactState,
        v_rel: np.ndarray,
        v_approach: float,
        n: np.ndarray,
        j: float,
        friction_coefficient: float,
    ) -> np.ndarray:
        """Return surface impulse with finite ball and club translational mass.

        The no-slip cap includes both bodies' linear response and the ball's
        rotational response. Club spin-up from tangential contact torque uses
        the same scalar MOI path as the normal offset model.
        """
        if pre_state is None:
            raise ValueError("pre_state must be provided")
        # v_rel is already the club-minus-ball velocity at the contact point.
        slip = v_rel - v_approach * n
        slip_mag = float(np.linalg.norm(slip))
        if slip_mag <= 1e-12 or friction_coefficient == 0.0 or j <= 0.0:
            return np.zeros(3)
        inverse_effective_mass = (
            1.0 / GOLF_BALL_MASS_KG
            + normal_effective_inverse_mass(
                pre_state.clubhead_mass,
                float(pre_state.clubhead_moi),
                impact_offset_vector_3d(pre_state),
                slip / slip_mag,
            )
            + GOLF_BALL_RADIUS_M**2 / GOLF_BALL_MOMENT_OF_INERTIA_KG_M2
        )
        j_tangent = min(
            friction_coefficient * j,
            slip_mag / inverse_effective_mass,
        )
        return j_tangent * slip / slip_mag

    def _compute_energy_transfer(
        self,
        pre_ball_velocity: np.ndarray,
        post_ball_velocity: np.ndarray,
    ) -> float:
        if pre_ball_velocity is None:
            raise ValueError("pre_ball_velocity must be provided")
        ke_pre = 0.5 * GOLF_BALL_MASS_KG * np.dot(pre_ball_velocity, pre_ball_velocity)
        ke_post = (
            0.5 * GOLF_BALL_MASS_KG * np.dot(post_ball_velocity, post_ball_velocity)
        )
        return ke_post - ke_pre

    @precondition(
        lambda self, pre_state, params: pre_state.clubhead_mass > 0,
        "Clubhead mass must be positive",
    )
    @precondition(
        lambda self, pre_state, params: 0 <= params.cor <= 1,
        "Coefficient of restitution must be between 0 and 1",
    )
    @precondition(
        lambda self, pre_state, params: params.friction_coefficient >= 0,
        "Friction coefficient must be non-negative",
    )
    def solve(
        self,
        pre_state: PreImpactState,
        params: ImpactParameters,
    ) -> PostImpactState:
        """Solve impact using rigid body collision model with MOI.

        Args:
            pre_state: Pre-impact state
            params: Impact parameters

        Returns:
            Post-impact state
        """
        require_finite(pre_state.clubhead_velocity, "clubhead_velocity")
        require_finite(pre_state.ball_velocity, "ball_velocity")
        require_finite(pre_state.ball_angular_velocity, "ball_angular_velocity")
        require_finite(pre_state.clubhead_orientation, "clubhead_orientation")
        require(
            bool(
                (
                    0.0
                    if np.asarray(pre_state.clubhead_orientation, dtype=float)
                    .reshape(-1)
                    .size
                    == 0
                    else math.hypot(
                        *np.asarray(
                            pre_state.clubhead_orientation, dtype=float
                        ).reshape(-1)
                    )
                )
                > 1e-10
            ),
            "clubhead_orientation must be non-zero",
        )
        n = pre_state.clubhead_orientation / (
            0.0
            if np.asarray(pre_state.clubhead_orientation, dtype=float).reshape(-1).size
            == 0
            else math.hypot(
                *np.asarray(pre_state.clubhead_orientation, dtype=float).reshape(-1)
            )
        )
        v_rel = pre_impact_contact_relative_velocity(pre_state)
        require(
            bool(float(np.dot(v_rel, n)) >= 0.0),
            "clubhead and ball must be approaching at contact",
        )

        mu_normal = reduced_normal_effective_mass(pre_state, n)
        j, v_approach = self._compute_impulse(v_rel, n, mu_normal, params.cor)

        j_tangent = self._compute_friction_impulse(
            pre_state,
            v_rel,
            v_approach,
            n,
            j,
            params.friction_coefficient,
        )
        impulse = j * n + j_tangent
        # Linear momentum conservation uses full clubhead_mass for CM translation;
        # off-center rotational compliance enters clubhead angular velocity via r x (-J).
        v_ball_post = pre_state.ball_velocity + impulse / GOLF_BALL_MASS_KG
        v_club_post = pre_state.clubhead_velocity - impulse / pre_state.clubhead_mass
        ball_spin = pre_state.ball_angular_velocity + (
            GOLF_BALL_RADIUS_M / GOLF_BALL_MOMENT_OF_INERTIA_KG_M2
        ) * np.cross(j_tangent, n)
        club_spin = pre_state.clubhead_angular_velocity.copy()
        club_moi = float(pre_state.clubhead_moi)
        if club_moi > 0.0:
            r_contact = impact_offset_vector_3d(pre_state)
            if float(np.dot(r_contact, r_contact)) > 1e-12:
                club_spin = club_spin + np.cross(r_contact, -impulse) / club_moi
        energy_transfer = self._compute_energy_transfer(
            pre_state.ball_velocity,
            v_ball_post,
        )

        impact_loc = (
            pre_state.impact_offset.copy()
            if pre_state.impact_offset is not None
            else np.zeros(2)
        )

        return PostImpactState(
            ball_velocity=v_ball_post,
            ball_angular_velocity=ball_spin,
            clubhead_velocity=v_club_post,
            clubhead_angular_velocity=club_spin,
            contact_duration=0.0,
            energy_transfer=energy_transfer,
            impact_location=impact_loc,
        )


class SpringDamperImpactModel(ImpactModel):
    """Spring-damper (Kelvin-Voigt) compliant contact model.

    Uses semi-implicit integration of spring-damper contact to
    compute force and velocity evolution during impact.

    The damping is derived from ``params.cor`` (see
    :func:`kelvin_voigt_damping_for_cor`), so the model honours the same
    restitution as the rigid-body model; ``params.contact_damping`` is not
    used. The old fixed default of 1e3 N*s/m gave a damping ratio near 2.6
    (over-damped, COR near 0, smash 0.83). Tangential friction is applied as
    one Coulomb impulse sized by the integrated normal impulse and shares
    ``RigidBodyImpactModel._compute_friction_impulse`` (no-slip capped), so
    spin matches the rigid-body model; the contact itself is not
    time-resolved in the tangent plane.
    """

    @precondition(
        lambda self, dt=1e-7: dt > 0,
        "Integration time step must be positive",
    )
    def __init__(self, dt: float = 1e-7) -> None:
        """Initialize spring-damper model.

        Args:
            dt: Integration time step [s]. Default: 0.1 μs (1e-7 s).
        """
        if dt is None:
            raise ValueError("dt must be provided")
        self.dt = dt

    @precondition(
        lambda self, x_ball, v_ball, x_club, v_club, n, m_club, penetration, gains: (
            m_club > 0
        ),
        "Clubhead mass must be positive",
    )
    def _step_contact(
        self,
        x_ball: np.ndarray,
        v_ball: np.ndarray,
        x_club: np.ndarray,
        v_club: np.ndarray,
        n: np.ndarray,
        m_club: float,
        penetration: float,
        gains: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Advance positions and velocities during one contact time step.

        ``gains`` is ``(stiffness [N/m], damping [N*s/m])``.
        """
        stiffness, damping = gains
        max_force = 1e5  # [N] max contact force
        v_rel_normal = np.dot(v_ball - v_club, n)
        f_spring = stiffness * penetration
        f_damper = -damping * v_rel_normal
        f_magnitude = max(0.0, min(f_spring + f_damper, max_force))
        f_contact = f_magnitude * n
        a_ball = f_contact / GOLF_BALL_MASS_KG
        a_club = -f_contact / m_club
        v_b = v_ball + a_ball * self.dt
        v_c = v_club + a_club * self.dt
        x_b = x_ball + v_b * self.dt
        x_c = x_club + v_c * self.dt
        return x_b, v_b, x_c, v_c

    @staticmethod
    def _apply_friction(
        pre_state: PreImpactState,
        params: ImpactParameters,
        n: np.ndarray,
        v_ball: np.ndarray,
        v_club: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Tangential Coulomb impulse sized by the integrated normal impulse.

        Returns the ball and club velocities and the ball spin after the impulse.
        """
        m_ball, m_club = GOLF_BALL_MASS_KG, pre_state.clubhead_mass
        j_normal = float(np.dot(v_ball - pre_state.ball_velocity, n)) * m_ball
        v_rel = pre_impact_contact_relative_velocity(pre_state)
        j_tangent = RigidBodyImpactModel()._compute_friction_impulse(
            pre_state,
            v_rel,
            float(np.dot(v_rel, n)),
            n,
            j_normal,
            params.friction_coefficient,
        )
        spin = pre_state.ball_angular_velocity + (
            GOLF_BALL_RADIUS_M / GOLF_BALL_MOMENT_OF_INERTIA_KG_M2
        ) * np.cross(j_tangent, n)
        return v_ball + j_tangent / m_ball, v_club - j_tangent / m_club, spin

    @precondition(
        lambda self, pre_state, params: params.contact_stiffness > 0,
        "Contact stiffness must be positive",
    )
    def solve(
        self,
        pre_state: PreImpactState,
        params: ImpactParameters,
    ) -> PostImpactState:
        """Solve impact using spring-damper contact model.

        Args:
            pre_state: Pre-impact state
            params: Impact parameters

        Returns:
            Post-impact state
        """
        if pre_state is None:
            raise ValueError("pre_state must be provided")
        m_ball = GOLF_BALL_MASS_KG
        m_club = pre_state.clubhead_mass

        n = pre_state.clubhead_orientation / (
            0.0
            if np.asarray(pre_state.clubhead_orientation, dtype=float).reshape(-1).size
            == 0
            else math.hypot(
                *np.asarray(pre_state.clubhead_orientation, dtype=float).reshape(-1)
            )
        )

        # Tiny clearance avoids dt-dependent overshoot at contact onset.
        _initial_gap = float(GOLF_BALL_RADIUS_M) * 1e-4
        x_ball: np.ndarray = (float(GOLF_BALL_RADIUS_M) + _initial_gap) * n
        v_ball: np.ndarray = pre_state.ball_velocity.copy()
        x_club: np.ndarray = np.zeros(3)
        v_club: np.ndarray = pre_state.clubhead_velocity.copy()

        gains = (
            params.contact_stiffness,
            kelvin_voigt_damping_for_cor(
                params.contact_stiffness,
                m_ball * m_club / (m_ball + m_club),
                params.cor,
            ),
        )
        contact_time = 0.0
        max_time = 0.005  # 5 ms max contact time [s]
        max_steps = int(max_time / self.dt)
        max_force = 1e5  # [N] max contact force

        for _ in range(max_steps):
            gap = np.dot(x_ball - x_club, n) - GOLF_BALL_RADIUS_M
            if gap < 0:  # In contact (penetration)
                x_ball, v_ball, x_club, v_club = self._step_contact(
                    x_ball,
                    v_ball,
                    x_club,
                    v_club,
                    n,
                    m_club,
                    -gap,
                    gains,
                )
                contact_time += self.dt
            elif contact_time > 0:
                break
            else:
                # Pre-contact: advance positions
                x_ball = x_ball + v_ball * self.dt  # type: ignore[assignment]
                x_club = x_club + v_club * self.dt  # type: ignore[assignment]
                # Don't increment contact_time here, it's only for contact duration

                # Check if we've reached the ball
                if np.dot(x_ball - x_club, n) - GOLF_BALL_RADIUS_M < 0:
                    continue

        v_ball, v_club, ball_spin = self._apply_friction(
            pre_state, params, n, v_ball, v_club
        )

        # Energy calculation
        ke_ball_pre = (
            0.5 * m_ball * np.dot(pre_state.ball_velocity, pre_state.ball_velocity)
        )
        ke_ball_post = 0.5 * m_ball * np.dot(v_ball, v_ball)
        energy_transfer = ke_ball_post - ke_ball_pre

        return PostImpactState(
            ball_velocity=v_ball,
            ball_angular_velocity=ball_spin,
            clubhead_velocity=v_club,
            clubhead_angular_velocity=pre_state.clubhead_angular_velocity.copy(),
            contact_duration=contact_time,
            energy_transfer=energy_transfer,
            impact_location=np.zeros(2),
        )


class FiniteTimeImpactModel(ImpactModel):
    """Instantaneous impulse-momentum model with stamped contact duration.

    Computes the instantaneous ``RigidBodyImpactModel`` impulse jump and stamps
    ``params.contact_duration`` as metadata. Use ``SpringDamperImpactModel``
    for time-stepped contact force integration.
    """

    def solve(
        self,
        pre_state: PreImpactState,
        params: ImpactParameters,
    ) -> PostImpactState:
        """Solve impact using finite-time model.

        Args:
            pre_state: Pre-impact state
            params: Impact parameters

        Returns:
            Post-impact state
        """
        # For finite-time model, we use the rigid body result
        # but report the specified contact duration
        if pre_state is None:
            raise ValueError("pre_state must be provided")
        rigid_model = RigidBodyImpactModel()
        result = rigid_model.solve(pre_state, params)

        # Override contact duration
        return PostImpactState(
            ball_velocity=result.ball_velocity,
            ball_angular_velocity=result.ball_angular_velocity,
            clubhead_velocity=result.clubhead_velocity,
            clubhead_angular_velocity=result.clubhead_angular_velocity,
            contact_duration=params.contact_duration,
            energy_transfer=result.energy_transfer,
            impact_location=result.impact_location,
        )


def create_impact_model(model_type: ImpactModelType) -> ImpactModel:
    """Factory function to create impact model instance.

    Args:
        model_type: Type of impact model to create

    Returns:
        Impact model instance
    """
    if model_type == ImpactModelType.RIGID_BODY:
        return RigidBodyImpactModel()
    if model_type == ImpactModelType.SPRING_DAMPER:
        return SpringDamperImpactModel()
    if model_type == ImpactModelType.FINITE_TIME:
        return FiniteTimeImpactModel()
    raise ValueError(f"Unknown impact model type: {model_type}")
