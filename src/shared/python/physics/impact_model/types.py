import math
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any

import numpy as np

from src.shared.python.core.physics_constants import (
    DRIVER_COR,
    DRIVER_MOI_KG_M2,
    TYPICAL_CONTACT_DURATION_S,
)


class ImpactModelType(Enum):
    """Types of impact physics models."""

    RIGID_BODY = auto()  # Instantaneous impulse with COR
    SPRING_DAMPER = auto()  # Kelvin-Voigt viscoelastic
    FINITE_TIME = auto()  # Impulse-momentum with duration


@dataclass
class PreImpactState:
    """State of ball and clubhead immediately before impact.

    Attributes:
        clubhead_velocity: Clubhead velocity [m/s] (3,)
        clubhead_angular_velocity: Clubhead angular velocity [rad/s] (3,)
        clubhead_orientation: Clubface normal vector [unitless] (3,)
        ball_position: Ball center position [m] (3,)
        ball_velocity: Ball velocity [m/s] (3,)
        ball_angular_velocity: Ball spin [rad/s] (3,)
        clubhead_mass: Effective clubhead mass [kg]
        clubhead_loft: Clubface loft angle [rad]
        clubhead_lie: Clubface lie angle [rad]
        clubhead_moi: Clubhead moment of inertia about CG [kg·m²]
        impact_offset: Impact location offset from CG on clubface [m] (2,) [horizontal, vertical]
    """

    clubhead_velocity: np.ndarray
    clubhead_angular_velocity: np.ndarray
    clubhead_orientation: np.ndarray
    ball_position: np.ndarray
    ball_velocity: np.ndarray
    ball_angular_velocity: np.ndarray
    clubhead_mass: float = 0.200  # [kg] Typical driver head
    clubhead_loft: float = np.radians(10.5)  # [rad] Driver loft
    clubhead_lie: float = np.radians(60.0)  # [rad] Lie angle
    clubhead_moi: float = float(DRIVER_MOI_KG_M2)  # [kg·m²] MOI about CG
    impact_offset: np.ndarray | None = None  # [m] (2,) offset from CG


@dataclass(frozen=True)
class ClubheadProperties:
    """Clubhead mass, spin and face geometry for an ``ImpactSolverAPI`` call.

    Fields left as ``None`` keep the ``PreImpactState`` defaults (zero
    angular velocity, driver loft, lie and MOI).

    Attributes:
        mass: Effective clubhead mass [kg]; positive and finite
        angular_velocity: Clubhead angular velocity [rad/s] (3,)
        loft: Clubface loft angle [rad]
        lie: Clubface lie angle [rad]
        moi: Clubhead moment of inertia about CG [kg·m²]
    """

    mass: float = 0.200
    angular_velocity: np.ndarray | None = None
    loft: float | None = None
    lie: float | None = None
    moi: float | None = None

    def __post_init__(self) -> None:
        """Reject a non-positive or non-finite clubhead mass."""
        if not (math.isfinite(self.mass) and self.mass > 0):
            raise ValueError(f"Clubhead mass must be positive, got {self.mass}")

    def angular_velocity_or_zero(self) -> np.ndarray:
        """The clubhead angular velocity as an array, zero when unset."""
        if self.angular_velocity is None:
            return np.zeros(3)
        return np.asarray(self.angular_velocity)

    def optional_state_fields(self) -> dict[str, float]:
        """The set face-geometry fields, keyed by ``PreImpactState`` name."""
        fields = {
            "clubhead_loft": self.loft,
            "clubhead_lie": self.lie,
            "clubhead_moi": self.moi,
        }
        return {name: value for name, value in fields.items() if value is not None}


@dataclass
class PostImpactState:
    """State of ball and clubhead immediately after impact.

    Attributes:
        ball_velocity: Ball launch velocity [m/s] (3,)
        ball_angular_velocity: Ball spin [rad/s] (3,)
        clubhead_velocity: Clubhead velocity after impact [m/s] (3,)
        clubhead_angular_velocity: Clubhead angular velocity after [rad/s] (3,)
        contact_duration: Duration of contact [s]
        energy_transfer: Kinetic energy transferred to ball [J]
        impact_location: Location of impact on clubface [m] (2,) [x, y from center]
    """

    ball_velocity: np.ndarray
    ball_angular_velocity: np.ndarray
    clubhead_velocity: np.ndarray
    clubhead_angular_velocity: np.ndarray
    contact_duration: float
    energy_transfer: float
    impact_location: np.ndarray


@dataclass(frozen=True)
class RigidGearHead:
    """Head inertia for the rigid-contact gear law (#15443).

    Attributes:
        inertia_diagonal_kg_m2: Principal inertia about the head CG along the
            face normal, heel and face-up axes [kg·m²]; each positive.
        cg_depth_m: CG distance behind the face along the normal [m]; >= 0.
    """

    inertia_diagonal_kg_m2: tuple[float, float, float]
    cg_depth_m: float

    def __post_init__(self) -> None:
        values = (*self.inertia_diagonal_kg_m2, self.cg_depth_m)
        if len(self.inertia_diagonal_kg_m2) != 3 or not all(
            np.isfinite(v) for v in values
        ):
            raise ValueError("gear head needs three finite inertias and a finite depth")
        if min(self.inertia_diagonal_kg_m2) <= 0.0 or self.cg_depth_m < 0.0:
            raise ValueError("gear head inertia must be positive and CG depth >= 0")


@dataclass
class ImpactParameters:
    """Parameters for impact model.

    Attributes:
        cor: Coefficient of restitution (0-1)
        contact_duration: Contact time [s]
        contact_stiffness: Spring stiffness for compliant model [N/m]
        contact_damping: Damping for compliant model [N·s/m]
        friction_coefficient: Ball-face friction
        gear_effect_factor: Gear effect spin amplification (0-1)
        rigid_gear_head: When set, an off-centre strike's gear spin comes from
            the rigid-contact law with this head instead of the legacy
            heuristic (``gear_effect_*``). ``None`` keeps the legacy term.
    """

    cor: float = float(DRIVER_COR)
    contact_duration: float = float(TYPICAL_CONTACT_DURATION_S)
    contact_stiffness: float = 1e6  # [N/m]
    contact_damping: float = 1e3  # [N·s/m]
    friction_coefficient: float = 0.4
    gear_effect_factor: float = 0.5
    gear_effect_h_scale: float = 350.0
    gear_effect_v_scale: float = 150.0
    rigid_gear_head: RigidGearHead | None = None


@dataclass
class ImpactEvent:
    """Complete record of a single impact event.

    Issue #758: Surface pre-impact and post-impact states in recorder outputs.

    Attributes:
        timestamp: Simulation time when impact occurred [s]
        pre_state: State before impact
        post_state: State after impact
        energy_balance: Energy analysis results
        impact_id: Unique identifier for this impact
        model_type: Type of impact model used
    """

    timestamp: float
    pre_state: PreImpactState
    post_state: PostImpactState
    energy_balance: dict[str, Any]  # floats plus budget flags (validate_energy_balance)
    impact_id: int
    model_type: ImpactModelType
