"""SwingBallFlightPipeline — end-to-end swing-dynamics → ball-flight connector.

Implements the foundational pipeline tile from Issue #5337:

    Physics Engine (swing dynamics)
      → Impact Model (club-ball collision)
      → BallFlightSimulator (aerodynamic trajectory)
      → PipelineResult

Design-by-Contract invariants
------------------------------
- ``launch_speed`` of the derived ``LaunchConditions`` must be > 0.
- ``launch_angle`` must be in [0, pi/2] radians.
- ``PipelineResult`` is always fully populated (no None trajectory).

Law of Demeter
--------------
``SwingBallFlightPipeline`` calls ``ImpactSolverAPI`` (one layer) and
``BallFlightSimulator`` (one layer).  It never reaches into solver internals
or trajectory points directly.

DRY
---
``LaunchConditions`` and ``TrajectoryPoint`` come from the existing
``ball_launch_conditions`` module — they are NOT redefined here.

Implements Issue #5337 (foundation).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, runtime_checkable

import numpy as np

from src.shared.python.contracts import ensure, require
from src.shared.python.core.physics_constants import DRIVER_MOI_KG_M2
from src.shared.python.physics.ball_flight_validity import (
    FlightValidityVerdict,
    assess_trajectory_validity,
    clamp_launch_spin_rate,
    launch_spin_envelope,
)
from src.shared.python.physics.ball_launch_conditions import (
    EnvironmentalConditions,
    LaunchConditions,
    TrajectoryPoint,
)
from src.shared.python.physics.ball_properties import BallProperties
from src.shared.python.physics.divot_model import DivotResult, SwingArc, compute_divot
from src.shared.python.physics.impact_model import (
    ImpactModelType,
    ImpactParameters,
    ImpactSolverAPI,
    PostImpactState,
    PreImpactState,
)
from src.shared.python.physics.shaft_contact import HoselDelivery
from src.shared.python.physics.terrain.materials import SurfaceMaterial

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Protocol — flight simulator (dependency injection)
# ---------------------------------------------------------------------------


@runtime_checkable
class FlightSimulatorProtocol(Protocol):
    """Minimal protocol for any ball-flight simulator.

    Implementations include ``BallFlightSimulator`` and
    ``EnhancedBallFlightSimulator``.  Tests inject mocks.
    """

    def simulate_trajectory(
        self,
        launch: LaunchConditions,
        max_time: float = 10.0,
        dt: float = 0.01,
    ) -> list[TrajectoryPoint]:
        """Return a list of TrajectoryPoint from launch to landing."""


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MAX_LAUNCH_ANGLE_RAD: float = math.pi / 2.0
_MIN_LAUNCH_SPEED_MS: float = 0.0  # exclusive lower bound
# Plausibility bound [kg·m²] that catches unit errors, not a conformance check:
# the USGA/R&A Equipment Rules cap a wood head at 5900 g·cm² = 5.9e-4 kg·m²; the
# margin leaves room for simulated heads and high-inertia putters (#17073).
MAX_CLUBHEAD_MOI_KG_M2: float = 1.0e-3

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class SwingState:
    """Represents the clubhead kinematics at the moment of impact.

    All velocity and angular-velocity vectors are expressed in the global
    Cartesian frame [x=forward, y=left, z=up].

    Attributes:
        clubhead_velocity:          Clubhead velocity at impact [m/s] (3,).
        clubhead_angular_velocity:  Clubhead angular velocity [rad/s] (3,).
        clubhead_orientation:       Clubface normal unit vector (3,).
        clubhead_mass:              Effective clubhead mass [kg].
        clubhead_loft_deg:          Clubface loft angle [degrees].
        clubhead_moi:               Clubhead moment of inertia about the CG [kg·m²];
                                    defaults to ``DRIVER_MOI_KG_M2``.
        impact_offset:              Off-center offset on clubface [m] (2,) or None.
        engine_name:                Name of the physics engine that produced this state.
        metadata:                   Arbitrary extra data from the engine (e.g. residuals).
    """

    clubhead_velocity: np.ndarray
    clubhead_angular_velocity: np.ndarray
    clubhead_orientation: np.ndarray
    clubhead_mass: float = 0.200
    clubhead_loft_deg: float = 10.5
    clubhead_moi: float = float(DRIVER_MOI_KG_M2)
    impact_offset: np.ndarray | None = None
    engine_name: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineResult:
    """Full end-to-end simulation result.

    Attributes:
        swing_state:        The ``SwingState`` that initiated the pipeline.
        impact_state:       Post-impact ball and clubhead kinematics.
        launch_conditions:  Derived ``LaunchConditions`` fed to the ball-flight sim.
        trajectory:         Full aerodynamic trajectory as ``TrajectoryPoint`` list.
        carry_m:            Carry distance [m] (horizontal range to landing). When
                            ``flight_valid`` is false it is only the range to the
                            last point, not a carry.
        max_height_m:       Maximum ball height [m].
        flight_time_s:      Total flight time [s].
        landing_angle_deg:  Descent angle at landing [degrees, positive].
        impact_params:      Impact model parameters used.
        environment:        Environmental conditions used.
        metadata:           Extra diagnostics (engine names, flags, etc.).
    """

    swing_state: SwingState
    impact_state: PostImpactState
    launch_conditions: LaunchConditions
    trajectory: list[TrajectoryPoint]
    carry_m: float
    max_height_m: float
    flight_time_s: float
    landing_angle_deg: float
    impact_params: ImpactParameters = field(default_factory=ImpactParameters)
    environment: EnvironmentalConditions = field(
        default_factory=EnvironmentalConditions
    )
    metadata: dict[str, Any] = field(default_factory=dict)
    divot: DivotResult | None = None

    @property
    def flight_valid(self) -> bool:
        """Read the pipeline verdict, preserving the default for legacy results.

        Only an explicit boolean true qualifies a result with a recorded flag.
        Consumers exporting a mutable trajectory must also assess its samples.
        """
        return self.metadata.get("flight_valid", True) is True

    @property
    def flight_invalid_reason(self) -> str:
        """Why the flight is not valid; empty for a valid flight."""
        return str(self.metadata.get("flight_invalid_reason", "") or "")


# ---------------------------------------------------------------------------
# Private helpers — Law of Demeter boundary
# ---------------------------------------------------------------------------


class _LaunchConditionsDeriver:
    """Converts a ``PostImpactState`` to ``LaunchConditions``.

    Owned by ``SwingBallFlightPipeline``; not part of the public surface.
    """

    def derive(self, post: PostImpactState) -> LaunchConditions:
        """Return ``LaunchConditions`` from post-impact ball kinematics.

        Args:
            post: Post-impact state from the impact solver.

        Returns:
            LaunchConditions ready for the ball-flight simulator.
        """
        ball_vel = np.asarray(post.ball_velocity, dtype=float)
        speed = float(
            math.hypot(ball_vel[0], ball_vel[1], ball_vel[2])
        )  # ⚡ Bolt: math.hypot is ~5x faster than np.linalg.norm

        # Launch angle from horizontal plane. LaunchConditions uses radians.
        horiz_speed = float(
            math.hypot(ball_vel[0], ball_vel[1])
        )  # ⚡ Bolt: math.hypot is ~5x faster than np.linalg.norm
        if horiz_speed < 1e-12:
            launch_angle_rad = math.pi / 2.0
        else:
            launch_angle_rad = float(math.atan2(ball_vel[2], horiz_speed))

        # Azimuth angle (compass bearing, 0 = forward = +x), in radians.
        azimuth_rad = 0.0
        if horiz_speed > 1e-12:
            azimuth_rad = float(math.atan2(ball_vel[1], ball_vel[0]))

        spin_w = post.ball_angular_velocity
        spin_rate_rad_s = float(
            math.hypot(spin_w[0], spin_w[1], spin_w[2])
        )  # ⚡ Bolt: math.hypot is ~5x faster than np.linalg.norm
        spin_rate_rpm = spin_rate_rad_s * 60.0 / (2.0 * math.pi)
        spin_axis = (
            post.ball_angular_velocity / spin_rate_rad_s
            if spin_rate_rad_s > 1e-12
            else np.array([0.0, -1.0, 0.0])
        )

        return LaunchConditions(
            velocity=speed,
            launch_angle=launch_angle_rad,
            azimuth_angle=azimuth_rad,
            spin_rate=spin_rate_rpm,
            spin_axis=np.asarray(spin_axis, dtype=float),
        )


class _TrajectoryMetricsExtractor:
    """Extracts scalar metrics from a trajectory list.

    Owned by ``SwingBallFlightPipeline``; encapsulates LOD boundary.
    """

    def carry_m(self, trajectory: list[TrajectoryPoint]) -> float:
        """Return carry distance in metres."""
        if not trajectory:
            return 0.0
        pos = trajectory[-1].position
        return float(np.sqrt(pos[0] ** 2 + pos[1] ** 2))

    def max_height_m(self, trajectory: list[TrajectoryPoint]) -> float:
        """Return maximum height in metres."""
        if not trajectory:
            return 0.0
        return float(max(p.position[2] for p in trajectory))

    def flight_time_s(self, trajectory: list[TrajectoryPoint]) -> float:
        """Return flight time in seconds."""
        if not trajectory:
            return 0.0
        return float(trajectory[-1].time)

    def landing_angle_deg(self, trajectory: list[TrajectoryPoint]) -> float:
        """Return descent angle at landing in degrees (positive = downward)."""
        if len(trajectory) < 2:
            return 0.0
        v = trajectory[-1].velocity
        # ⚡ Bolt: math.hypot is faster than np.linalg.norm for small 1D arrays
        v_horiz = float(math.hypot(v[0], v[1]))
        if v_horiz < 1e-12:
            return 90.0
        return float(np.degrees(np.arctan2(-v[2], v_horiz)))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class SwingBallFlightPipeline:
    """End-to-end pipeline: swing state → impact → ball flight → result.

    Accepts ``SwingState`` (clubhead kinematics), solves the club-ball
    impact with the chosen impact model, derives ``LaunchConditions``, runs
    a ball-flight simulation, and returns a ``PipelineResult``.

    Args:
        impact_params:  Impact model parameters (COR, friction, etc.).
            Defaults to ``ImpactParameters()``.
        environment:    Environmental conditions (air density, wind, gravity).
            Defaults to ``EnvironmentalConditions()``.
        ball:           Ball physical properties. Defaults to ``BallProperties()``.
        model_type:     Impact model type.
            Defaults to ``ImpactModelType.RIGID_BODY``.
        max_flight_time: Upper bound on ball-flight integration [s].
        flight_dt:      Time step for flight integration [s].

    Examples::

        pipeline = SwingBallFlightPipeline()
        swing = SwingState(
            clubhead_velocity=np.array([45.0, 0.0, 0.0]),
            clubhead_angular_velocity=np.zeros(3),
            clubhead_orientation=np.array([0.0, 0.0, 1.0]),
        )
        result = pipeline.run(swing)
        logger.info("Carry: %.1f m", result.carry_m)
    """

    def __init__(
        self,
        impact_params: ImpactParameters | None = None,
        environment: EnvironmentalConditions | None = None,
        ball: BallProperties | None = None,
        model_type: ImpactModelType = ImpactModelType.RIGID_BODY,
        max_flight_time: float = 10.0,
        flight_dt: float = 0.01,
        flight_simulator: FlightSimulatorProtocol | None = None,
        clamp_launch_spin: bool = True,
    ) -> None:
        require(
            max_flight_time > 0,
            "max_flight_time must be positive",
            max_flight_time,
        )
        require(
            0 < flight_dt <= max_flight_time,
            "flight_dt must be positive and <= max_flight_time",
            flight_dt,
        )
        self._impact_params = impact_params or ImpactParameters()
        self._environment = environment or EnvironmentalConditions()
        self._ball = ball or BallProperties()
        self._model_type = model_type
        self._max_flight_time = max_flight_time
        self._flight_dt = flight_dt

        # Private helpers (LOD)
        self._solver = ImpactSolverAPI(
            model_type=model_type, params=self._impact_params
        )
        self._deriver = _LaunchConditionsDeriver()
        self._metrics = _TrajectoryMetricsExtractor()
        # Accept injected simulator for testability; production code passes None
        # to defer construction until first use (lazy Rust-kernel check).
        self._flight_simulator = flight_simulator
        self._clamp_launch_spin = clamp_launch_spin

        logger.debug(
            "swing_ball_flight_pipeline_created model_type=%s max_flight_time=%s",
            model_type.name,
            max_flight_time,
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def impact_params(self) -> ImpactParameters:
        """Return the impact model parameters."""
        return self._impact_params

    @property
    def environment(self) -> EnvironmentalConditions:
        """Return the environmental conditions."""
        return self._environment

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(
        self,
        swing: SwingState,
        *,
        hosel: HoselDelivery | None = None,
        spin_factor: float = 1.0,
        club: str | None = None,
        divot_arc: SwingArc | None = None,
        turf_material: SurfaceMaterial | None = None,
    ) -> PipelineResult:
        """Execute the full swing → flight pipeline.

        Preconditions:
            - ``swing`` is a ``SwingState`` instance.
            - ``swing.clubhead_velocity`` must produce a post-impact ball speed > 0.
            - ``spin_factor`` is finite and >= 0.

        Postcondition:
            Returns a ``PipelineResult`` with a non-empty trajectory list.

        Raises:
            TypeError/ValueError: If preconditions are violated.

        Args:
            swing: Clubhead kinematics at the moment of impact.
            hosel: Optional shaft-tip delivery. Use tip velocity, physical face normal and zero loft override. The rigid solve replaces model-specific gear spin.
            spin_factor: Multiplier on the derived launch spin rate, e.g. the
                lie spin cut from ``perturb_impact_rows`` (#14569). The
                default 1.0 leaves the launch untouched.
            club: Club name; its class sets the launch-spin validity envelope
                (#15443). ``None`` or an unknown name uses the driver cap.
            divot_arc: Optional sole path relative to ball/turf [m]. Supply
                together with turf_material. Swing velocity then means velocity
                before turf entry, not an already ground-adjusted impact state.
            turf_material: Surface for the heuristic divot model (#15523).
                Speed loss precedes impact; spin retention multiplies spin_factor.
                A club stopped by turf raises ValueError before impact or flight.

        Returns:
            ``PipelineResult`` with trajectory, carry, height, and impact data.
        """
        require(
            isinstance(swing, SwingState),
            "swing must be a SwingState instance",
            swing,
        )
        require(
            math.isfinite(spin_factor) and spin_factor >= 0.0,
            "spin_factor must be finite and >= 0",
            spin_factor,
        )

        impact_swing, divot, spin_retention = self._apply_divot(
            swing, divot_arc, turf_material
        )
        spin_factor *= spin_retention

        # Step 1: Build pre-impact state from the ground-adjusted swing.
        pre = self._build_pre_impact_state(impact_swing)

        # Step 2: Solve impact
        post = self._solve_contact(pre, hosel)

        # Step 3: Derive launch conditions
        launch = self._deriver.derive(post)
        self._validate_launch_conditions(launch)
        if spin_factor != 1.0:
            launch = replace(launch, spin_rate=launch.spin_rate * spin_factor)
        pre_clamp_launch = launch
        launch, spin_clamped = self._maybe_clamp_launch_spin(launch, club)

        # Step 4: Run ball flight simulation
        trajectory = self._run_flight_simulation(launch)

        # Step 5: Extract metrics
        result = self._build_result(
            swing,
            post,
            launch,
            trajectory,
            spin_clamped=spin_clamped,
            pre_clamp_launch=pre_clamp_launch if spin_clamped else None,
        )
        if hosel is not None:
            result.metadata.update(hosel.result_metadata())
            result.metadata["spin_loft_deg"] = hosel.spin_loft_deg(pre)
        result.divot = divot
        self._validate_result_sanity(result)

        ensure(
            len(result.trajectory) > 0,
            "run postcondition: trajectory must be non-empty",
        )
        logger.info(
            "pipeline_complete engine=%s carry_m=%.1f max_height_m=%.1f",
            swing.engine_name,
            result.carry_m,
            result.max_height_m,
        )
        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _solve_contact(
        self, pre: PreImpactState, hosel: HoselDelivery | None
    ) -> PostImpactState:
        """Solve impact with the hosel delivery when given, else the model solver."""
        if hosel is None:
            return self._solve_impact(pre)
        return hosel.solve(pre, self.impact_params)

    @staticmethod
    def _apply_divot(
        swing: SwingState,
        divot_arc: SwingArc | None,
        turf_material: SurfaceMaterial | None,
    ) -> tuple[SwingState, DivotResult | None, float]:
        """Return the ground-adjusted swing, divot, and launch spin retention.

        Paired ground inputs are required; a stopped club raises before impact.
        The original swing and its velocity array remain unchanged.
        """
        if (divot_arc is None) != (turf_material is None):
            raise ValueError("divot_arc and turf_material must be supplied together")
        divot = None
        spin_retention = 1.0
        impact_swing = swing
        if divot_arc is not None and turf_material is not None:
            divot = compute_divot(
                divot_arc,
                float(np.linalg.norm(swing.clubhead_velocity)),
                turf_material,
                effective_mass_kg=swing.clubhead_mass,
            )
            if divot.speed_retention == 0.0:
                raise ValueError("club stopped by turf before ball impact")
            impact_swing = replace(
                swing,
                clubhead_velocity=(
                    np.asarray(swing.clubhead_velocity) * divot.speed_retention
                ),
            )
            spin_retention = divot.spin_retention

        return impact_swing, divot, spin_retention

    def _build_pre_impact_state(self, swing: SwingState) -> PreImpactState:
        """Convert ``SwingState`` to ``PreImpactState`` (LOD boundary).

        Raises:
            ValueError: ``clubhead_moi`` lies outside
                ``(0, MAX_CLUBHEAD_MOI_KG_M2]``.
        """
        require(
            0.0 < swing.clubhead_moi <= MAX_CLUBHEAD_MOI_KG_M2,
            f"clubhead_moi must lie in (0, {MAX_CLUBHEAD_MOI_KG_M2}] kg·m² "
            "(equipment-rule ceiling for a wood head: 5.9e-4 kg·m²)",
            swing.clubhead_moi,
        )
        loft_rad = float(np.radians(swing.clubhead_loft_deg))
        return PreImpactState(
            clubhead_velocity=np.asarray(swing.clubhead_velocity, dtype=float),
            clubhead_angular_velocity=np.asarray(
                swing.clubhead_angular_velocity, dtype=float
            ),
            clubhead_orientation=np.asarray(swing.clubhead_orientation, dtype=float),
            ball_position=np.zeros(3),
            ball_velocity=np.zeros(3),
            ball_angular_velocity=np.zeros(3),
            clubhead_mass=swing.clubhead_mass,
            clubhead_loft=loft_rad,
            clubhead_moi=swing.clubhead_moi,
            impact_offset=swing.impact_offset,
        )

    def _solve_impact(self, pre: PreImpactState) -> PostImpactState:
        """Delegate impact solving to ``ImpactSolverAPI`` (one layer)."""
        return self._solver.solve_pre_impact_state(
            timestamp=0.0,
            pre_state=pre,
            record=True,
        )

    def _run_flight_simulation(self, launch: LaunchConditions) -> list[TrajectoryPoint]:
        """Delegate trajectory integration to the flight simulator (one layer)."""
        sim = self._get_flight_simulator()
        return sim.simulate_trajectory(
            launch,
            max_time=self._max_flight_time,
            dt=self._flight_dt,
        )

    def _get_flight_simulator(self) -> FlightSimulatorProtocol:
        """Return the flight simulator, constructing it lazily if needed.

        Lazy construction defers the Rust-kernel availability check until
        first use, keeping ``__init__`` side-effect-free.
        """
        if self._flight_simulator is not None:
            return self._flight_simulator
        # Lazy import to avoid circular dependencies and early Rust checks
        from src.shared.python.physics.ball_simulator import BallFlightSimulator

        return BallFlightSimulator(ball=self._ball, env=self._environment)

    def _maybe_clamp_launch_spin(
        self, launch: LaunchConditions, club: str | None = None
    ) -> tuple[LaunchConditions, bool]:
        if not self._clamp_launch_spin:
            return launch, False
        return clamp_launch_spin_rate(launch, launch_spin_envelope(club).max_rpm)

    def _build_result(
        self,
        swing: SwingState,
        post: PostImpactState,
        launch: LaunchConditions,
        trajectory: list[TrajectoryPoint],
        *,
        spin_clamped: bool = False,
        pre_clamp_launch: LaunchConditions | None = None,
    ) -> PipelineResult:
        """Assemble the final ``PipelineResult``."""
        path = np.array([p.position for p in trajectory], dtype=float)
        validity: FlightValidityVerdict = assess_trajectory_validity(path)
        metadata: dict[str, Any] = {
            "engine": swing.engine_name,
            **swing.metadata,
            "flight_valid": validity.valid,
            "flight_invalid_reason": validity.invalid_reason,
        }
        if spin_clamped:
            metadata["launch_spin_clamped"] = True
            if pre_clamp_launch is not None:
                metadata["pre_clamp_launch_spin_rpm"] = float(
                    pre_clamp_launch.spin_rate
                )
        return PipelineResult(
            swing_state=swing,
            impact_state=post,
            launch_conditions=launch,
            trajectory=trajectory,
            carry_m=self._metrics.carry_m(trajectory),
            max_height_m=self._metrics.max_height_m(trajectory),
            flight_time_s=self._metrics.flight_time_s(trajectory),
            landing_angle_deg=self._metrics.landing_angle_deg(trajectory),
            impact_params=self._impact_params,
            environment=self._environment,
            metadata=metadata,
        )

    @staticmethod
    def _validate_launch_conditions(launch: LaunchConditions) -> None:
        """Enforce DbC postconditions on derived launch conditions."""
        require(
            math.isfinite(launch.velocity),
            "launch velocity must be finite",
            launch.velocity,
        )
        require(
            launch.velocity > _MIN_LAUNCH_SPEED_MS,
            "launch speed must be > 0 — check clubhead velocity",
            launch.velocity,
        )
        require(
            math.isfinite(launch.launch_angle),
            "launch_angle must be finite radians",
            launch.launch_angle,
        )
        require(
            0.0 <= launch.launch_angle <= _MAX_LAUNCH_ANGLE_RAD,
            f"launch_angle must be in [0, {_MAX_LAUNCH_ANGLE_RAD}] radians",
            launch.launch_angle,
        )
        require(
            math.isfinite(launch.azimuth_angle)
            and abs(launch.azimuth_angle) <= math.pi,
            "azimuth_angle must be finite and in [-pi, pi] radians",
            launch.azimuth_angle,
        )
        require(
            math.isfinite(launch.spin_rate) and launch.spin_rate >= 0.0,
            "spin_rate must be finite RPM and >= 0",
            launch.spin_rate,
        )

    @staticmethod
    def _validate_result_sanity(result: PipelineResult) -> None:
        """Catch unit regressions that still produce a trajectory object."""
        launch = result.launch_conditions
        realistic_speed = 40.0 <= launch.velocity <= 90.0
        realistic_angle = math.radians(5.0) <= launch.launch_angle <= math.radians(20.0)
        if not (realistic_speed and realistic_angle):
            return
        ensure(
            result.carry_m > 20.0,
            "pipeline result carry_m must exceed 20 m for realistic launch units",
            result.carry_m,
        )
