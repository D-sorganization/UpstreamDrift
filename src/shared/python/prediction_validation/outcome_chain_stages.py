"""Stages of the club-pose-track to ball-flight outcome chain (MPL-5, #17180).

Each function runs one stage by calling existing code; none adds physics:

1. ``build_chain``: ``club_shaft_chain.build_shaft_chain``.
2. ``run_shaft``: ``grip_driven_shaft.simulate_grip_driven_shaft`` and the
   open-loop disclosure gate of ``shaft_flex_comparison_gate``.
3. ``delivery_at_impact``: ``impact_parameters`` extraction and swing state.
4. ``launch_and_flight``: ``SwingBallFlightPipeline`` with an explicit flight
   model, plus the validity checks ``flight_report`` applies.

The physics modules are imported on use. The ``physics`` package pulls in a
launcher helper module, and importing this package must stay light.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from src.shared.python.prediction_validation.errors import (
    ContractError,
    PredictionValidationError,
)

if TYPE_CHECKING:
    from src.shared.python.club_fitting.grip_driven_shaft import ShaftRun
    from src.shared.python.club_fitting.grip_motion import FittingSettings
    from src.shared.python.impact_parameters.extract import ImpactParameters
    from src.shared.python.impact_parameters.target_frame import TargetFrame
    from src.shared.python.motion_matching.club_shaft_chain import ShaftChain
    from src.shared.python.physics.ball_launch_conditions import LaunchConditions
    from src.shared.python.physics.impact_model import ImpactParameters as ImpactLaw
    from src.shared.python.physics.swing_ball_flight_pipeline import (
        FlightSimulatorProtocol,
        PipelineResult,
        SwingState,
    )
    from src.shared.python.prediction_validation.outcome_chain import GripDrivenCase

__all__ = [
    "RAD_PER_DEG",
    "RAD_S_PER_RPM",
    "Delivery",
    "FlightModelChoice",
    "ShaftSettings",
    "build_chain",
    "delivery_at_impact",
    "impact_law",
    "launch_and_flight",
    "launch_outcomes",
    "require_flight_model",
    "run_shaft",
]

RAD_PER_DEG: Final = math.pi / 180.0
RAD_S_PER_RPM: Final = 2.0 * math.pi / 60.0

#: Largest accepted start error, rad (see ``_require_settled_start``). Measured on
#: the reference arc over 2760 starts: driver and 7-iron, Ladies, Stiff and X-Stiff
#: ratings, 2 and 4 links, stiffness scales 0.5 to 1.3, lead-ins 0.06 to 0.45 s,
#: records 0.2 and 0.5 ms apart. With r the residual of the fixed-point iteration:
#: - converged (r below 1e-6): at most 0.058 from scale 0.8 up. Softer shafts reach
#:   0.18, because their settled bend itself moves faster; the estimator alone
#:   refuses some converged soft starts, so a reported residual decides instead;
#: - r up to 5e-4: at most 0.110; r from 1.1e-3 to 0.04: at least 0.136;
#: - not converged (r above 0.05): at least 4.4.
_MAX_START_ERROR_RAD: Final = 0.1
#: Largest accepted fixed-point residual of the starting bend, rad. A run
#: that reports its static-bend residual is judged by it: the bands above put
#: converged starts below 1e-6 and the first unconverged band at 1.1e-3 or
#: more, so 1e-6 accepts exactly the converged starts.
_MAX_START_BEND_RESIDUAL_RAD: Final = 1e-6
#: Records the start check needs, and their largest spacing in seconds. Wider
#: records average the start away: on the driver (Stiff, scales 0.6 to 1.0)
#: unsettled starts give at least 0.74 at 20 ms but only 0.12 at 50 ms.
_START_RECORDS: Final = 3
_MAX_START_RECORD_SPACING_S: Final = 0.02

_FRAME_ID: Final = "prediction_validation:z_up,explicit_target_direction"


class FlightModelChoice(StrEnum):
    """Flight models a case may name; there is no default and no fallback."""

    WATERLOO_PENNER = "waterloo_penner"
    RUST_BALL_FLIGHT = "rust_ball_flight"


@dataclass(frozen=True)
class ShaftSettings:
    """Shaft of one simulation after subject and condition are combined.

    Attributes:
        stiffness_scale: Multiplier on every chain spring.
        damping_scale: Multiplier on the stiffness-proportional damping factor.
        mass_kg: Shaft mass.
    """

    stiffness_scale: float
    damping_scale: float
    mass_kg: float


@dataclass(frozen=True)
class Delivery:
    """Clubhead delivery at impact.

    Attributes:
        parameters: Extracted delivery; signs are those of ``impact_parameters``.
        state: The same delivery as the input of the impact pipeline.
    """

    parameters: ImpactParameters
    state: SwingState


@contextmanager
def _stage(name: str) -> Iterator[None]:
    """Turn a failure inside existing physics code into an explicit refusal."""
    try:
        yield
    except PredictionValidationError:
        raise
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        raise PredictionValidationError(f"stage {name} refused: {exc}") from exc


def require_flight_model(choice: FlightModelChoice) -> None:
    """Refuse a flight model that cannot run here.

    Raises:
        PredictionValidationError: If the Rust-backed simulator is requested and
            its wheel is missing or stale.
    """
    if choice is not FlightModelChoice.RUST_BALL_FLIGHT:
        return
    from src.shared.python.physics.rust_kernel import require_rust_kernel

    try:
        require_rust_kernel()
    except RuntimeError as exc:
        raise PredictionValidationError(
            f"flight model {choice.value!r} is unavailable and is not replaced "
            f"by another model: {exc}"
        ) from exc


def build_chain(case: GripDrivenCase, shaft: ShaftSettings) -> ShaftChain:
    """Build the flexible shaft for one simulation.

    ``build_shaft_chain`` calibrates the modulus so that the clamped club meets
    the flex frequency rating, whatever the shaft mass. A mass change is
    therefore a change to a shaft of another mass with the SAME rating.
    """
    from src.shared.python.motion_matching.club_shaft_chain import build_shaft_chain

    with _stage("shaft_chain"):
        chain = build_shaft_chain(
            replace(case.club, shaft_mass_kg=shaft.mass_kg),
            case.fitting_settings.chain_links,
            flex=case.flex,
            stiffness_scale=shaft.stiffness_scale,
        )
        return replace(chain, damping_beta_s=chain.damping_beta_s * shaft.damping_scale)


def _start_error_rad(run: ShaftRun, chain: ShaftChain) -> float:
    """Return how far the start is from a settled bend, in radians.

    The simulation's fixed-point iteration for the starting bend stops without
    an error when it fails, which happens when the club already turns fast at
    the start of a short lead-in. The chain starts at that bend and at its rate
    (#17197), so its velocity says nothing about the error. Its acceleration
    does: a settled chain follows the slowly moving static bend, while a wrong
    bend, or a rate taken from two wrong bends, leaves the springs out of
    balance. For a scale of 0.4 at a 0.25 s lead-in (2 links) the iteration
    moves away from the bend: the start is 0.04 rad off, its rate reads
    58 rad/s instead of 0.5, and the error is about 60 rad. The second
    difference of the first three records gives the acceleration without the
    velocity; dividing it by the square of the club's
    clamped angular frequency gives the error in radians.
    """
    if len(run.times_s) < _START_RECORDS:
        raise PredictionValidationError(
            "the starting shaft bend is not settled as far as the run shows: "
            f"fewer than {_START_RECORDS} records"
        )
    step = float(run.times_s[1] - run.times_s[0])
    if not 0.0 < step <= _MAX_START_RECORD_SPACING_S:
        raise PredictionValidationError(
            "the starting shaft bend is not settled as far as the run shows: "
            f"records {step:.3g} s apart cannot resolve it"
        )
    bend_change = np.diff(run.chain_q[:_START_RECORDS], n=2, axis=0)
    acceleration = np.abs(bend_change).max() / step**2
    frequency = 2.0 * math.pi * float(chain.record["flex_cpm"]) / 60.0
    return float(acceleration) / (frequency**2 * chain.stiffness_scale)


def _reported_start_residual_rad(run: ShaftRun) -> float | None:
    """Return the run's reported static-bend residual, or ``None`` if absent.

    Raises:
        PredictionValidationError: The residual is present but is a bool, a
            non-real or wrong-typed value, non-finite, or negative.
    """
    residual = getattr(run, "static_bend_residual_rad", None)
    if residual is None:
        return None
    if isinstance(residual, (bool, np.bool_)) or not isinstance(residual, numbers.Real):
        raise PredictionValidationError(
            "the starting shaft bend is not settled: the reported residual "
            f"{residual!r} is not a real number"
        )
    value = float(residual)
    if not math.isfinite(value) or value < 0.0:
        raise PredictionValidationError(
            "the starting shaft bend is not settled: the reported residual "
            f"{value!r} rad is not finite and non-negative"
        )
    return value


def _require_settled_start(run: ShaftRun, chain: ShaftChain) -> None:
    """Refuse a run whose quasi-static starting bend did not converge.

    A run that reports its fixed-point residual is judged by that residual,
    so a converged start is accepted however fast its settled bend moves. A
    run without one falls back to the acceleration estimator.
    """
    residual = _reported_start_residual_rad(run)
    if residual is not None:
        if not residual <= _MAX_START_BEND_RESIDUAL_RAD:
            raise PredictionValidationError(
                f"the starting shaft bend is not settled (residual {residual:.3g} rad); "
                "use a longer lead_in_s or a stiffer shaft"
            )
        return
    error = _start_error_rad(run, chain)
    if not error <= _MAX_START_ERROR_RAD:
        raise PredictionValidationError(
            f"the starting shaft bend is not settled (error about {error:.3g} rad); "
            "use a longer lead_in_s or a stiffer shaft"
        )


def run_shaft(
    case: GripDrivenCase,
    chain: ShaftChain,
    impact_time_s: float,
    settings: FittingSettings,
) -> ShaftRun:
    """Drive the shaft with the fixed grip track and apply the disclosure gate.

    ``settings`` are the case's settings at the sampled lead-in time.
    """
    from src.shared.python.club_fitting.flex_sweep import DISCLOSURES, ei_disclosure
    from src.shared.python.club_fitting.grip_driven_shaft import (
        simulate_grip_driven_shaft,
    )
    from src.shared.python.club_fitting.shaft_flex_comparison_gate import (
        EI_FLAG,
        FLAG_DISCLOSURE_KEYS,
        SweepDisclosureEnvelope,
        verify_flex_sweep_disclosure_envelope,
    )

    with _stage("grip_driven_shaft"):
        run = simulate_grip_driven_shaft(
            case.track,
            chain,
            case.head,
            impact_time_s,
            settings,
            case.target_direction,
        )
        if run.max_grip_deviation_m is None:
            raise PredictionValidationError("the run recorded no grip deviation")
        _require_settled_start(run, chain)
        provenance = chain.record["profile_status"]
        texts = {flag: DISCLOSURES[key] for flag, key in FLAG_DISCLOSURE_KEYS.items()}
        texts[EI_FLAG] = ei_disclosure(provenance)
        verify_flex_sweep_disclosure_envelope(
            SweepDisclosureEnvelope(
                club_id=case.club.name,
                ei_profile_provenance=provenance,
                max_grip_deviation_m=np.float64(run.max_grip_deviation_m),
                disclosure_flags=frozenset(texts),
                disclosure_texts=texts,
                point_count=1,
            )
        )
        return run


def _target_frame(case: GripDrivenCase) -> TargetFrame:
    from src.shared.python.impact_parameters.target_frame import TargetFrame

    return TargetFrame(target_dir=case.target_direction, frame_id=_FRAME_ID)


def delivery_at_impact(
    case: GripDrivenCase, run: ShaftRun, impact_time_s: float
) -> Delivery:
    """Read the bent club's delivery at the impact sample.

    The case guarantees that impact falls on a recorded sample, so the state is
    simulated, never interpolated.
    """
    from src.shared.python.impact_parameters.club_impact import club_impact_for
    from src.shared.python.impact_parameters.clubhead_series import ClubheadSeries
    from src.shared.python.impact_parameters.extract import extract_impact_parameters
    from src.shared.python.impact_parameters.flight_report import (
        swing_state_from_series,
    )

    index = int(np.argmin(np.abs(run.times_s - impact_time_s)))
    half_step = 0.5 * case.fitting_settings.integration_dt_s
    if abs(float(run.times_s[index]) - impact_time_s) > half_step:
        raise PredictionValidationError("no recorded sample falls on the impact time")
    frame = _target_frame(case)
    with _stage("impact_state"):
        series = ClubheadSeries(
            times_s=run.times_s,
            face_center_m=run.head_centre_m,
            velocity_mps=run.head_velocity_mps,
            face_normal=run.tip_rotation @ case.head.normal_club,
        )
        return Delivery(
            extract_impact_parameters(
                series, frame, impact_index=index, use_tools=False
            ),
            swing_state_from_series(
                series, index, frame, club_impact_for(case.club.name)
            ),
        )


def impact_law(club_name: str, normal_speed_mps: float) -> ImpactLaw:
    """Impact-model inputs of a club, chosen as ``flight_report`` chooses them."""
    from src.shared.python.impact_parameters.club_impact import (
        club_impact_for,
        rigid_gear_head_for,
    )
    from src.shared.python.physics.impact_model import ImpactParameters

    law = ImpactParameters(rigid_gear_head=rigid_gear_head_for(club_name))
    club = club_impact_for(club_name)
    return law if club is None else replace(law, cor=club.cor_at(normal_speed_mps))


def _flight_simulator(choice: FlightModelChoice) -> FlightSimulatorProtocol:
    if choice is FlightModelChoice.RUST_BALL_FLIGHT:
        from src.shared.python.physics.ball_simulator import BallFlightSimulator

        require_flight_model(choice)
        return BallFlightSimulator()
    return _RegistryFlight()


class _RegistryFlight:
    """Waterloo-Penner registry model behind the pipeline's simulator protocol."""

    def simulate_trajectory(
        self, launch: LaunchConditions, max_time: float = 10.0, dt: float = 0.01
    ) -> list[Any]:
        """Return the landed trajectory; an unfinished flight raises."""
        from src.shared.python.physics.ball_launch_conditions import TrajectoryPoint
        from src.shared.python.physics.flight_models import (
            FlightModelRegistry,
            FlightModelType,
            UnifiedLaunchConditions,
        )

        axis = np.asarray(launch.spin_axis, dtype=float)
        spin_vector = launch.spin_rate * RAD_S_PER_RPM * axis

        class VectorSpinLaunch(UnifiedLaunchConditions):
            """Launch that keeps the impact solver's exact spin vector.

            The tilt-angle form cannot carry the small spin component along the
            flight direction that a tilted face produces.
            """

            def get_spin_vector(self) -> np.ndarray:
                """Return the angular velocity from the impact solver, rad/s."""
                return spin_vector

        model = FlightModelRegistry.get_model(FlightModelType.WATERLOO_PENNER)
        result = model.simulate(
            VectorSpinLaunch(
                ball_speed=launch.velocity,
                launch_angle=launch.launch_angle,
                azimuth_angle=launch.azimuth_angle,
                spin_rate=launch.spin_rate,
            ),
            max_time=max_time,
            dt=dt,
        ).require_landing()
        # The registry model reports neither accelerations nor forces: NaN and an
        # empty mapping say so, and the pipeline metrics use neither.
        return [
            TrajectoryPoint(
                time=point.time,
                position=point.position,
                velocity=point.velocity,
                acceleration=np.full(3, math.nan),
                forces={},
                forces_model="not_reported",
            )
            for point in result.trajectory
        ]


def launch_and_flight(case: GripDrivenCase, state: SwingState) -> PipelineResult:
    """Solve impact and flight, refusing every result outside model validity.

    Raises:
        PredictionValidationError: If the face does not approach the ball, the
            launch spin exceeds the club's validity envelope, or the flight is
            invalid. A capped or truncated number is never returned.
    """
    from src.shared.python.impact_parameters.flight_report import spin_envelope_reason
    from src.shared.python.physics.swing_ball_flight_pipeline import (
        SwingBallFlightPipeline,
    )

    normal_speed = float(np.dot(state.clubhead_velocity, state.clubhead_orientation))
    if not normal_speed > 0.0:
        raise PredictionValidationError(
            f"the face does not approach the ball: {normal_speed} m/s along its normal"
        )
    simulator = _flight_simulator(case.flight_model)
    with _stage("launch_and_flight"):
        result = SwingBallFlightPipeline(
            impact_params=impact_law(case.club.name, normal_speed),
            flight_simulator=simulator,
        ).run(state, club=case.club.name)
    angle = result.launch_conditions.launch_angle
    if not 0.0 <= angle < math.pi / 2.0:  # the pipeline's own check can be off
        raise PredictionValidationError(f"launch angle {angle} rad is not a launch")
    meta = result.metadata
    reason = str(meta["flight_invalid_reason"]) if not meta["flight_valid"] else ""
    reason = reason or spin_envelope_reason(
        meta, result.launch_conditions.spin_rate, case.club.name
    )
    if reason:
        raise PredictionValidationError(f"flight outside model validity: {reason}")
    return result


def launch_outcomes(result: PipelineResult) -> Mapping[str, float]:
    """Convert launch and flight to scored quantities in SI units.

    The pipeline frame is x down-range, y left, z up; launch direction and spin
    axis are reported positive to the right, as ``impact_parameters`` does.
    ``back_spin`` is the spin component about the horizontal axis square to the
    launch heading (``UnifiedLaunchConditions.get_spin_vector``), so topspin is
    negative and the total spin is never passed off as backspin.
    """
    from src.shared.python.impact_parameters.flight_report import spin_axis_tilt_deg

    launch = result.launch_conditions
    if not launch.spin_rate > 0.0:
        raise ContractError("the spin axis is undefined for a launch without spin")
    axis = np.asarray(launch.spin_axis, dtype=float)
    heading = launch.azimuth_angle
    backspin_axis = np.array([math.sin(heading), -math.cos(heading), 0.0])
    return {
        "ball_speed": launch.velocity,
        "launch_angle": launch.launch_angle,
        "launch_direction": -heading,
        "back_spin": launch.spin_rate * RAD_S_PER_RPM * float(axis @ backspin_axis),
        "spin_axis": spin_axis_tilt_deg(axis) * RAD_PER_DEG,
        "carry_distance": result.carry_m,
    }
