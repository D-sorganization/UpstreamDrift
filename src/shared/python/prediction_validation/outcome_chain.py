"""Grip-driven shaft to ball-flight prediction plant (MPL-5, #17180).

Club pose track -> flexible shaft chain -> grip-driven simulation -> delivery at
impact -> launch -> flight, wrapped as a ``PredictionPlant``. Every stage calls
existing code (:mod:`outcome_chain_stages`); this module adds no physics.

Adaptation assumption: the grip track IS the fixed hand motion. Baseline and
intervention replay one identical track, so the golfer does not adapt to the
equipment (no re-timed release, no change of effort). That is exactly
``AdaptationAssumption.FIXED_HAND_MOTION`` and the plant supports no other.

Further limits: the shaft stiffness is calibrated from a flex frequency rating,
never bench-measured; the strike is at the face centre and the ball sits
wherever the face is at impact, so a bend never moves the strike point.

``side_spin`` is not an outcome: no existing code documents its sign.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import NDArray

from src.shared.python.prediction_validation.errors import (
    ContractError,
    PredictionValidationError,
)
from src.shared.python.prediction_validation.outcome_chain_stages import (
    RAD_PER_DEG,
    FlightModelChoice,
    ShaftSettings,
    build_chain,
    delivery_at_impact,
    impact_law,
    launch_and_flight,
    launch_outcomes,
    require_allowed_step,
    require_flight_model,
    run_shaft,
)
from src.shared.python.prediction_validation.plant import ParameterEstimate
from src.shared.python.prediction_validation.receipt import StageProvenance
from src.shared.python.prediction_validation.vocabulary import (
    DECLARED_PRIOR,
    SCORED_QUANTITIES,
    record_digest,
    require_enum,
    require_finite,
    require_finite_mapping,
    require_text,
)

if TYPE_CHECKING:
    from src.shared.python.club_fitting.grip_driven_shaft import HeadGeometry
    from src.shared.python.club_fitting.grip_motion import (
        ClubPoseTrack,
        FittingSettings,
    )
    from src.shared.python.motion_matching.club_models import ClubSpec

__all__ = [
    "ASSUMED_DAMPING_SCALE_SD",
    "ASSUMED_IMPACT_TIME_OFFSET_SD_S",
    "ASSUMED_STIFFNESS_CALIBRATION_SD",
    "LEAD_IN_HALF_RANGE_S",
    "FlightModelChoice",
    "GripDrivenCase",
    "GripDrivenShaftPlant",
    "declared_prior",
    "reference_grip_track",
    "reference_head_geometry",
]

#: ASSUMED prior standard deviations, not measurements. They stand until bench
#: data for the study shafts exists (deferred-validation record DV-17186).
ASSUMED_STIFFNESS_CALIBRATION_SD: Final = 0.10
ASSUMED_DAMPING_SCALE_SD: Final = 0.20
ASSUMED_IMPACT_TIME_OFFSET_SD_S: Final = 0.001

#: Half width of the sampled lead-in range about ``settings.lead_in_s``. This is a
#: numerical-sensitivity allowance, NOT a physical uncertainty of the golfer or
#: the shaft. The simulation starts the shaft at its static bend and at that bend's
#: rate, but not at its acceleration (#17197). The mismatch starts a small, lightly
#: damped free vibration that still rings at impact; its phase there follows the
#: lead-in. The club-speed change repeats after about 0.19 s of lead-in (driver,
#: reference arc), so a 0.20 s range spans every phase.
LEAD_IN_HALF_RANGE_S: Final = 0.10
#: Impact-time offsets, in prior standard deviations, the pose track must cover.
_IMPACT_OFFSET_MARGIN_SDS: Final = 5.0

_SUBJECT_PRIOR: Final[Mapping[str, tuple[float, float]]] = {
    "stiffness_calibration_factor": (1.0, ASSUMED_STIFFNESS_CALIBRATION_SD),
    "damping_scale": (1.0, ASSUMED_DAMPING_SCALE_SD),
    "impact_time_offset_s": (0.0, ASSUMED_IMPACT_TIME_OFFSET_SD_S),
    # Standard normal by construction: _lead_in maps it to the declared range.
    "lead_in_score": (0.0, 1.0),
}

#: Subject parameters that no measurement of a golfer or a shaft can inform.
_NUISANCE_PARAMETERS: Final[Mapping[str, tuple[float, float]]] = MappingProxyType(
    {"lead_in_score": _SUBJECT_PRIOR["lead_in_score"]}
)

#: Audit findings on this path, whichever flight model is chosen.
#: - UD-A-02: the driver launches with ``SwingState``'s default head inertia, the
#:   7-iron with one scaled from the same constant. A centred strike does not
#:   feel it, but the value is an input of the impact stage.
#: - UD-L-19: every run passes through the shaft-flex disclosure gate it covers.
#: Excluded: UD-C-23. ``set_shaft_properties`` of the MuJoCo engine is never
#: called here; the shaft is a chain of joints that MuJoCo does integrate.
#: UD-C-01, UD-Q-02, UD-G-01 and UD-H-02 concern torques and match verdicts.
_PATH_FINDINGS: Final = ("UD-A-02", "UD-L-19")
#: UD-A-10 (viscosity and landing of the default ball simulators) is on the
#: path only when the Rust-backed simulator is chosen.
_RUST_FLIGHT_FINDINGS: Final = ("UD-A-10",)

#: Measured on the reference arc (driver, four links, scale 1.0 to 0.8): the
#: club-speed change is -0.050, -0.020 and -0.042 m/s for lead-ins of 0.25, 0.35
#: and 0.45 s. It lies between -0.050 and -0.016 m/s for lead-ins from 0.20 to
#: 0.45 s; before the start had the bend's rate, between -0.127 and +0.041 m/s.
_LEAD_IN_TREATMENT: Final = (
    "The shaft starts at its static bend and at that bend's rate, but not at its "
    "acceleration. The remaining free vibration is lightly damped and still rings "
    "at impact, so the size of small club-speed changes depends on the lead-in "
    "time. The subject parameter lead_in_score therefore "
    f"samples the lead-in uniformly within {LEAD_IN_HALF_RANGE_S} s of the nominal "
    "value: a numerical-sensitivity allowance, not a physical uncertainty. The "
    "value at the estimate's mean uses the nominal lead-in only."
)

_SAMPLE_RATIO_TOLERANCE: Final = 1e-6

#: Covers the longest sampled lead-in, its history and the impact-time offsets.
_REFERENCE_START_S: Final = -0.75
_REFERENCE_END_S: Final = 0.05
_REFERENCE_SAMPLE_S: Final = 0.002


@dataclass(frozen=True, eq=False)
class GripDrivenCase:
    """Everything about a swing that an intervention does not change.

    Attributes:
        track: Club pose track: the fixed hand motion.
        club: Catalogue club; its shaft mass is replaced by the condition.
        head: Face centre and face normal in the club-body frame.
        impact_time_s: Nominal impact time on the track's clock.
        flight_model: Explicit flight model; never defaulted or substituted.
        settings: Integration settings; ``None`` loads ``club_fitting.json``.
        flex: Flex rating that fixes the calibrated baseline stiffness.
        target_direction: Horizontal unit target line (z is up). Signs assume a
            right-handed golfer.

    Raises:
        ContractError: On a wrong type, a non-finite value, a club whose head is
            not the catalogue head, an integration step above 1 ms, settings under
            which impact does not fall on a recorded sample, or a track that does
            not cover the declared lead-in range.
    """

    track: ClubPoseTrack
    club: ClubSpec
    head: HeadGeometry
    impact_time_s: float
    flight_model: FlightModelChoice
    settings: FittingSettings | None = None
    flex: str = "Stiff"
    target_direction: tuple[float, float, float] = (1.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        """Validate the fields and resolve the default settings."""
        from src.shared.python.club_fitting.grip_driven_shaft import HeadGeometry
        from src.shared.python.club_fitting.grip_motion import (
            ClubPoseTrack,
            FittingSettings,
            load_settings,
        )
        from src.shared.python.motion_matching.club_models import CLUBS, ClubSpec

        settings = load_settings() if self.settings is None else self.settings
        for value, kind in (
            (self.track, ClubPoseTrack),
            (self.club, ClubSpec),
            (self.head, HeadGeometry),
            (settings, FittingSettings),
        ):
            if not isinstance(value, kind):
                raise ContractError(f"expected {kind.__name__}, got {value!r}")
        catalogue = CLUBS.get(self.club.name)
        if catalogue is None or catalogue.head_mass_kg != self.club.head_mass_kg:
            # The impact model looks the head up by name and would ignore it.
            raise ContractError(
                f"club {self.club.name!r} must carry a catalogue head: {sorted(CLUBS)}"
            )
        require_allowed_step(settings)
        per_record = settings.integration_dt_s * settings.record_every
        ratio = settings.lead_in_s / per_record
        if abs(ratio - round(ratio)) > _SAMPLE_RATIO_TOLERANCE:
            raise ContractError(
                "lead_in_s must be a whole number of recorded steps, so that "
                f"impact is a simulated sample; got {ratio}"
            )
        _require_lead_in_range(self.track, settings, self.impact_time_s)
        target = tuple(
            require_finite(x, "target_direction") for x in self.target_direction
        )
        if (
            len(target) != 3
            or target[2] != 0.0
            or not math.isclose(math.hypot(*target), 1.0, abs_tol=1e-9)
        ):
            raise ContractError("target_direction must be a horizontal unit vector")
        for name, checked in (
            ("impact_time_s", require_finite(self.impact_time_s, "impact_time_s")),
            (
                "flight_model",
                require_enum(FlightModelChoice, self.flight_model, "flight_model"),
            ),
            ("settings", settings),
            ("flex", require_text(self.flex, "flex")),
            ("target_direction", target),
        ):
            object.__setattr__(self, name, checked)

    @property
    def fitting_settings(self) -> FittingSettings:
        """The resolved integration settings."""
        if self.settings is None:
            raise ContractError("settings were not resolved")
        return self.settings


class GripDrivenShaftPlant:
    """Outcome chain of one fixed hand motion as a ``PredictionPlant``.

    The case's grip track is replayed unchanged for every subject and condition
    (``fixed_hand_motion``). A receipt built from this plant stays blocked while
    a finding in ``required_prerequisites`` is open.

    Condition parameters: ``shaft_stiffness_scale`` multiplies every chain
    spring; ``shaft_mass_kg`` swaps in a shaft of that mass with the same flex
    frequency rating (the existing builder recalibrates the modulus). Head mass
    and club length are not offered: the same recalibration would stiffen the
    shaft under a heavier head, which is not what changing a head does.

    Subject parameters: ``stiffness_calibration_factor`` multiplies the stiffness
    of both shafts, ``damping_scale`` their damping factor, and
    ``impact_time_offset_s`` moves impact along the track. ``lead_in_score`` is
    not a property of the golfer: it is a standard normal score that the plant
    maps to a lead-in time uniform within ``LEAD_IN_HALF_RANGE_S`` of the case's
    ``lead_in_s``, so that intervals include this numerical sensitivity. Zero is
    the nominal lead-in. No measurement informs it, so it is declared in
    ``nuisance_parameters``: a calibration holds it, and a prediction blocks on an
    estimate that narrows it.

    Raises:
        PredictionValidationError: If the case's flight model cannot run here.
    """

    def __init__(self, case: GripDrivenCase) -> None:
        if not isinstance(case, GripDrivenCase):
            raise ContractError(f"case must be a GripDrivenCase, got {case!r}")
        require_flight_model(case.flight_model)
        rust = case.flight_model is FlightModelChoice.RUST_BALL_FLIGHT
        self.case = case
        self.plant_id = "grip_driven_shaft_outcome_chain"
        self.plant_version = "4"
        self.subject_parameter_names: tuple[str, ...] = tuple(_SUBJECT_PRIOR)
        self.condition_parameter_names: tuple[str, ...] = (
            "shaft_stiffness_scale",
            "shaft_mass_kg",
        )
        self.outcome_quantities: tuple[str, ...] = tuple(
            name for name in SCORED_QUANTITIES if name != "side_spin"
        )
        self.required_prerequisites: tuple[str, ...] = _PATH_FINDINGS + (
            _RUST_FLIGHT_FINDINGS if rust else ()
        )
        self.nuisance_parameters: Mapping[str, tuple[float, float]] = (
            _NUISANCE_PARAMETERS
        )

    def simulate(
        self, subject: Mapping[str, float], condition: Mapping[str, float]
    ) -> Mapping[str, float]:
        """Run the chain once and return every outcome in SI units.

        Raises:
            ContractError: On missing, unknown, non-finite or out-of-range
                parameters.
            PredictionValidationError: If a stage refuses or leaves its model's
                validity; no partial result is returned.
        """
        theta = _parameters(subject, self.subject_parameter_names, "subject")
        equipment = _parameters(condition, self.condition_parameter_names, "condition")
        shaft = ShaftSettings(
            stiffness_scale=_positive(equipment, "shaft_stiffness_scale")
            * _positive(theta, "stiffness_calibration_factor"),
            damping_scale=_positive(theta, "damping_scale"),
            mass_kg=_positive(equipment, "shaft_mass_kg"),
        )
        impact = self.case.impact_time_s + theta["impact_time_offset_s"]
        settings = _with_lead_in(self.case.fitting_settings, theta["lead_in_score"])
        run = run_shaft(self.case, build_chain(self.case, shaft), impact, settings)
        delivery = delivery_at_impact(self.case, run, impact)
        head = delivery.parameters
        outcomes = {
            "club_speed": head.clubhead_speed_mps,
            "attack_angle": head.attack_angle_deg * RAD_PER_DEG,
            "club_path": _available(head.club_path_deg, "club_path") * RAD_PER_DEG,
            "face_angle": _available(head.face_angle_deg, "face_angle") * RAD_PER_DEG,
            "dynamic_loft": _available(head.dynamic_loft_deg, "dynamic_loft")
            * RAD_PER_DEG,
            **launch_outcomes(launch_and_flight(self.case, delivery.state)),
        }
        return {
            name: require_finite(float(outcomes[name]), name)
            for name in self.outcome_quantities
        }

    def stage_provenance(self) -> tuple[StageProvenance, ...]:
        """Return one record per stage.

        Each digest covers the stage's fixed inputs and the digest of the stage
        before it. Subject and condition values are recorded in the receipt.
        """
        stages: list[StageProvenance] = []
        for stage, model_id, model_version, inputs, notes in _stage_rows(self.case):
            upstream = stages[-1].inputs_digest if stages else None
            digest = record_digest({"upstream": upstream, "inputs": inputs})
            stages.append(
                StageProvenance(stage, model_id, model_version, digest, notes)
            )
        return tuple(stages)


def _parameters(
    values: Mapping[str, float], names: tuple[str, ...], role: str
) -> Mapping[str, float]:
    checked = require_finite_mapping(values, role)
    if set(checked) != set(names):
        raise ContractError(
            f"{role} parameters must be exactly {sorted(names)}, got {sorted(checked)}"
        )
    return checked


def _require_lead_in_range(
    track: ClubPoseTrack, settings: FittingSettings, impact_time_s: float
) -> None:
    """Refuse a case that cannot run at every lead-in of the declared range.

    One refused draw blocks a whole receipt, so the reason is given up front.
    """
    impact = require_finite(impact_time_s, "impact_time_s")
    if not settings.lead_in_s > LEAD_IN_HALF_RANGE_S:
        raise ContractError(
            f"lead_in_s must exceed the declared half range {LEAD_IN_HALF_RANGE_S} s, "
            f"got {settings.lead_in_s}"
        )
    needed = (
        settings.lead_in_s
        + LEAD_IN_HALF_RANGE_S
        + settings.history_before_start_s
        + _IMPACT_OFFSET_MARGIN_SDS * ASSUMED_IMPACT_TIME_OFFSET_SD_S
    )
    available = impact - float(track.times_s[0])
    if available < needed:
        raise ContractError(
            f"the pose track covers {available:.3f} s before impact; the declared "
            f"lead-in range and its history need {needed:.3f} s"
        )


def _with_lead_in(settings: FittingSettings, score: float) -> FittingSettings:
    """Return ``settings`` at the lead-in time that ``score`` stands for.

    The normal distribution function turns a standard normal score into a uniform
    lead-in, bounded by the declared range whatever the score. Impact must stay a
    recorded sample, so the time step is stretched by at most half a record in the
    whole lead-in. Rounding the lead-in instead would make outcomes a step
    function of the score, with a zero derivative almost everywhere.
    """
    if score == 0.0:
        return settings
    uniform = math.erf(score / math.sqrt(2.0))
    lead_in = settings.lead_in_s + LEAD_IN_HALF_RANGE_S * uniform
    per_record = settings.integration_dt_s * settings.record_every
    steps = max(1, round(lead_in / per_record)) * settings.record_every
    return replace(settings, lead_in_s=lead_in, integration_dt_s=lead_in / steps)


def _positive(values: Mapping[str, float], name: str) -> float:
    if not values[name] > 0.0:
        raise ContractError(f"{name} must be positive, got {values[name]}")
    return values[name]


def _available(value: float | None, name: str) -> float:
    if value is None:
        raise PredictionValidationError(f"{name} is undefined for this delivery")
    return value


def _stage_rows(
    case: GripDrivenCase,
) -> list[tuple[str, str, str, dict[str, Any], str]]:
    """Stage name, model id, version, fixed inputs and notes, in chain order."""
    from src.shared.python.club_fitting.flex_sweep import DISCLOSURES
    from src.shared.python.impact_parameters.club_impact import (
        club_impact_for,
        rigid_gear_head_for,
    )
    from src.shared.python.motion_matching.club_shaft_chain import PROFILE_STATUS
    from src.shared.python.physics.impact_model import ImpactModelType

    club = _plain(asdict(case.club))
    club_impact = club_impact_for(case.club.name)
    settings = asdict(case.fitting_settings)
    track, head = case.track, case.head
    unversioned = "module declares no version"
    rigid_body = ImpactModelType.RIGID_BODY
    flight_id, flight_version, flight_inputs = _flight_identity(case.flight_model)
    return [
        (
            "shaft_chain",
            "motion_matching.club_shaft_chain.build_shaft_chain",
            unversioned,
            {"club": club, "flex": case.flex, "links": settings["chain_links"]},
            "Bending stiffness is calibrated from a flex frequency rating and is "
            f"not bench-measured (profile status {PROFILE_STATUS}).",
        ),
        (
            "grip_driven_shaft",
            "club_fitting.grip_driven_shaft.simulate_grip_driven_shaft",
            f"mujoco {version('mujoco')}",
            {
                "times_s": track.times_s.tolist(),
                "grip_m": track.grip_m.tolist(),
                "rotation": track.rotation.tolist(),
                "head_centre_m": head.centre_club_m.tolist(),
                "head_normal": head.normal_club.tolist(),
                "impact_time_s": case.impact_time_s,
                "settings": settings,
                "lead_in_half_range_s": LEAD_IN_HALF_RANGE_S,
            },
            " ".join((*DISCLOSURES.values(), _LEAD_IN_TREATMENT)),
        ),
        (
            "impact_state",
            "impact_parameters.extract.extract_impact_parameters",
            unversioned,
            {"target_direction": list(case.target_direction), "handedness": "right"},
            "Face-centre strike; clubhead angular velocity is passed as zero.",
        ),
        (
            "launch",
            f"physics.impact_model.{rigid_body.name.lower()}",
            unversioned,
            {
                "club_impact": None if club_impact is None else asdict(club_impact),
                "gear_head": _plain(asdict(rigid_gear_head_for(case.club.name))),
                # COR at rest speed; its speed law is in club_impact.
                "law": _plain(asdict(impact_law(case.club.name, 0.0))),
            },
            "A null club_impact means the pipeline's driver head defaults, whose "
            "head mass differs slightly from the catalogue head on the shaft.",
        ),
        ("flight", flight_id, flight_version, flight_inputs, "Carry only; no roll."),
    ]


def _flight_identity(choice: FlightModelChoice) -> tuple[str, str, dict[str, Any]]:
    from src.shared.python.physics.ball_launch_conditions import (
        EnvironmentalConditions,
    )

    environment = asdict(EnvironmentalConditions())
    environment["wind_velocity"] = environment["wind_velocity"].tolist()
    if choice is FlightModelChoice.RUST_BALL_FLIGHT:
        from src.shared.python.physics.rust_kernel import MIN_PHYSICS_REVISION

        return (
            "physics.ball_simulator.BallFlightSimulator",
            f"upstream_physics PHYSICS_REVISION >= {MIN_PHYSICS_REVISION}",
            {"model": choice.value, "environment": environment},
        )
    from src.shared.python.physics.flight_models import (
        WATERLOO_PENNER_COEFFICIENTS,
        FlightModelRegistry,
        FlightModelType,
    )

    model = FlightModelRegistry.get_model(FlightModelType.WATERLOO_PENNER)
    return (
        f"physics.flight_models.{type(model).__name__}",
        f"{WATERLOO_PENNER_COEFFICIENTS.name}; scipy {version('scipy')}",
        {
            "model": choice.value,
            "coefficients": model.coefficients,
            "environment": environment,
        },
    )


def _plain(document: dict[str, Any]) -> dict[str, Any]:
    """Replace the tuples of a flat ``asdict`` document by lists."""
    return {
        key: list(value) if isinstance(value, tuple) else value
        for key, value in document.items()
    }


def declared_prior() -> ParameterEstimate:
    """Return the independent ASSUMED prior of the subject parameters.

    The physical widths are declared, not measured: see the ``ASSUMED_*``
    constants and deferred-validation record DV-17186. ``lead_in_score`` is a
    numerical-sensitivity allowance: see ``LEAD_IN_HALF_RANGE_S``.
    """
    means, widths = zip(*_SUBJECT_PRIOR.values(), strict=True)
    return ParameterEstimate(
        names=tuple(_SUBJECT_PRIOR),
        mean=means,
        covariance=tuple(tuple(row) for row in np.diag(np.square(widths)).tolist()),
        source=DECLARED_PRIOR,
        calibration_digest=None,
        n_calibration_units=0,
    )


def _club_axes_at_impact(shaft_plane_rad: float) -> NDArray[np.float64]:
    """Club axes as columns in the world: face +x, shaft +y down the plane."""
    forward = np.array([1.0, 0.0, 0.0])
    shaft = np.array([0.0, -math.cos(shaft_plane_rad), -math.sin(shaft_plane_rad)])
    return np.column_stack([forward, shaft, np.cross(forward, shaft)])


def reference_grip_track(
    angular_rate_rad_s: float = 28.0,
    angular_acceleration_rad_s2: float = 60.0,
    hub_radius_m: float = 0.70,
    shaft_plane_rad: float = 0.90,
) -> ClubPoseTrack:
    """Return a SYNTHETIC planar arc for demonstrations; not a measured swing.

    Arm and club turn as one rigid lever about a fixed hub in an inclined plane,
    with constant angular acceleration. At time zero (impact) the club is at the
    bottom of the arc and its head moves along +x, the default target line.

    Args:
        angular_rate_rad_s: Rotation rate at impact.
        angular_acceleration_rad_s2: Constant angular acceleration.
        hub_radius_m: Distance from the hub to the grip point.
        shaft_plane_rad: Angle of the swing plane above the ground.
    """
    from scipy.spatial.transform import Rotation

    from src.shared.python.club_fitting.grip_motion import ClubPoseTrack

    for value, name in (
        (angular_rate_rad_s, "angular_rate_rad_s"),
        (angular_acceleration_rad_s2, "angular_acceleration_rad_s2"),
        (hub_radius_m, "hub_radius_m"),
        (shaft_plane_rad, "shaft_plane_rad"),
    ):
        require_finite(value, name)
    count = round((_REFERENCE_END_S - _REFERENCE_START_S) / _REFERENCE_SAMPLE_S) + 1
    times = np.linspace(_REFERENCE_START_S, _REFERENCE_END_S, count)
    angle = angular_rate_rad_s * times + 0.5 * angular_acceleration_rad_s2 * times**2
    at_impact = _club_axes_at_impact(shaft_plane_rad)
    normal = np.cross(at_impact[:, 1], at_impact[:, 0])
    turn = Rotation.from_rotvec(np.outer(angle, normal))
    rotation = turn.as_matrix() @ at_impact
    return ClubPoseTrack(times, hub_radius_m * rotation[:, :, 1], rotation)


def reference_head_geometry(
    loft_rad: float, shaft_plane_rad: float = 0.90
) -> HeadGeometry:
    """Return the SYNTHETIC head that is square with ``loft_rad`` at impact.

    The face normal is set in the world frame of :func:`reference_grip_track` at
    time zero for an undeflected shaft, so any other delivery is shaft bend.
    """
    from src.shared.python.club_fitting.grip_driven_shaft import HeadGeometry
    from src.shared.python.motion_matching.club_models import HEAD_HEIGHT_M

    loft = require_finite(loft_rad, "loft_rad")
    plane = require_finite(shaft_plane_rad, "shaft_plane_rad")
    normal = np.array([math.cos(loft), 0.0, math.sin(loft)])
    return HeadGeometry(
        np.array([0.0, 0.0, HEAD_HEIGHT_M]), _club_axes_at_impact(plane).T @ normal
    )
