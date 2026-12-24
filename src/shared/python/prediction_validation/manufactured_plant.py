"""Manufactured test plants with an analytically known answer (MPL-6, #17181).

These plants are test equipment, not models. They borrow the shape of golf
relations so that the numbers look familiar, but every coefficient is invented
and nothing here claims to describe a golfer, a club or a ball. Their only use is
to check that calibration, prediction and scoring recover an answer that is
known in closed form, and that scoring fails when it should.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from src.shared.python.core.physics_constants import GRAVITY_M_S2
from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.receipt import StageProvenance
from src.shared.python.prediction_validation.vocabulary import (
    record_digest,
    require_finite,
    require_positive,
)

__all__ = [
    "CONDITION_PARAMETERS",
    "HAND_SPEED_FEATURE",
    "MANUFACTURED_OUTCOMES",
    "REFERENCE_CONDITION",
    "SUBJECT_PARAMETERS",
    "AdaptingGolferPlant",
    "ManufacturedPlant",
]

SUBJECT_PARAMETERS: Final = (
    "hand_speed_mps",
    "release_gain",
    "delivered_loft_offset_rad",
)
CONDITION_PARAMETERS: Final = (
    "club_length_m",
    "head_mass_kg",
    "shaft_stiffness_scale",
    "static_loft_rad",
)
MANUFACTURED_OUTCOMES: Final = (
    "club_speed",
    "ball_speed",
    "launch_angle",
    "back_spin",
    "carry_distance",
)

#: Kinematic channel a capture rig would observe; a pre-registered feature name.
HAND_SPEED_FEATURE: Final = "lead_hand_speed_at_impact"

#: Invented coefficients. Chosen for driver-like magnitudes, not fitted to data.
_COEFFICIENTS: Final[dict[str, float]] = {
    "reference_length_m": 1.14,
    "reference_head_mass_kg": 0.2,
    "reference_release_gain": 4.0,
    "kick_rad_per_gain": 0.01,
    "attack_rad_per_gain": 0.06,
    "restitution": 0.83,
    "ball_mass_kg": 0.0459,
    "launch_loft_share": 0.85,
    "spin_rad_per_m": 24.0,
    "lift_angle_s": 0.0006,
    "drag_speed_mps": 250.0,
    "gravity_mps2": float(GRAVITY_M_S2),
}
_L_REF: Final = _COEFFICIENTS["reference_length_m"]
_M_REF: Final = _COEFFICIENTS["reference_head_mass_kg"]

#: Condition at which the adapting golfer does not adapt.
REFERENCE_CONDITION: Final[dict[str, float]] = {
    "club_length_m": _L_REF,
    "head_mass_kg": _M_REF,
    "shaft_stiffness_scale": 1.0,
    "static_loft_rad": 0.18,
}
_POSITIVE_CONDITIONS: Final = (
    "club_length_m",
    "head_mass_kg",
    "shaft_stiffness_scale",
)
_POSITIVE_SUBJECT: Final = ("hand_speed_mps", "release_gain")
_QUARTER_TURN: Final = 0.5 * math.pi


def _checked(
    values: Mapping[str, float], names: tuple[str, ...], role: str
) -> dict[str, float]:
    if set(values) != set(names):
        raise ContractError(
            f"{role} parameters must be exactly {sorted(names)}, got {sorted(values)}"
        )
    return {name: require_finite(values[name], name) for name in names}


def _outcome_map(
    subject: Mapping[str, float], condition: Mapping[str, float]
) -> dict[str, float]:
    """Evaluate the closed-form outcome map; all arguments are validated.

    Raises:
        ContractError: If an angle leaves the range in which its sine or cosine
            has the intended sign, or a value overflows.
    """
    k = _COEFFICIENTS
    gain = subject["release_gain"]
    mass = condition["head_mass_kg"]
    mass_ratio = mass / _M_REF
    release = gain * condition["club_length_m"] / _L_REF * 2.0 / (1.0 + mass_ratio)
    club_speed = subject["hand_speed_mps"] * (1.0 + release)
    kick = k["kick_rad_per_gain"] * gain * mass_ratio
    loft = (
        condition["static_loft_rad"]
        + subject["delivered_loft_offset_rad"]
        + kick / condition["shaft_stiffness_scale"]
    )
    # The attack angle gives the release gain its own path into launch and spin.
    # Without it the gain and hand speed are confounded at a single condition.
    attack = k["attack_rad_per_gain"] * (gain - k["reference_release_gain"])
    spin_loft = loft - attack
    # Also true for an infinite or undefined angle. Outside this range the face
    # points away from the ball and the ball speed would be negative.
    if not abs(spin_loft) < _QUARTER_TURN:
        raise ContractError(
            f"spin loft must be within a quarter turn, got {spin_loft} rad"
        )
    smash = (1.0 + k["restitution"]) * mass / (mass + k["ball_mass_kg"])
    ball_speed = club_speed * smash * math.cos(spin_loft)
    share = k["launch_loft_share"]
    launch = share * loft + (1.0 - share) * attack
    spin = k["spin_rad_per_m"] * club_speed * math.sin(spin_loft)
    reach = ball_speed * ball_speed / k["gravity_mps2"]
    flight_angle = launch + k["lift_angle_s"] * spin
    # Outside this range the carry would be negative.
    if not 0.0 <= flight_angle <= _QUARTER_TURN:
        raise ContractError(
            f"flight angle must be in the first quadrant, got {flight_angle} rad"
        )
    carry = reach * math.sin(2.0 * flight_angle)
    outcomes = {
        "club_speed": club_speed,
        "ball_speed": ball_speed,
        "launch_angle": launch,
        "back_spin": spin,
        "carry_distance": carry / (1.0 + ball_speed / k["drag_speed_mps"]),
    }
    return {name: require_finite(value, name) for name, value in outcomes.items()}


class ManufacturedPlant:
    """Closed-form test plant; it makes no claim to describe a golfer.

    The map is smooth and nonlinear in every subject and condition parameter
    group and holds the subject parameters fixed when the condition changes, so
    it satisfies the ``fixed_hand_motion`` assumption by construction.
    """

    plant_id: str = "manufactured-test-plant"
    plant_version: str = "1"
    subject_parameter_names: tuple[str, ...] = SUBJECT_PARAMETERS
    condition_parameter_names: tuple[str, ...] = CONDITION_PARAMETERS
    outcome_quantities: tuple[str, ...] = MANUFACTURED_OUTCOMES
    required_prerequisites: tuple[str, ...] = ()
    nuisance_parameters: Mapping[str, tuple[float, float]] = MappingProxyType({})

    def simulate(
        self, subject: Mapping[str, float], condition: Mapping[str, float]
    ) -> Mapping[str, float]:
        """Return the outcomes in SI units.

        Raises:
            ContractError: If a parameter is missing, unknown or non-finite, if
                a length, mass, stiffness, hand speed or release gain is not
                positive, or if the parameters together leave the range in which
                the formulas mean something.
        """
        response, checked_condition = self._effective(subject, condition)
        return _outcome_map(response, checked_condition)

    def observable_kinematics(
        self, subject: Mapping[str, float], condition: Mapping[str, float]
    ) -> Mapping[str, float]:
        """Return the noise-free kinematics a capture rig would see, in m/s.

        It is the hand speed in effect under ``condition``, so it moves with the
        club only when the golfer adapts.

        Raises:
            ContractError: As for :meth:`simulate`.
        """
        response, _ = self._effective(subject, condition)
        return {HAND_SPEED_FEATURE: response["hand_speed_mps"]}

    def stage_provenance(self) -> tuple[StageProvenance, ...]:
        """Return the single stage, labelled as manufactured."""
        return (
            StageProvenance(
                stage="manufactured_outcome_map",
                model_id=self.plant_id,
                model_version=self.plant_version,
                inputs_digest=record_digest(self._inputs()),
                notes="Manufactured test plant; it does not describe a golfer.",
            ),
        )

    def _effective(
        self, subject: Mapping[str, float], condition: Mapping[str, float]
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Return the validated subject response and condition."""
        checked_subject = _checked(subject, SUBJECT_PARAMETERS, "subject")
        checked_condition = _checked(condition, CONDITION_PARAMETERS, "condition")
        for name in _POSITIVE_CONDITIONS:
            require_positive(checked_condition[name], name)
        for name in _POSITIVE_SUBJECT:
            require_positive(checked_subject[name], name)
        response = self._subject_response(checked_subject, checked_condition)
        for name in _POSITIVE_SUBJECT:
            # An adaptation can underflow to zero or overflow.
            require_positive(response[name], name)
        return response, checked_condition

    def _subject_response(
        self, subject: dict[str, float], condition: Mapping[str, float]
    ) -> dict[str, float]:
        """Return the subject parameters in effect under ``condition``."""
        return subject

    def _inputs(self) -> dict[str, float]:
        return dict(_COEFFICIENTS)


class AdaptingGolferPlant(ManufacturedPlant):
    """Manufactured truth whose hand speed depends on the club.

    It makes no claim to describe a golfer. It exists as the truth in a negative
    control: a longer or heavier club is swung slower, which a fixed-hand model
    cannot represent, so a correct scorecard must reject that model. Hand speed
    is multiplied by ``(length / reference) ** -length_sensitivity`` and
    ``(mass / reference) ** -head_mass_sensitivity``; the release gain follows
    the same mass law with ``release_sensitivity``. With all sensitivities zero
    the outcomes equal :class:`ManufacturedPlant` exactly.

    Args:
        length_sensitivity: Exponent of the club-length slowdown, at least zero.
        head_mass_sensitivity: Exponent of the head-mass slowdown, at least zero.
        release_sensitivity: Exponent of the release-gain loss with head mass.

    Raises:
        ContractError: If a sensitivity is negative or not finite.
    """

    plant_id: str = "manufactured-adapting-golfer-truth"

    def __init__(
        self,
        *,
        length_sensitivity: float,
        head_mass_sensitivity: float,
        release_sensitivity: float = 0.0,
    ) -> None:
        self._sensitivities = {
            "length_sensitivity": require_finite(
                length_sensitivity, "length_sensitivity"
            ),
            "head_mass_sensitivity": require_finite(
                head_mass_sensitivity, "head_mass_sensitivity"
            ),
            "release_sensitivity": require_finite(
                release_sensitivity, "release_sensitivity"
            ),
        }
        for name, value in self._sensitivities.items():
            if value < 0.0:
                raise ContractError(f"{name} must not be negative, got {value}")

    def _subject_response(
        self, subject: dict[str, float], condition: Mapping[str, float]
    ) -> dict[str, float]:
        length_ratio = condition["club_length_m"] / _L_REF
        mass_ratio = condition["head_mass_kg"] / _M_REF
        sensitivity = self._sensitivities
        try:
            slowdown = (
                length_ratio ** -sensitivity["length_sensitivity"]
                * mass_ratio ** -sensitivity["head_mass_sensitivity"]
            )
            release_loss = mass_ratio ** -sensitivity["release_sensitivity"]
        except ArithmeticError as error:
            raise ContractError(
                f"the adaptation to {dict(condition)} leaves the float range"
            ) from error
        return {
            **subject,
            "hand_speed_mps": subject["hand_speed_mps"] * slowdown,
            "release_gain": subject["release_gain"] * release_loss,
        }

    def _inputs(self) -> dict[str, float]:
        return {**super()._inputs(), **self._sensitivities}
