"""Stature-normalised grip landmarks, seating lines and V-ray references (#16113).

Named anatomy replaces fixed mesh offsets so one description drives every engine
and follows the subject: positions are fractions of hand length, and
:mod:`src.shared.python.hand_size` derives that length from stature (#13757). The
palm/knuckle boundary is recomputed from the governed de Leva table 4 rows this
repository already carries; the palm-internal fractions are a generic anatomical
scaffold pending the measured study (#13759). No named-person preset and no private
capture path is referenced here.

Frames. Palm frame (right hand, mirrored in ``x`` for the left): origin at the wrist
crease on the hand mid-line, ``+x`` radial toward the thumb, ``+y`` distal along the
third metacarpal, ``+z`` out of the palmar surface. Address head frame: ``+x``
trail-lateral, ``+y`` down the shaft toward the clubhead, ``+z`` up.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import numpy.typing as npt

from src.shared.python import hand_size
from src.shared.python.body_segment_parameters.de_leva_1996 import table4_row
from src.shared.python.contracts import require

#: Stature band the scaffold is defined over, as in :mod:`hand_size`.
STATURE_RANGE_M = (1.35, 2.20)

#: Half hand breadth in hand-length units (governed ANSUR ratio).
HALF_BREADTH = hand_size.BREADTH_OVER_LENGTH_UNSPECIFIED / 2.0

#: Address shaft axis: ``+y`` down the shaft toward the clubhead, the same
#: convention as :mod:`model_appearance.grip_pose`.
SHAFT_AXIS_UNIT = (0.0, 1.0, 0.0)

#: Azimuth of a neutral lead-hand V from the shaft-frame up, degrees. The measured
#: value is PR-2/PR-3 work (#16114, #16115); this is the generic scaffold constant.
V_RAY_BASE_DEG = 4.0

#: Chin and right-eye offsets at address, as fractions of stature. Only their
#: directions enter the V-ray scale, so the reading is stature-invariant.
CHIN_OVER_STATURE = (0.010, -0.085, 0.290)
RIGHT_EYE_OVER_STATURE = (0.048, -0.075, 0.355)


def _hand_fraction(row_id: str) -> float:
    """One de Leva hand row over wrist-crease-to-middle-fingertip, both sexes mean.

    Recomputed from the governed table rather than typed in, so re-deriving that
    table moves the scaffold instead of leaving a stale literal behind.
    """
    ratios = [
        table4_row(row_id, sex).length_m / table4_row("hand_wjc_dac3", sex).length_m
        for sex in ("male", "female")
    ]
    return math.fsum(ratios) / len(ratios)


#: Wrist crease to third metacarpal head (the knuckle line) over hand length.
METACARPAL_HEAD_FRACTION = _hand_fraction("hand_wjc_met3")

#: The proximal digital crease sits a few percent of hand length past the knuckle.
PROXIMAL_CREASE_FRACTION = METACARPAL_HEAD_FRACTION + 0.045

#: Every named landmark as ``(x, y, z)`` fractions of hand length in the palm frame.
#: Soft tissue proud of the palm is positive ``z``; a groove or the cup is negative.
REFERENCE_LANDMARK_FRACTIONS: Mapping[str, tuple[float, float, float]] = (
    MappingProxyType(
        {
            "lead_hypothenar_heel_pad": (-0.80 * HALF_BREADTH, 0.16, 0.05),
            "lead_index_proximal_crease": (
                0.75 * HALF_BREADTH,
                PROXIMAL_CREASE_FRACTION,
                0.0,
            ),
            "trail_crease_ulnar_end": (
                -0.85 * HALF_BREADTH,
                PROXIMAL_CREASE_FRACTION,
                0.0,
            ),
            "trail_crease_radial_end": (
                0.85 * HALF_BREADTH,
                METACARPAL_HEAD_FRACTION + 0.02,
                0.0,
            ),
            "trail_pinky_groove_proximal": (-0.85 * HALF_BREADTH, 0.38, -0.03),
            "trail_pinky_groove_distal": (-0.70 * HALF_BREADTH, 0.47, -0.03),
            "trail_palm_cup_lateral": (-0.45 * HALF_BREADTH, 0.26, -0.04),
            "trail_palm_cup_medial": (0.45 * HALF_BREADTH, 0.30, -0.04),
        }
    )
)

GRIP_LANDMARK_NAMES: tuple[str, ...] = tuple(REFERENCE_LANDMARK_FRACTIONS)

#: The four named seating lines. Each resolves through two landmarks above, never
#: through a fixed offset, so the trail hand finally has an anatomical seat.
LEAD_PALM_DIAGONAL = "lead_palm_diagonal"
TRAIL_PROXIMAL_CREASE = "trail_proximal_finger_crease"
TRAIL_OVERLAP_PINKY_GROOVE = "trail_overlap_pinky_groove"
TRAIL_PALM_CUP_POCKET = "trail_palm_cup_pocket"

SEATING_LINES: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        LEAD_PALM_DIAGONAL: ("lead_hypothenar_heel_pad", "lead_index_proximal_crease"),
        TRAIL_PROXIMAL_CREASE: ("trail_crease_ulnar_end", "trail_crease_radial_end"),
        TRAIL_OVERLAP_PINKY_GROOVE: (
            "trail_pinky_groove_proximal",
            "trail_pinky_groove_distal",
        ),
        TRAIL_PALM_CUP_POCKET: ("trail_palm_cup_lateral", "trail_palm_cup_medial"),
    }
)

SEATING_LINE_NAMES: tuple[str, ...] = tuple(SEATING_LINES)


def _require_stature(stature_m: float) -> float:
    """DbC: *stature_m* is a finite real number inside :data:`STATURE_RANGE_M`."""
    if isinstance(stature_m, bool) or not isinstance(stature_m, (int, float)):
        msg = f"stature_m must be a real number, got {stature_m!r}"
        raise TypeError(msg)
    value = float(stature_m)
    low, high = STATURE_RANGE_M
    require(math.isfinite(value), f"stature_m must be finite, got {value}")
    require(low <= value <= high, f"stature_m {value} outside [{low}, {high}] m")
    return value


def _unit(axis: npt.ArrayLike, name: str = "axis") -> npt.NDArray[np.float64]:
    """DbC: normalise a 3-vector, refusing a wrong shape or a zero vector."""
    vector = np.asarray(axis, dtype=float)
    require(
        vector.shape == (3,), f"{name} must be a 3-vector, got shape {vector.shape}"
    )
    norm = float(np.linalg.norm(vector))
    require(norm > 1e-12, f"{name} must not be a zero vector")
    return vector / norm


def _bearing(
    point: tuple[float, float, float], axis: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Unit grip-to-``point`` direction inside the plane normal to ``axis``."""
    out = np.asarray(point, dtype=float) - float(np.dot(point, axis)) * axis
    norm = float(np.linalg.norm(out))
    require(norm > 1e-12, "reference point lies along the shaft axis")
    return out / norm


def _plane_angle_deg(
    start: npt.NDArray[np.float64],
    stop: npt.NDArray[np.float64],
    axis: npt.NDArray[np.float64],
) -> float:
    """Signed angle in degrees from ``start`` to ``stop`` about ``axis``."""
    return math.degrees(
        math.atan2(
            float(np.dot(np.cross(start, stop), axis)), float(np.dot(start, stop))
        )
    )


@dataclass(frozen=True)
class SeatingLine:
    """One named seating line, resolved through two named landmarks, in metres."""

    name: str
    start_name: str
    end_name: str
    start_m: tuple[float, float, float]
    end_m: tuple[float, float, float]

    def vector(self) -> npt.NDArray[np.float64]:
        """Displacement from the start landmark to the end landmark, metres."""
        return np.subtract(self.end_m, self.start_m)

    def length_m(self) -> float:
        """True length of the line on this subject's hand."""
        return float(np.linalg.norm(self.vector()))

    def direction(self) -> npt.NDArray[np.float64]:
        """Unit vector along the line in the palm frame."""
        return self.vector() / self.length_m()

    def azimuth_deg(self) -> float:
        """Signed angle from the finger axis (``+y``) toward the thumb side (``+x``).

        This is the palm diagonal *measured* from the named landmarks, which is what
        replaces the single hard-coded 40 deg tilt. Being a direction ratio it is
        invariant under subject scale, so the seat holds at any stature.
        """
        direction = self.direction()
        return math.degrees(math.atan2(float(direction[0]), float(direction[1])))


@dataclass(frozen=True)
class GripLandmarks:
    """The subject-scaled named landmark set for one pair of hands."""

    stature_m: float
    hand_length_m: float

    def point_m(self, name: str) -> tuple[float, float, float]:
        """Position of one named landmark in the palm frame, metres."""
        try:
            offset = REFERENCE_LANDMARK_FRACTIONS[name]
        except KeyError:
            msg = (
                f"unknown grip landmark {name!r}; named landmarks are "
                f"{', '.join(GRIP_LANDMARK_NAMES)}"
            )
            raise ValueError(msg) from None
        return tuple(component * self.hand_length_m for component in offset)  # type: ignore[return-value]

    def seating_line(self, name: str) -> SeatingLine:
        """One named seating line, resolved through its two named landmarks."""
        try:
            start_name, end_name = SEATING_LINES[name]
        except KeyError:
            msg = (
                f"unknown grip seating line {name!r}; named lines are "
                f"{', '.join(SEATING_LINE_NAMES)}"
            )
            raise ValueError(msg) from None
        return SeatingLine(
            name=name,
            start_name=start_name,
            end_name=end_name,
            start_m=self.point_m(start_name),
            end_m=self.point_m(end_name),
        )


def grip_landmarks(
    stature_m: float, *, hand_length_m: float | None = None, sex: str = "unspecified"
) -> GripLandmarks:
    """Landmark set for one subject, scaled from stature through hand length.

    Args:
        stature_m: Subject stature in metres, inside :data:`STATURE_RANGE_M`.
        hand_length_m: Override of the stature-derived hand length, validated by
            :mod:`hand_size` so a scan cannot leave the anatomical band.
        sex: ``"M"``, ``"F"`` or ``"unspecified"`` for the pooled ANSUR ratio.
    """
    stature = _require_stature(stature_m)
    length = (
        hand_size.resolve_hand_length_m(stature, sex)
        if hand_length_m is None
        else hand_size.validate_hand_length_m(hand_length_m)
    )
    return GripLandmarks(stature_m=stature, hand_length_m=length)


def stature_from_hand_length(hand_length_m: float, sex: str = "unspecified") -> float:
    """Stature that :mod:`hand_size` would have derived this hand length from.

    Lets an authored ``GripSpec`` — which stores a hand size, not a stature —
    resolve the same landmark set without carrying a second, possibly disagreeing
    scale.
    """
    length = hand_size.validate_hand_length_m(hand_length_m)
    return length / hand_size.hand_length_stature_fraction(sex)


@dataclass(frozen=True)
class AddressHeadLandmarks:
    """Chin and right-eye placement at address, scaled from stature."""

    stature_m: float
    chin_m: tuple[float, float, float]
    right_eye_m: tuple[float, float, float]


def address_head_landmarks(stature_m: float) -> AddressHeadLandmarks:
    """Head references for one subject, in the address frame named in the docstring."""
    stature = _require_stature(stature_m)
    scaled = lambda offset: (  # noqa: E731 - three fixed components, no loop needed
        offset[0] * stature,
        offset[1] * stature,
        offset[2] * stature,
    )
    return AddressHeadLandmarks(
        stature_m=stature,
        chin_m=scaled(CHIN_OVER_STATURE),
        right_eye_m=scaled(RIGHT_EYE_OVER_STATURE),
    )


def v_ray_azimuth_deg(
    head: AddressHeadLandmarks,
    *,
    shaft_axis: npt.ArrayLike = SHAFT_AXIS_UNIT,
    roll_deg: float = 0.0,
) -> float:
    """Signed V-ray azimuth at address, measured against the chin and right eye.

    The direction the thumb-index V points is built in the plane normal to the
    shaft and swept by the signed shaft roll. The reading is its signed angle from
    the grip-to-chin bearing, taken about whichever shaft sense places the
    grip-to-right-eye bearing on the positive side: zero is the chin, positive
    sweeps toward the right eye. Only direction ratios enter, so one preset reads
    the same azimuth at any stature.
    """
    axis = _unit(shaft_axis)
    chin = _bearing(head.chin_m, axis)
    eye = _bearing(head.right_eye_m, axis)
    theta = math.radians(V_RAY_BASE_DEG + roll_deg)
    up = _bearing((0.0, 0.0, 1.0), axis)
    direction = math.cos(theta) * up + math.sin(theta) * np.cross(axis, up)
    if _plane_angle_deg(chin, eye, axis) < 0.0:
        axis = -axis
    return _plane_angle_deg(chin, direction, axis)
