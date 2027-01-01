"""Lead-hand diagonal seat and staged curl plan (#16112, HRG-GB PR-2).

PR-1 (#16113) named the anatomy; this is the first consumer that *seats* the lead hand: the
grip lies along the hypothenar heel pad -> index proximal crease diagonal, so the hand's roll
about the shaft is read off those landmarks instead of the hard-coded 40 deg palm tilt
:class:`HandGripSpec` still carries for legacy mesh compatibility.
:meth:`LeadDiagonalSeat.deviation_deg` reports that gap and applies nothing, which keeps
PR-4's hashed re-seating gate intact.

``GripSpec.curl_order`` is free-form and every builder used to read it its own way, so a plan
placing the thumb before the finger curl built silently. :func:`lead_curl_stages` is now the
single reader and refuses it. Engine-free; the lead effort bias waits for PR-5's pads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np

from src.shared.python.contracts import ensure, require
from src.shared.python.grip_spec.defaults import (
    LEAD_CURL_STAGES,
    LEAD_FINGERS_STAGE,
    LEAD_PALM_WRAP_STAGE,
    LEAD_SEAT_STAGE,
    LEAD_THUMB_STAGE,
)
from src.shared.python.grip_spec.landmarks import LEAD_PALM_DIAGONAL, GripLandmarks
from src.shared.python.grip_spec.types import GripSpec
from src.shared.python.grip_spec.vectors import unit_vector
from src.shared.python.model_appearance.grip_hand_mesh import FINGER_NAMES

#: Channel of each authored lead stage; trail tokens belong to their own builder. A bare
#: finger name is the legacy spelling of one fingers-channel stage, as builders read it.
LEAD_STAGE_CHANNELS: Final[dict[str, str]] = {
    LEAD_SEAT_STAGE: "seat",
    LEAD_FINGERS_STAGE: "fingers",
    LEAD_PALM_WRAP_STAGE: "palm",
    LEAD_THUMB_STAGE: "thumb",
}
FINGERS_CHANNEL: Final[str] = LEAD_STAGE_CHANNELS[LEAD_FINGERS_STAGE]
THUMB_CHANNEL: Final[str] = LEAD_STAGE_CHANNELS[LEAD_THUMB_STAGE]
LEAD_FINGER_TOKENS: Final[tuple[str, ...]] = FINGER_NAMES

#: ``HandGripSpec.club_cross_angle_deg`` is authored on this band.
CROSS_ANGLE_RANGE_DEG: Final[tuple[float, float]] = (0.0, 90.0)


def _require_spec(spec: object) -> GripSpec:
    """DbC: *spec* is a :class:`GripSpec`; a hand-built tuple of tokens is not one."""
    if not isinstance(spec, GripSpec):
        msg = f"spec must be a GripSpec, got {type(spec).__name__}"
        raise TypeError(msg)
    return spec


def _mirror(
    point: tuple[float, float, float], *, left: bool
) -> tuple[float, float, float]:
    """Reflect one palm-frame offset in the radial axis for a left-handed subject."""
    return (-point[0] if left else point[0], point[1], point[2])


@dataclass(frozen=True)
class LeadCurlStage:
    """One lead-hand stage of an authored build plan."""

    name: str
    channel: str
    ordinal: int


@dataclass(frozen=True)
class LeadDiagonalSeat:
    """The lead hand's seat on the named palm diagonal, palm frame, metres.

    Invariant: both end landmarks sit on the unit :attr:`axis_m`, so the seat is one line
    and not two offsets that drift apart as the subject scales.
    """

    hand_length_m: float
    heel_pad_m: tuple[float, float, float]
    index_crease_m: tuple[float, float, float]
    axis_m: tuple[float, float, float]
    azimuth_deg: float
    span_m: float

    def __post_init__(self) -> None:
        axis = unit_vector(self.axis_m, "axis_m")
        object.__setattr__(
            self, "axis_m", (float(axis[0]), float(axis[1]), float(axis[2]))
        )
        offset = np.asarray(self.index_crease_m, float) - np.asarray(
            self.heel_pad_m, float
        )
        span = float(np.linalg.norm(offset))
        require(span > 1e-9, "the palm diagonal collapses to a point")
        off_axis = float(np.linalg.norm(np.cross(offset, axis)))
        ensure(off_axis <= 1e-9 * span, "seat landmarks leave the seat axis", off_axis)
        ensure(
            math.isclose(span, self.span_m, abs_tol=1e-12),
            "seat span must be the landmark separation",
            span,
        )

    def deviation_deg(self, authored_cross_angle_deg: float) -> float:
        """Signed roll still needed to move an authored palm tilt onto the anatomy.

        Positive means the authored hand is turned too far toward the pinky side.
        """
        if isinstance(authored_cross_angle_deg, bool) or not isinstance(
            authored_cross_angle_deg, (int, float)
        ):
            msg = f"cross angle must be a real number, got {authored_cross_angle_deg!r}"
            raise TypeError(msg)
        value = float(authored_cross_angle_deg)
        low, high = CROSS_ANGLE_RANGE_DEG
        require(
            math.isfinite(value) and low <= value <= high,
            f"cross angle {value} deg outside the authored band [{low}, {high}]",
        )
        return self.azimuth_deg - value


def lead_diagonal_seat(spec: GripSpec) -> LeadDiagonalSeat:
    """Resolve the lead hand's seat from the named landmarks of one subject.

    Only hand scale and handedness are read, and the seat is derived rather than stored,
    so :attr:`GripSpec.spec_sha256` stays frozen.
    """
    spec = _require_spec(spec)
    landmarks: GripLandmarks = spec.grip_landmarks()
    line = landmarks.seating_line(LEAD_PALM_DIAGONAL)
    left = spec.handedness == "left"
    direction = line.direction()
    axis = (float(direction[0]), float(direction[1]), float(direction[2]))
    return LeadDiagonalSeat(
        hand_length_m=landmarks.hand_length_m,
        heel_pad_m=_mirror(line.start_m, left=left),
        index_crease_m=_mirror(line.end_m, left=left),
        axis_m=_mirror(axis, left=left),
        azimuth_deg=-line.azimuth_deg() if left else line.azimuth_deg(),
        span_m=line.length_m(),
    )


def lead_curl_stages(spec: GripSpec) -> tuple[LeadCurlStage, ...]:
    """Read the lead-hand subset of ``spec.curl_order`` as an ordered plan.

    Trail and unknown tokens are left to their own builders, exactly as the shipped
    finger-order resolver treats them. Two authored errors are refused rather than repaired,
    so no build receipt can disagree with its spec: a stage named twice, and a thumb placed
    before the last finger curl -- the fingers must wrap the grip first (#16112).
    """
    spec = _require_spec(spec)
    stages: list[LeadCurlStage] = []
    seen: set[str] = set()
    for token in spec.curl_order:
        name = str(token)
        channel = LEAD_STAGE_CHANNELS.get(name)
        if channel is None and name in LEAD_FINGER_TOKENS:
            channel = FINGERS_CHANNEL
        if channel is None:
            continue
        if name in seen:
            msg = f"lead curl stage {name!r} is authored twice in curl_order"
            raise ValueError(msg)
        seen.add(name)
        stages.append(LeadCurlStage(name=name, channel=channel, ordinal=len(stages)))
    thumb = [s.ordinal for s in stages if s.channel == THUMB_CHANNEL]
    if thumb:
        fingers = [s.ordinal for s in stages if s.channel == FINGERS_CHANNEL]
        if not fingers or max(fingers) > min(thumb):
            msg = (
                f"lead curl stage {LEAD_THUMB_STAGE!r} is authored before "
                f"{LEAD_FINGERS_STAGE!r}: the fingers curl before thumb placement"
            )
            raise ValueError(msg)
    return tuple(stages)


def lead_finger_order(spec: GripSpec) -> tuple[str, ...]:
    """The lead fingers in the order the authored plan curls them.

    Falls back to index -> pinky when the plan names the aggregate
    ``lead_fingers_index_to_pinky`` stage, which is what every shipped preset does.
    """
    spec = _require_spec(spec)
    named = tuple(
        s.name for s in lead_curl_stages(spec) if s.name in LEAD_FINGER_TOKENS
    )
    return named or LEAD_FINGER_TOKENS


__all__ = [
    "LEAD_CURL_STAGES",
    "LEAD_FINGER_TOKENS",
    "LEAD_STAGE_CHANNELS",
    "LeadCurlStage",
    "LeadDiagonalSeat",
    "lead_curl_stages",
    "lead_diagonal_seat",
    "lead_finger_order",
]
