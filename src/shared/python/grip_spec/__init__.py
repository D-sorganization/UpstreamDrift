"""HRG-GB1 versioned grip authoring spec (issue #15123).

Frames and thumb azimuth sign convention
-----------------------------------------
Thumb azimuth is measured from the top of the grip. Positive is toward the
target side for the trail hand and away from the target for the lead hand,
mirrored for left-handed golfers via :meth:`GripSpec.resolved_thumb_azimuth_deg`.

Shaft roll (HRG-GB1b, #15138) rotates each hand's attachment about the shaft
(butt→head) via :func:`apply_shaft_roll`; per-hand ``HandGripSpec.shaft_roll_deg``
mirrors for left-handers through :func:`grip_spec.shaft_roll.resolved_shaft_roll_deg`.

Force and contact parameters are never literals on :class:`GripSpec`; they are
resolved through :class:`GripForceProvider` and :class:`ContactParameterProvider`
registries (default ``unspecified`` reproduces today's unlimited limits and pad
layout preload).

The lead hand is assembled from named anatomy (HRG-GB PR-2, #16112):
:func:`lead_diagonal_seat` seats it on the heel-pad to index-crease diagonal and
:func:`lead_curl_stages` alone reads the lead ``curl_order`` stages.

This package is engine-free. Legacy consumers continue to use
:class:`~src.shared.python.model_appearance.grip_pose.GripPose`; call
:meth:`GripSpec.to_grip_pose` for the compatibility projection.
"""

from src.shared.python.grip_spec.landmarks import (
    GripLandmarks,
    SeatingLine,
    grip_landmarks,
)
from src.shared.python.grip_spec.lead_curl import (
    LEAD_CURL_STAGES,
    LeadCurlStage,
    LeadDiagonalSeat,
    lead_curl_stages,
    lead_diagonal_seat,
    lead_finger_order,
)
from src.shared.python.grip_spec.overlap import overlap_preset
from src.shared.python.grip_spec.providers import (
    ContactParameterProvider,
    GripForceProvider,
    register_contact_parameter_provider,
    register_grip_force_provider,
    resolve_contact_parameters,
    resolve_grip_force_limits,
)
from src.shared.python.grip_spec.shaft_roll import apply_shaft_roll
from src.shared.python.grip_spec.types import GripSpec, HandGripSpec, HandSize
from src.shared.python.grip_spec.wrist_set import (
    DEFAULT_WRIST_SET_PRIOR,
    WristSetPrior,
    measure_wrist_set_deg,
    resolve_wrist_set_deg,
)

__all__ = [
    "apply_shaft_roll",
    "ContactParameterProvider",
    "DEFAULT_WRIST_SET_PRIOR",
    "GripLandmarks",
    "GripForceProvider",
    "GripSpec",
    "HandGripSpec",
    "HandSize",
    "LEAD_CURL_STAGES",
    "lead_curl_stages",
    "LeadCurlStage",
    "lead_diagonal_seat",
    "lead_finger_order",
    "LeadDiagonalSeat",
    "SeatingLine",
    "WristSetPrior",
    "grip_landmarks",
    "measure_wrist_set_deg",
    "overlap_preset",
    "register_contact_parameter_provider",
    "register_grip_force_provider",
    "resolve_contact_parameters",
    "resolve_grip_force_limits",
    "resolve_wrist_set_deg",
]
