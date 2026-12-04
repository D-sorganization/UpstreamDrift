"""Generic overlap presets with a real signed shaft-roll dimension (#16113).

The published address presets moved the knuckle contact azimuth only, so the lead
and trail palms kept identical rotations and weak / neutral / strong were not
separable as grip strength; the trail hand also had no anatomical seating line.
These three presets are named for the geometry — never for a person or a private
capture — and vary signed rotation about the shaft axis and nothing else, which is
the dimension grip strength actually lives in (:mod:`grip_spec.shaft_roll`, #14748).
The wrist-set channel stays bounded and independent, so a preset cannot move
residual roll into gamma (#13757).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType

from src.shared.python import hand_size
from src.shared.python.contracts import require
from src.shared.python.core.handedness import DEFAULT_HANDEDNESS, Handedness
from src.shared.python.grip_spec.landmarks import (
    address_head_landmarks,
    stature_from_hand_length,
    v_ray_azimuth_deg,
)
from src.shared.python.grip_spec.shaft_roll import SHAFT_ROLL_RANGE_DEG
from src.shared.python.grip_spec.types import GripSpec, HandSize
from src.shared.python.grip_spec.wrist_set import (
    DEFAULT_WRIST_SET_PRIOR,
    SHAFT_AXIS_UNIT,
    WristSetPrior,
    measure_wrist_set_deg,
    resolve_wrist_set_deg,
    rotation_about_axis,
)

#: Signed rotation about the shaft axis per generic overlap preset, degrees.
#: Monotonic by construction: weak turns the hands away from the target, strong
#: turns them toward it. Neutral is exactly zero, so it stays the legacy baseline.
OVERLAP_SHAFT_ROLL_DEG: Mapping[str, float] = MappingProxyType(
    {"weak_overlap": -12.0, "neutral_overlap": 0.0, "strong_overlap": 12.0}
)

#: The only overlap families authored here. Named-person presets and private
#: capture paths stay out of the shared foundation.
OVERLAP_PRESET_NAMES: tuple[str, ...] = tuple(OVERLAP_SHAFT_ROLL_DEG)


def require_overlap_preset(name: str) -> str:
    """DbC: *name* is one of the generic presets; refuse anything else."""
    if isinstance(name, bool) or not isinstance(name, str):
        msg = f"overlap preset name must be a string, got {name!r}"
        raise TypeError(msg)
    if name not in OVERLAP_SHAFT_ROLL_DEG:
        msg = (
            f"unknown overlap preset {name!r}; the generic presets are "
            f"{', '.join(OVERLAP_PRESET_NAMES)}"
        )
        raise ValueError(msg)
    return name


def hand_size_for_stature(stature_m: float) -> HandSize:
    """``HandSize`` for one stature, using the governed ANSUR ratios (#13757)."""
    length = hand_size.resolve_hand_length_m(stature_m)
    return HandSize(length_m=length, breadth_m=hand_size.resolve_hand_breadth_m(length))


def overlap_preset(
    name: str,
    *,
    stature_m: float | None = None,
    handedness: Handedness = DEFAULT_HANDEDNESS,
) -> GripSpec:
    """Build one generic overlap preset, optionally re-scaled to a subject stature.

    Args:
        name: One of :data:`OVERLAP_PRESET_NAMES`.
        stature_m: Subject stature in metres. When given, the hand scale follows it;
            the authored angles do not, so strength stays comparable across subjects.
        handedness: ``"right"`` or ``"left"``.
    """
    require_overlap_preset(name)
    roll_deg = OVERLAP_SHAFT_ROLL_DEG[name]
    low, high = SHAFT_ROLL_RANGE_DEG
    require(low <= roll_deg <= high, f"preset roll {roll_deg} outside shaft roll range")
    base = GripSpec.neutral(handedness=handedness)
    scale = base.hand_size
    if stature_m is not None:
        # Validated through the head scaffold, which owns the stature band.
        scale = hand_size_for_stature(address_head_landmarks(stature_m).stature_m)
    return replace(
        base,
        hand_size=scale,
        lead=replace(base.lead, shaft_roll_deg=roll_deg),
        trail=replace(base.trail, shaft_roll_deg=roll_deg),
    )


def preset_wrist_set_deg(
    spec: GripSpec, *, prior: WristSetPrior = DEFAULT_WRIST_SET_PRIOR
) -> float:
    """Bounded wrist set carried by the difference between the two authored hands.

    The reading is taken off the shaft *tilt* of the relative rotation, so a shared
    shaft roll — the whole strength ladder — cancels to zero. A non-zero value is
    therefore genuine wrist set, ready for PR-4 (#16116) to wire into the joint
    chain; nothing here can hide roll inside gamma.
    """
    require(
        isinstance(spec, GripSpec),
        f"spec must be a GripSpec, got {type(spec).__name__}",
    )
    lead = rotation_about_axis(SHAFT_AXIS_UNIT, spec.lead.shaft_roll_deg)
    trail = rotation_about_axis(SHAFT_AXIS_UNIT, spec.trail.shaft_roll_deg)
    return resolve_wrist_set_deg(measure_wrist_set_deg(lead.T @ trail), prior=prior)


def address_v_ray_deg(
    name: str,
    *,
    stature_m: float | None = None,
    shaft_axis: tuple[float, float, float] = SHAFT_AXIS_UNIT,
) -> float:
    """V-ray azimuth at address for one preset, against the chin and right eye."""
    require_overlap_preset(name)
    length = (
        hand_size.DEFAULT_HAND_LENGTH_M
        if stature_m is None
        else hand_size.resolve_hand_length_m(
            address_head_landmarks(stature_m).stature_m
        )
    )
    head = address_head_landmarks(
        stature_m if stature_m is not None else stature_from_hand_length(length)
    )
    return v_ray_azimuth_deg(
        head, shaft_axis=shaft_axis, roll_deg=OVERLAP_SHAFT_ROLL_DEG[name]
    )


__all__ = [
    "OVERLAP_PRESET_NAMES",
    "OVERLAP_SHAFT_ROLL_DEG",
    "address_v_ray_deg",
    "hand_size_for_stature",
    "overlap_preset",
    "preset_wrist_set_deg",
    "require_overlap_preset",
]
