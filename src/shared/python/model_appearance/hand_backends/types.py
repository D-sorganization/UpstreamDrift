"""Shared types for grip hand visual backends (ADR-0057 A2)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from src.shared.python.model_appearance.geometry import Mesh
from src.shared.python.model_appearance.hand_backends.joint_angles import (
    HandJointAngles,
    HandSide,
)
from src.shared.python.model_appearance.hand_backends.tapered_grip import (
    TaperedGripProfile,
    hand_frame_anchor,
)

if TYPE_CHECKING:
    from src.shared.python.model_appearance.hand_backends.skinning import (
        SkinnedHandAsset,
    )

HAND_SIDES: tuple[HandSide, ...] = ("lead", "trail")


@dataclass(frozen=True)
class HandVisualResult:
    """One visual hand mesh in the hand-grip frame.

    ``mesh``, ``skin_rgb`` and ``grip_radius_m`` are what every renderer
    needs. The optional fields let a caller audit the pose; ``contact_gaps_m``
    are visual gaps only, since contact stays on the capsule pads.
    ``frame_focus`` marks the vertices a renderer frames its camera on;
    ``None`` means all of them. Skinned backends also report what produced
    every vertex: ``rest_asset``, ``bone_transforms`` and the rigid
    ``frame_from_rest``. ``grip_taper`` is the change of the grip's radius
    per metre of ``z`` (a golf grip narrows toward the head);
    ``grip_radius_m`` is the radius at ``z = 0``. A hand solved against the
    butt-capped grip (#15185) also carries that profile and the station
    ``grip_below_butt_m`` it was anchored at, in the result's own frame, so a
    measure can see the same surface the solver solved; without them the grip
    is the taper cylinder alone.
    """

    backend: str
    side: HandSide
    mesh: Mesh
    skin_rgb: tuple[float, float, float]
    grip_radius_m: float
    vertex_normals: NDArray[np.float64] | None = None
    joint_angles: HandJointAngles | None = None
    contact_gaps_m: dict[str, float] = field(default_factory=dict)
    frame_focus: NDArray[np.bool_] | None = None
    grip_taper: float = 0.0
    bone_transforms: NDArray[np.float64] | None = None
    frame_from_rest: NDArray[np.float64] | None = None
    rest_asset: SkinnedHandAsset | None = None
    grip_profile: TaperedGripProfile | None = None
    grip_below_butt_m: float | None = None

    def __post_init__(self) -> None:
        if self.side not in HAND_SIDES:
            raise ValueError(f"side must be one of {HAND_SIDES}, got {self.side!r}")
        if len(self.skin_rgb) != 3 or not all(
            math.isfinite(c) and 0.0 <= c <= 1.0 for c in self.skin_rgb
        ):
            raise ValueError(
                f"skin_rgb must be three numbers in [0, 1], got {self.skin_rgb!r}"
            )
        if not (math.isfinite(self.grip_radius_m) and self.grip_radius_m > 0.0):
            raise ValueError("grip_radius_m must be positive and finite")
        if (self.grip_profile is None) != (self.grip_below_butt_m is None):
            raise ValueError(
                "grip_profile and grip_below_butt_m must be given together"
            )
        if self.grip_profile is not None:
            if not isinstance(self.grip_profile, TaperedGripProfile):
                raise TypeError("grip_profile must be a TaperedGripProfile or None")
            below = self.grip_below_butt_m
            if isinstance(below, bool) or not isinstance(below, (int, float)):
                raise TypeError("grip_below_butt_m must be a number")
            # Fail closed here rather than at first measure: this is exactly
            # the precondition :func:`tapered_grip_obstacle` needs to anchor
            # the profile in this result's frame.
            hand_frame_anchor(self.grip_profile, self.grip_radius_m, float(below))


__all__ = ["HAND_SIDES", "HandJointAngles", "HandSide", "HandVisualResult"]
