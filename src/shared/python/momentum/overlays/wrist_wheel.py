"""Wrist steering wheel and combined two-hand moment arc (#18495)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ._vectors import UP, FloatArray, point, reject, ring, unit


def _rotation(value: ArrayLike) -> FloatArray:
    matrix = np.asarray(value, dtype=float)
    if (
        matrix.shape != (3, 3)
        or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6)
        or np.linalg.det(matrix) < 0
    ):
        raise ValueError("wrist_rotation must be a 3x3 rotation matrix")
    return matrix


def _perpendicular(axis: FloatArray) -> FloatArray:
    seed = UP if abs(float(axis @ UP)) < 0.9 else np.array([1.0, 0.0, 0.0])
    return reject(seed, axis, "reference direction")


@dataclass(frozen=True)
class WheelPose:
    """Wheel geometry and angles for one frame."""

    center: FloatArray
    axis: FloatArray
    rim: FloatArray  # closed loop without the repeated first point
    spokes: FloatArray  # (3, 2, 3); spoke 0 is the top-of-wheel marker
    steer_deg: float  # twist about the wheel axis since address, (-180, 180]
    tilt_deg: float  # swing of the wheel axis away from its address direction


@dataclass(frozen=True)
class SteeringWheel:
    """Wheel rigidly fixed to the wrist frame, stored in wrist coordinates."""

    offset: FloatArray
    axis: FloatArray
    spoke: FloatArray
    address_rotation: FloatArray
    radius: float

    @classmethod
    def at_address(
        cls,
        *,
        wrist_mid: ArrayLike,
        wrist_rotation: ArrayLike,
        grip_center: ArrayLike,
        shaft_axis: ArrayLike,
        radius: float = 0.18,
    ) -> SteeringWheel:
        """Centre the wheel on the grip, normal to the shaft, at address."""
        if not radius > 0:
            raise ValueError("radius must be positive")
        rotation = _rotation(wrist_rotation)
        axis = unit(shaft_axis, "shaft_axis")
        offset = point(grip_center, "grip_center") - point(wrist_mid, "wrist_mid")
        return cls(
            rotation.T @ offset,
            rotation.T @ axis,
            rotation.T @ _perpendicular(axis),
            rotation,
            float(radius),
        )

    def pose(
        self, wrist_mid: ArrayLike, wrist_rotation: ArrayLike, samples: int = 72
    ) -> WheelPose:
        """Wheel for a frame.  ``steer_deg`` is the swing-twist twist angle."""
        if samples < 8:
            raise ValueError("samples must be at least 8")
        rotation = _rotation(wrist_rotation)
        center = point(wrist_mid, "wrist_mid") + rotation @ self.offset
        axis, top = rotation @ self.axis, rotation @ self.spoke
        side = np.cross(axis, top)
        angles = np.linspace(0.0, 2.0 * np.pi, samples, endpoint=False)
        first = np.asarray(self.radius * top, dtype=np.float64)
        second = np.asarray(self.radius * side, dtype=np.float64)
        rim = ring(center, first, second, angles)
        thirds = np.linspace(0.0, 2.0 * np.pi, 3, endpoint=False)
        ends = ring(center, first, second, thirds)
        spokes = np.stack([np.broadcast_to(center, (3, 3)), ends], axis=1)
        steer, tilt = self._angles(rotation)
        return WheelPose(center, axis, rim, spokes, steer, tilt)

    def _angles(self, rotation: FloatArray) -> tuple[float, float]:
        relative = rotation @ self.address_rotation.T
        axis = self.address_rotation @ self.axis
        first = self.address_rotation @ self.spoke
        second = np.cross(axis, first)
        cosine = float(np.clip(axis @ relative @ axis, -1.0, 1.0))
        # Quaternion twist: invariant to the swing part of the rotation.
        sine = second @ relative @ first - first @ relative @ second
        trace = first @ relative @ first + second @ relative @ second
        twist = np.degrees(np.arctan2(sine, trace))
        return float(twist), float(np.degrees(np.arccos(cosine)))


@dataclass(frozen=True)
class MomentArc:
    """Arrowed arc about mid-hands; the last point carries the arrow head."""

    points: FloatArray
    label: str


def moment_arc(
    mid_hands: ArrayLike,
    moment: ArrayLike | None,
    *,
    reference: float,
    radius: float = 0.24,
) -> MomentArc | None:
    """Right-hand-rule arc for the combined two-hand moment (N·m).

    The two hands form a closed loop, so no per-hand split is drawn.  Sweep is
    proportional to ``|moment| / reference`` (capped at 300 degrees).  Returns
    ``None`` when the moment is unavailable or zero.
    """
    if not reference > 0 or not radius > 0:
        raise ValueError("reference and radius must be positive")
    if moment is None:
        return None
    vector = point(moment, "moment")
    size = float(np.linalg.norm(vector))
    if size < 1e-9:
        return None
    axis = vector / size
    first = _perpendicular(axis)
    sweep = np.radians(300.0) * min(size / reference, 1.0)
    points = ring(
        point(mid_hands, "mid_hands"),
        radius * first,
        radius * np.cross(axis, first),
        np.linspace(0.0, sweep, 32),
    )
    return MomentArc(points, f"both hands combined: {size:.0f} N·m")
