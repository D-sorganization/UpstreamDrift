"""Pose, payload and the series shared by every rendered frame."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..core import MomentumVisuals, synthetic_fixture
from ..geometry import style
from ..overlays import (
    SegmentVisibility,
    SteeringWheel,
    WheelPose,
    shoulder_series,
)
from .pose import PoseTrack, group_of
from .stage import Camera, Limb, Point

_RADII = {"legs": 0.055, "hips": 0.085, "torso": 0.08, "arms": 0.04, "club": 0.012}
# joint -> (segment suffix, which end); prefixes are l_ / r_
_JOINTS = {
    "knees": ("thigh", 1),
    "hips": ("thigh", 0),
    "shoulders": ("upper_arm", 0),
    "elbows": ("upper_arm", 1),
    "wrists": ("forearm", 1),
}
_LOWER = ("legs", "hips")


STEER_LIMIT_TILT_DEG = 150.0


def _defined_steer(poses: Sequence[WheelPose]) -> NDArray[np.float64]:
    """Steer angle, ``nan`` where the axis has swung too far for a stable twist."""
    return np.array(
        [p.steer_deg if p.tilt_deg < STEER_LIMIT_TILT_DEG else np.nan for p in poses]
    )


def _point(value: NDArray[np.float64]) -> Point:
    x, y, z = (float(v) for v in value)
    return (x, y, z)


def hex_colour(group: str) -> str:
    """Lane B's group colour as ``#rrggbb``."""
    rgb = style.group_color(group)
    return "#" + "".join(f"{round(255 * c):02x}" for c in rgb)


def _camera(joints: Mapping[str, NDArray[np.float64]], address: int) -> Camera:
    """Frame the golfer face-on from the address posture (no hand framing)."""
    hips = (joints["left_hips"][address] + joints["right_hips"][address]) / 2
    hands = (joints["left_wrists"][address] + joints["right_wrists"][address]) / 2
    ahead = (hands - hips) * (1.0, 1.0, 0.0)
    norm = float(np.linalg.norm(ahead))
    ahead = ahead / norm if norm > 1e-6 else np.array([1.0, 0.0, 0.0])
    side = np.cross((0.0, 0.0, 1.0), ahead)
    direction = ahead - 0.35 * side + np.array([0.0, 0.0, 0.32])
    focus = (float(hips[0]), float(hips[1]), 0.95)
    x, y, z = (float(v) for v in direction)
    return Camera(focus, (x, y, z))


@dataclass(frozen=True)
class Context:
    """Everything a view needs; built once per capture run."""

    pose: PoseTrack
    payload: MomentumVisuals
    joints: Mapping[str, NDArray[np.float64]]  # "left_knees" -> (rows, 3)
    turn_deg: NDArray[np.float64]
    tilt_deg: NDArray[np.float64]
    rotations: NDArray[np.float64]  # wrist frame per row
    wheel: SteeringWheel
    steer_deg: NDArray[np.float64]
    axis_tilt_deg: NDArray[np.float64]
    camera: Camera
    address: int = 0  # pose row where the angles and camera are zeroed

    @classmethod
    def build(
        cls,
        pose: PoseTrack,
        payload: MomentumVisuals | None = None,
        address: int = 0,
    ) -> Context:
        """Derive joint, shoulder and wrist series.

        ``payload`` defaults to the analytic fixture and must have one frame per
        pose row. Turn, steer, axis tilt and camera are zeroed at row ``address``.
        """
        rows = len(pose.time_s)
        momentum = payload or synthetic_fixture(rows)
        if len(momentum.frames) != rows:
            raise ValueError("payload must have one frame per pose row")
        if not 0 <= address < rows:
            raise ValueError(f"address row {address!r} is outside {rows} pose rows")
        joints = {
            f"{side}_{joint}": pose.segments[f"{side[0]}_{segment}"][:, end]
            for side in ("left", "right")
            for joint, (segment, end) in _JOINTS.items()
        }
        shoulders = shoulder_series(
            joints["left_shoulders"], joints["right_shoulders"], address
        )
        lead, trail = joints["left_wrists"], joints["right_wrists"]
        rotations = pose.grip_rotation
        if rotations is None:
            raise ValueError("pose archive has no grip rotation (grip_R)")
        mid = (lead + trail) / 2
        shaft = next(name for name in pose.segments if group_of(name) == "club")
        grip, tip = pose.ends(shaft, address)
        wheel = SteeringWheel.at_address(
            wrist_mid=mid[address],
            wrist_rotation=rotations[address],
            grip_center=grip,
            shaft_axis=tip - grip,
        )
        poses = [wheel.pose(m, r) for m, r in zip(mid, rotations, strict=True)]
        return cls(
            pose,
            momentum,
            joints,
            shoulders.turn_deg,
            shoulders.tilt_deg,
            rotations,
            wheel,
            _defined_steer(poses),
            np.array([p.tilt_deg for p in poses]),
            _camera(joints, address),
            address,
        )

    @property
    def synthetic(self) -> bool:
        """True when the payload or the pose is synthetic."""
        return self.payload.synthetic or self.pose.synthetic

    @property
    def view_direction(self) -> Point:
        """View direction of this swing's camera."""
        return self.camera.direction

    @property
    def groups(self) -> tuple[str, ...]:
        """Group names of the loaded preset, bottom to top."""
        return tuple(self.payload.frames[0].groups)

    def payload_group(self, segment: str) -> str:
        """Preset group that a drawn segment belongs to."""
        body = segment.split("#")[0]
        default = group_of(body)
        groups = self.payload.frames[0].groups
        for name, group in groups.items():
            if body in group.members:
                return name
        if default in groups:
            return default
        return "lower" if default in _LOWER else "upper"

    def limbs(
        self,
        row: int,
        visibility: SegmentVisibility | None = None,
        opacity: float = 1.0,
    ) -> tuple[Limb, ...]:
        """Golfer limbs at ``row``, coloured by preset group."""
        shown = visibility or SegmentVisibility()
        limbs = []
        for name in self.pose.segments:
            group = self.payload_group(name)
            start, end = self.pose.ends(name, row)
            limbs.append(
                Limb(
                    name,
                    _point(start),
                    _point(end),
                    _RADII[group_of(name)],
                    hex_colour(group),
                    opacity * shown.alpha(group_of(name)),
                )
            )
        return tuple(limbs)
