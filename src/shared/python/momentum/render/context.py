"""Pose, payload and the series shared by every rendered frame."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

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
from .layout import MAIN_WIDTH, VIEW_SIZE
from .pose import PoseTrack, group_of
from .stage import Camera, Limb, Point, fit_camera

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


def defined_steer(
    steer_deg: NDArray[np.float64], tilt_deg: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Continuous steer angle, ``nan`` where the twist is undefined.

    The twist is unstable once the axis has swung past the tilt limit. Each
    defined run is unwrapped and placed on the turn nearest the previous run,
    so the trace never jumps by a multiple of 360 degrees.
    """
    steer = np.asarray(steer_deg, dtype=float)
    result = np.full(steer.shape, np.nan)
    rows = np.flatnonzero(np.asarray(tilt_deg) < STEER_LIMIT_TILT_DEG)
    if not rows.size:
        return result
    previous = None
    for run in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
        values = np.unwrap(steer[run], period=360.0)
        if previous is not None:
            values -= 360.0 * np.round((values[0] - previous) / 360.0)
        result[run] = values
        previous = values[-1]
    return result


def _point(value: NDArray[np.float64]) -> Point:
    x, y, z = (float(v) for v in value)
    return (x, y, z)


def hex_colour(group: str) -> str:
    """Lane B's group colour as ``#rrggbb``."""
    rgb = style.group_color(group)
    return "#" + "".join(f"{round(255 * c):02x}" for c in rgb)


def _framing_points(pose: PoseTrack) -> NDArray[np.float64]:
    """Body over the whole swing, plus the club at address and the named events."""
    rows = sorted({0, *pose.events.values()})
    points = [
        track[rows] if group_of(name) == "club" else track
        for name, track in pose.segments.items()
    ]
    return np.concatenate([p.reshape(-1, 3) for p in points])


def _direction(joints: Mapping[str, NDArray[np.float64]]) -> Point:
    """Look at the golfer face-on from the address posture (no hand framing)."""
    hips = (joints["left_hips"][0] + joints["right_hips"][0]) / 2
    hands = (joints["left_wrists"][0] + joints["right_wrists"][0]) / 2
    ahead = (hands - hips) * (1.0, 1.0, 0.0)
    norm = float(np.linalg.norm(ahead))
    ahead = ahead / norm if norm > 1e-6 else np.array([1.0, 0.0, 0.0])
    side = np.cross((0.0, 0.0, 1.0), ahead)
    direction = ahead - 0.35 * side + np.array([0.0, 0.0, 0.32])
    return _point(direction)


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
    framing: NDArray[np.float64]  # points every golfer view must contain
    event_framing: bool = True  # stills frame their own pose; clips must not
    fixed_half_height_m: float | None = None  # one scale across views
    view_label: str = ""  # camera name shown beside the reference mode

    @classmethod
    def build(cls, pose: PoseTrack, payload: MomentumVisuals | None = None) -> Context:
        """Derive joint, shoulder and wrist series.

        ``payload`` defaults to the analytic fixture and must have one frame per
        pose row.
        """
        rows = len(pose.time_s)
        momentum = payload or synthetic_fixture(rows)
        if len(momentum.frames) != rows:
            raise ValueError("payload must have one frame per pose row")
        joints = {
            f"{side}_{joint}": pose.segments[f"{side[0]}_{segment}"][:, end]
            for side in ("left", "right")
            for joint, (segment, end) in _JOINTS.items()
        }
        shoulders = shoulder_series(joints["left_shoulders"], joints["right_shoulders"])
        lead, trail = joints["left_wrists"], joints["right_wrists"]
        rotations = pose.grip_rotation
        if rotations is None:
            raise ValueError("pose archive has no grip rotation (grip_R)")
        mid = (lead + trail) / 2
        shaft = next(name for name in pose.segments if group_of(name) == "club")
        grip, tip = pose.ends(shaft, 0)
        wheel = SteeringWheel.at_address(
            wrist_mid=mid[0],
            wrist_rotation=rotations[0],
            grip_center=grip,
            shaft_axis=tip - grip,
        )
        poses = [wheel.pose(m, r) for m, r in zip(mid, rotations, strict=True)]
        framing = _framing_points(pose)
        tilt = np.array([p.tilt_deg for p in poses])
        return cls(
            pose,
            momentum,
            joints,
            shoulders.turn_deg,
            shoulders.tilt_deg,
            rotations,
            wheel,
            defined_steer(np.array([p.steer_deg for p in poses]), tilt),
            tilt,
            fit_camera(framing, _direction(joints), (MAIN_WIDTH, VIEW_SIZE[1])),
            framing,
        )

    def _event_fit(self, row: int, size: tuple[int, int], fill: float = 0.72) -> Camera:
        """Camera fitted to the pose at ``row`` alone."""
        ends = [track[row] for track in self.pose.segments.values()]
        return fit_camera(np.concatenate(ends), self.camera.direction, size, fill=fill)

    def event_half_height(
        self, direction: Point, size: tuple[int, int], fill: float
    ) -> float:
        """Half height that holds every event pose seen from ``direction``."""
        seen = replace(self, camera=replace(self.camera, direction=direction))
        return max(
            seen._event_fit(r, size, fill).half_height_m
            for r in self.pose.events.values()
        )

    def camera_for(
        self, row: int, size: tuple[int, int] = (MAIN_WIDTH, VIEW_SIZE[1])
    ) -> Camera:
        """Camera for ``row``: centred on the pose at a named event, else fixed.

        All event stills share one scale, that of the widest event pose.
        """
        events = self.pose.events.values()
        if self.event_framing and row in events:
            half = max(self._event_fit(r, size).half_height_m for r in events)
            camera = replace(self._event_fit(row, size), half_height_m=half)
        else:
            camera = fit_camera(self.framing, self.camera.direction, size, fill=0.72)
        if self.fixed_half_height_m is not None:
            camera = replace(camera, half_height_m=self.fixed_half_height_m)
        # Nudge the golfer up, clear of the notes along the bottom edge.
        x, y, z = camera.focus
        return replace(camera, focus=(x, y, z - 0.03 * camera.half_height_m))

    def ring_ref(self, mode: str) -> float:
        """|H| drawn at the full ring radius: the largest group value of the swing.

        One value per preset (payload) and reference mode.
        """
        largest = max(
            float(np.linalg.norm(group.angular[mode].vector))
            for frame in self.payload.frames
            for group in frame.groups.values()
        )
        return largest or 1.0

    def load_row(self, row: int) -> int:
        """``row`` if it has loads, else the last (failing that, first) that does."""
        trusted = [i for i, f in enumerate(self.payload.frames) if f.interfaces]
        earlier = [i for i in trusted if i <= row]
        if earlier:
            return earlier[-1]
        return trusted[0] if trusted else row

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
