"""Avatar segment end points per captured row (world frame, Z up, metres).

The momentum payload carries physics only, so the golfer drawn behind the
glyphs comes from the pose archive (or a synthetic stand-in).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

EVENTS = ("top", "delivery", "impact")
_HAND_KEYS = ("lead_hand_com", "trail_hand_com")
GROUPS: Mapping[str, tuple[str, ...]] = {
    "legs": ("thigh", "shank", "talus", "heel", "toes", "foot"),
    "hips": ("pelvis", "lumbar"),
    "torso": ("thorax", "head", "scapula"),
    "arms": ("upper_arm", "forearm", "hand", "wrist_link"),
    "club": ("shaft", "club"),
}
GRIP_RADIUS_M = 0.013
HAND_RADIUS_M = 0.028
BUTT_BEYOND_LEAD_HAND_M = 0.06  # half a hand breadth plus the butt cap
_RADII = {"legs": 0.055, "hips": 0.085, "torso": 0.08, "arms": 0.04, "club": 0.012}


def group_of(body: str) -> str:
    """Return the default momentum group of a body name."""
    if "shaft" in body or "club" in body:  # "shaft_4_head" is not a head
        return "club"
    for group, keys in GROUPS.items():
        if any(key in body for key in keys):
            return group
    raise ValueError(f"unknown body {body!r}")


def radius_of(segment: str) -> float:
    """Drawn capsule radius of a segment in metres."""
    if segment == "club_grip":
        return GRIP_RADIUS_M
    if segment in ("lead_hand", "trail_hand"):
        return HAND_RADIUS_M
    return _RADII[group_of(segment)]


@dataclass(frozen=True)
class PoseTrack:
    """Start and end of every drawn segment, plus named swing events."""

    time_s: NDArray[np.float64]
    segments: Mapping[str, NDArray[np.float64]]  # name -> (rows, 2, 3)
    events: Mapping[str, int]
    synthetic: bool
    grip_rotation: NDArray[np.float64] | None = None  # (rows, 3, 3)

    def ends(
        self, name: str, row: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(start, end)`` of segment ``name`` at ``row``."""
        pair = self.segments[name][row]
        return pair[0], pair[1]


def load_pose(path: Path) -> PoseTrack:
    """Build a pose track from a dynamics archive (no pickled data)."""
    with np.load(path, allow_pickle=False) as data:
        child = [str(n) for n in data["joint_child"]]
        parent = [str(n) for n in data["joint_parent"]]
        joints = data["joint_pos"]
        bodies = [str(n) for n in data["body_names"]]
        coms = data["body_com"]
        face = data["face_pos"]
        time = data["t"]
        grip = data["grip_R"] if "grip_R" in data.files else None
        hands = {k: data[k] for k in _HAND_KEYS if k in data.files}
        events = {
            str(n): int(round(float(f)))
            for n, f in zip(data["ev_names"], data["ev_frames"], strict=True)
            if str(n) in EVENTS
        }
    segments: dict[str, NDArray[np.float64]] = {}
    for index, body in enumerate(child):
        origin = joints[:, index]
        ends = [joints[:, j] for j, name in enumerate(parent) if name == body]
        if not ends:
            leaf = face if "head" in body and "shaft" in body else None
            ends = [coms[:, bodies.index(body)] if leaf is None else leaf]
        for number, end in enumerate(ends):
            key = body if number == 0 else f"{body}#{number}"
            segments[key] = np.stack([origin, end], axis=1)
    if "hands_grip" in child:
        _split_hands_grip(
            segments, {name: i for i, name in enumerate(child)}, joints, hands
        )
    return PoseTrack(time, segments, events, synthetic=False, grip_rotation=grip)


def _split_hands_grip(
    segments: dict[str, NDArray[np.float64]],
    index: Mapping[str, int],
    joints: NDArray[np.float64],
    hands: Mapping[str, NDArray[np.float64]],
) -> None:
    """Replace the lumped hands-and-grip body with two hands and the rigid grip.

    Each hand runs from its wrist to its centre of mass. The grip runs from the
    flexible shaft to just past the lead hand. New segments are appended, so the
    shaft stays the first club segment.
    """
    missing = [k for k in _HAND_KEYS if k not in hands]
    missing += [k for k in ("r_wrist_link", "shaft_1") if k not in index]
    if missing:
        raise ValueError(f"hands_grip archive is missing {', '.join(missing)}")
    lead, trail = (hands[k] for k in _HAND_KEYS)
    shaft = joints[:, index["shaft_1"]]
    axis = lead - shaft
    axis = axis / np.linalg.norm(axis, axis=1, keepdims=True)
    del segments["hands_grip"], segments["r_wrist_link"]
    for name, body, centre in (
        ("lead_hand", "hands_grip", lead),
        ("trail_hand", "r_wrist_link", trail),
    ):
        segments[name] = np.stack([joints[:, index[body]], centre], axis=1)
    butt = lead + BUTT_BEYOND_LEAD_HAND_M * axis
    segments["club_grip"] = np.stack([shaft, butt], axis=1)


def synthetic_pose(rows: int = 121) -> PoseTrack:
    """Return an analytic stick golfer (no capture input)."""
    if rows < 4:
        raise ValueError("rows must be at least 4")
    time = np.linspace(0.0, 1.0, rows, dtype=np.float64)
    turn = np.radians(90.0) * np.sin(2.0 * np.pi * time)
    segments: dict[str, list[list[list[float]]]] = {}
    for angle in turn:
        for name, ends in _stick(float(angle)).items():
            segments.setdefault(name, []).append(ends)
    events = {"top": rows // 4, "delivery": int(rows * 0.43), "impact": rows // 2}
    arrays = {name: np.asarray(value) for name, value in segments.items()}
    grip = np.stack([_about_z(float(angle)) for angle in turn])
    return PoseTrack(time, arrays, events, synthetic=True, grip_rotation=grip)


def _about_z(angle: float) -> NDArray[np.float64]:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _stick(turn: float) -> dict[str, list[list[float]]]:
    def line(angle: float, half: float, height: float) -> list[list[float]]:
        x, y = half * np.sin(angle), half * np.cos(angle)
        return [[-x, -y, height], [x, y, height]]

    right_hip, left_hip = line(turn * 0.5, 0.12, 0.95)
    right_sh, left_sh = line(turn, 0.2, 1.45)
    lift = 0.1 * float(np.sin(turn))
    right_sh[2], left_sh[2] = 1.45 + lift, 1.45 - lift
    hands = [0.38 * np.cos(turn), 0.38 * np.sin(turn), 1.0 + 0.5 * abs(np.sin(turn))]
    head = [0.08, 0.0, 1.7]
    result = {
        "pelvis": [right_hip, left_hip],
        "lumbar_trunk": [[0.0, 0.0, 0.95], [0.04, 0.0, 1.2]],
        "thorax": [[0.04, 0.0, 1.2], [0.06, 0.0, 1.45]],
        "head": [[0.06, 0.0, 1.45], head],
        "r_scapula": [[0.06, 0.0, 1.45], right_sh],
        "l_scapula": [[0.06, 0.0, 1.45], left_sh],
        "shaft": [hands, [hands[0] + 0.55, hands[1], hands[2] - 0.8]],
    }
    for side, hip, shoulder, sign in (
        ("r", right_hip, right_sh, -1.0),
        ("l", left_hip, left_sh, 1.0),
    ):
        knee = [0.07, sign * 0.17, 0.5]
        foot = [0.0, sign * 0.22, 0.05]
        elbow = [(a + b) / 2 for a, b in zip(shoulder, hands, strict=True)]
        result[f"{side}_thigh"] = [hip, knee]
        result[f"{side}_shank"] = [knee, foot]
        result[f"{side}_upper_arm"] = [shoulder, elbow]
        wrist = [hands[0], hands[1] + sign * 0.04, hands[2]]
        result[f"{side}_forearm"] = [elbow, wrist]
    return result
