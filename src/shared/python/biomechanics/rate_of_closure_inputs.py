"""Handle frames for rate of closure from RW3 captures and model output (#18584)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from src.shared.python.biomechanics.conventions import SegmentRotation
from src.shared.python.biomechanics.golf_trajectory import Array
from src.shared.python.motion_pipeline.sources.rw3_adapter import (
    RW3Adapter,
    digitized_points,
)

_CLUB = "Club"


@dataclass(frozen=True)
class ClubMotion:
    """One swing's handle frame and both ends of the shaft, z-up, metres."""

    times_s: Array
    club: SegmentRotation
    head_positions_m: Array
    butt_positions_m: Array


def club_from_quaternions(
    quat_wxyz: object, grip_to_head_local: object
) -> SegmentRotation:
    """The handle frame of model output given as body-to-world quaternions."""
    quats = np.asarray(quat_wxyz, dtype=float)
    if quats.ndim != 2 or quats.shape[1] != 4:
        raise ValueError("quat_wxyz must have shape (N, 4)")
    matrices = Rotation.from_quat(quats[:, [1, 2, 3, 0]]).as_matrix()
    return SegmentRotation(matrices, np.asarray(grip_to_head_local, dtype=float))


def _digitized_shaft(path: Path) -> Array:
    """The Club sensor's digitized butt and shaft end, sensor coordinates, m."""
    rows, scale = digitized_points(path)
    values = rows.get(_CLUB, [])
    if len(values) >= 12:
        # Six numbers per point; the last three are the sensor offset.
        points = np.array(values[:12], dtype=float).reshape(2, 6)[:, 3:]
        if np.linalg.norm(points[1] - points[0]) > 0:
            return points * scale
    raise ValueError("RW3 file has no digitized shaft for the Club sensor")


def read_rw3_club(path: Path) -> ClubMotion:
    """Read the Club sensor of an RW3 capture.

    The shaft axis runs from the first digitized point (butt) to the second.
    The capture is taken to be Z up; the file does not say, so it is not checked.

    Raises:
        ValueError: If the capture has no Club sensor or digitized shaft.
    """
    stream = RW3Adapter().load(path)
    names = list(stream.rotations[0])
    if _CLUB not in names:
        raise ValueError("RW3 file has no Club sensor")
    butt, end = _digitized_shaft(path)
    rotations = np.array([row[_CLUB] for row in stream.rotations], dtype=float)
    markers = [frame.markers[_CLUB] for frame in stream.frames]
    sensor = np.array([[m.x, m.y, m.z] for m in markers])
    axis = (end - butt) / np.linalg.norm(end - butt)
    return ClubMotion(
        np.array([frame.timestamp for frame in stream.frames]),
        SegmentRotation(rotations, axis),
        sensor + rotations @ end,
        sensor + rotations @ butt,
    )


def address_return_time(times_s: object, head_positions_m: object) -> float:
    """The Impact Sample of Cheetham (2014), p. 10.

    It is the sample before the clubhead returns, at its fastest, to the
    horizontal position it had at the first sample (the address).

    The source's check against the drop in clubhead speed is not applied.

    Raises:
        ValueError: For mismatched or non-increasing samples, or when the
            clubhead never returns to that position.
    """
    times = np.asarray(times_s, dtype=float)
    head = np.asarray(head_positions_m, dtype=float)
    if times.ndim != 1 or times.size < 2 or not (np.diff(times) > 0).all():
        raise ValueError("times_s must be an increasing vector")
    if head.shape != (times.size, 3):
        raise ValueError("head_positions_m must have shape (N, 3), one per time")
    velocity = np.gradient(head, times, axis=0)
    speed = np.linalg.norm(velocity, axis=1)
    peak = int(np.nanargmax(speed))
    forward = velocity[peak] * np.array([1.0, 1.0, 0.0])
    forward /= np.linalg.norm(forward)
    past = (head - head[0]) @ forward
    returns = np.flatnonzero((past[:-1] < 0) & (past[1:] >= 0))
    if not returns.size:
        raise ValueError("the clubhead never returns to its address position")
    return float(times[returns[np.argmin(np.abs(returns - peak))]])
