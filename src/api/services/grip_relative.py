"""Build a bounded comparison from an existing C3D playback recording."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.motion_matching.cluster_motion import compare_clusters
from src.shared.python.motion_matching.loaders._marker_clusters import (
    CLUBHEAD_CLUSTER,
    GRIP_CLUSTER,
)

_MAX_FRAMES = 16384
_SITES = (*GRIP_CLUSTER, *CLUBHEAD_CLUSTER)


class GripRelativeRequest(BaseModel):
    """Use a cached recording and an optional zero-based reference sample."""

    model_config = ConfigDict(extra="forbid", strict=True)
    recording_name: str = Field(min_length=1, max_length=512)
    reference: int | None = Field(default=None, ge=0, lt=_MAX_FRAMES)


def _read_sites(frame: dict[str, Any], points: NDArray[np.float64]) -> None:
    """Copy measured triad sites in canonical order. Keep occlusions as NaN."""
    lookup = {}
    for joint in frame["joints"]:
        name = joint["name"]
        if name in _SITES:
            if name in lookup:
                raise ValueError("Duplicate marker in triangle")
            lookup[name] = joint
    if len(lookup) != len(_SITES):
        raise ValueError("Missing triangle marker")
    for j, name in enumerate(_SITES):
        site = lookup[name]
        if site["confidence"] == 0:
            continue
        position = np.asarray(site["position"])
        if (
            site["confidence"] != 1
            or position.shape != (3,)
            or position.dtype.kind not in "fiu"
            or not np.isfinite(position).all()
        ):
            raise ValueError("Invalid C3D site")
        points[j] = position


def compare_recording(
    recording: dict[str, Any], reference: int | None
) -> dict[str, Any]:
    """Return native-time SI comparisons without filenames or world positions."""
    if (
        recording.get("source_type") != "c3d"
        or recording.get("declared_units") is not True
    ):
        raise ValueError("Need a C3D recording with declared units")
    frames = recording["frames"]
    count = len(frames)
    if not 0 < count <= _MAX_FRAMES:
        raise ValueError("Recording exceeds the display limit")
    points = np.full((count, len(_SITES), 3), np.nan)
    for i, frame in enumerate(frames):
        _read_sites(frame, points[i])
    clock = [frame["timestamp"] for frame in frames]
    split = len(GRIP_CLUSTER)
    result = compare_clusters(
        clock, points[:, :split], points[:, split:], reference=reference
    )
    return {"schema_version": "grip-relative/1", **asdict(result)}
