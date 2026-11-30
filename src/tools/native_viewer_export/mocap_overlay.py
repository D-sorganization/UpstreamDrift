"""Synced mocap reference overlay for rendered exports (#16082 D1).

The export plays one frame schedule; a reference capture (e.g. the Tiger 2000
model output of #16082 PR-B1, any same-order ``q`` series) is FK'd through
the *same* club pose model and linearly resolved onto the clip's own frame
times, so the overlay can never drift a fraction of a frame behind the live
club. Times outside the capture are refused rather than extrapolated.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tools.native_viewer_export.club_history import (
    ClubTrack,
    TimeIn,
    _rgba,
    build_track,
    resolve_at,
)

__all__ = ["MocapOverlaySettings", "load_mocap_q", "mocap_frames"]


@dataclass(frozen=True)
class MocapOverlaySettings:
    """Look of the reference overlay (``ValueError`` when invalid)."""

    rgba: tuple[float, float, float, float] = (0.15, 0.95, 0.35, 0.95)
    shaft_radius_m: float = 0.007
    head_radius_m: float = 0.020

    def __post_init__(self) -> None:
        object.__setattr__(self, "rgba", _rgba(self.rgba, "rgba"))
        for name in ("shaft_radius_m", "head_radius_m"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form of the overlay look."""
        return {
            "rgba": list(self.rgba),
            "shaft_radius_m": self.shaft_radius_m,
            "head_radius_m": self.head_radius_m,
        }


def load_mocap_q(
    path: Any, dt_s: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``(q rows, times)`` of a reference ``.npz`` (key ``q``, optional ``times_s``).

    Precondition: ``dt_s`` positive. Postcondition: ``q`` is finite 2-D with at
    least two rows; the times are strictly increasing and start at the first
    sample. A ``times_s`` key overrides the ``dt_s`` grid. Raises
    ``ValueError`` for a malformed capture.
    """
    if not math.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError("dt_s must be finite and positive")
    with np.load(Path(path)) as data:
        if "q" not in data.files:
            raise ValueError(f"{path} holds no 'q' array (keys: {list(data.files)})")
        rows: NDArray[np.float64] = np.asarray(data["q"], dtype=float)
        times: NDArray[np.float64] = (
            np.asarray(data["times_s"], dtype=float)
            if "times_s" in data.files
            else np.arange(rows.shape[0], dtype=float) * float(dt_s)
        )
    if rows.ndim != 2 or rows.shape[0] < 2:
        raise ValueError("mocap q must be (N, nq) with at least two rows")
    if not bool(np.isfinite(rows).all() and np.isfinite(times).all()):
        raise ValueError("mocap q and times_s must be finite")
    if times.shape != (rows.shape[0],) or bool((np.diff(times) <= 0.0).any()):
        raise ValueError("mocap times_s must be strictly increasing, one per row")
    return rows, times


def mocap_frames(
    pose_model: Any,
    coordinate_order: Sequence[str],
    q_rows: NDArray[np.float64],
    times_s: TimeIn,
    video_times_s: TimeIn,
) -> dict[str, NDArray[np.float64]]:
    """Reference head/grip world series resolved on the clip's frame times.

    Raises ``ValueError`` when the q width does not match ``coordinate_order``
    or a video time lies outside the capture (no extrapolated sync).
    """
    rows = np.asarray(q_rows, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != len(coordinate_order):
        raise ValueError(
            f"mocap q has {rows.shape[1]} columns, the coordinate order has "
            f"{len(coordinate_order)}"
        )
    track: ClubTrack = build_track(pose_model, coordinate_order, rows, times_s)
    resolved = resolve_at(track, video_times_s)
    return {"head": resolved.head_m, "grip": resolved.grip_m}
