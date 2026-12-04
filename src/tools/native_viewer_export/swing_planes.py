"""Visually distinct FSP and ISP overlay frames for rendered exports (#16082 D1).

The functional swing plane (Kwon's SVD fit over the impact neighbourhood) and
the instantaneous shaft-and-hub plane are two different physical objects, so
they get two colours, two sizes and an explicit validity mask: a degenerate
pose (zero relative motion, collinear shaft and sweep) draws no ISP disc
rather than an invented plane. Analysis delegates to the shared
``biomechanics`` modules; this module only selects windows and serialises the
per-frame result for the MuJoCo-family scene layer.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.biomechanics.swing_plane_analysis import SwingPlaneAnalyzer
from src.shared.python.biomechanics.swing_planes_quiver import fit_kwon_fsp_plane
from src.tools.native_viewer_export.club_history import ClubTrack, _rgba

__all__ = ["PlaneOverlaySettings", "fsp_frame", "isp_frames"]


@dataclass(frozen=True)
class PlaneOverlaySettings:
    """Looks and fit window of the two swing planes (``ValueError`` invalid).

    ``fsp_before_s``/``fsp_after_s`` window the functional-plane fit around
    the impact instant; the FSP is the large amber disc, the ISP the small
    magenta disc following the club — the colours must stay distinct.
    """

    fsp_rgba: tuple[float, float, float, float] = (1.0, 0.65, 0.10, 0.55)
    isp_rgba: tuple[float, float, float, float] = (0.85, 0.15, 0.90, 0.80)
    fsp_radius_m: float = 1.10
    isp_radius_m: float = 0.36
    thickness_m: float = 0.008
    fsp_before_s: float = 0.6
    fsp_after_s: float = 0.25

    def __post_init__(self) -> None:
        for name in (
            "fsp_radius_m",
            "isp_radius_m",
            "thickness_m",
            "fsp_before_s",
            "fsp_after_s",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "fsp_rgba", _rgba(self.fsp_rgba, "fsp_rgba"))
        object.__setattr__(self, "isp_rgba", _rgba(self.isp_rgba, "isp_rgba"))
        if self.fsp_rgba[:3] == self.isp_rgba[:3]:
            raise ValueError("the FSP and ISP overlays must stay visually distinct")

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form of every knob (stable under :meth:`from_dict`)."""
        return {
            "fsp_rgba": list(self.fsp_rgba),
            "isp_rgba": list(self.isp_rgba),
            "fsp_radius_m": self.fsp_radius_m,
            "isp_radius_m": self.isp_radius_m,
            "thickness_m": self.thickness_m,
            "fsp_before_s": self.fsp_before_s,
            "fsp_after_s": self.fsp_after_s,
        }

    @classmethod
    def from_dict(cls, doc: dict[str, Any]) -> PlaneOverlaySettings:
        """Rebuild from :meth:`to_dict` output (``ValueError`` when invalid)."""
        return cls(**doc)


def fsp_frame(
    track: ClubTrack, impact_time_s: float | None, settings: PlaneOverlaySettings
) -> dict[str, NDArray[np.float64]] | None:
    """Kwon functional plane ``{centre, normal}``, or ``None`` when undatable.

    Points before ``impact - fsp_before_s`` and after
    ``impact + fsp_after_s`` are excluded; a degenerate arc yields ``None``
    (never a fabricated plane). The normal is oriented into the upper
    hemisphere so a re-export cannot flip the disc.
    """
    head = track.head_m
    if impact_time_s is not None:
        keep = (track.times_s >= impact_time_s - settings.fsp_before_s) & (
            track.times_s <= impact_time_s + settings.fsp_after_s
        )
        head = head[keep]
    if head.shape[0] < 3:
        return None
    try:
        plane = fit_kwon_fsp_plane(head)
    except ValueError:
        return None
    centre = np.asarray(plane.origin_m, dtype=float)
    normal = np.asarray(plane.normal, dtype=float)
    if float(normal[2]) < 0.0:
        normal = -normal
    return {"centre": centre, "normal": normal}


def _central_velocities(pos: NDArray[np.float64], t: NDArray[np.float64]) -> NDArray:
    vel = np.empty_like(pos)
    dt = np.diff(t)
    vel[1:-1] = (pos[2:] - pos[:-2]) / (t[2:] - t[:-2])[:, None]
    vel[0] = (pos[1] - pos[0]) / dt[0]
    vel[-1] = (pos[-1] - pos[-2]) / dt[-1]
    return vel


def isp_frames(track: ClubTrack) -> list[dict[str, Any]]:
    """Per-frame instantaneous shaft-and-hub plane via the shared analyzer.

    ``valid`` is False exactly where the state is degenerate; invalid frames
    carry a zero normal and are never drawn (the clean ``NaN`` gap).
    """
    hub = track.grip_m
    head = track.head_m
    t = track.times_s
    states = SwingPlaneAnalyzer().analyze_instantaneous_sequence(
        hub, head, _central_velocities(hub, t), _central_velocities(head, t)
    )
    return [
        {
            "centre": 0.5 * (state.hub_position_m + state.head_position_m),
            "normal": np.asarray(state.normal_n, dtype=float),
            "valid": bool(state.valid),
        }
        for state in states
    ]
