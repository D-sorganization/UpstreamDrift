"""Swing-plane overlays driven by the exported swing, for the 3D scene (#16057).

The Functional Swing Plane (Kwon), the per-state Instantaneous Swing Plane and
MacKenzie's net force on the club are drawn *in* the MuJoCo render — the FSP as
a quad outline, the ISP as a disc with a ribbon through time, the net force as
an arrow at the clubhead. Nothing is plotted beside the picture.

The clubhead path is the export's own face-centre trajectory, the grip point is
the closure frame origin and the net force is mass times the centre-of-mass
acceleration of the bare club at the closed-loop acceleration. All three need
the strict engines, so a swing that cannot supply them raises rather than
drawing a stand-in.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.shared.python.biomechanics.swing_planes_quiver import (
    SwingPlaneResult,
    compute_trackman_swing_plane,
    fit_kwon_fsp_plane,
)
from src.shared.python.force_overlay.capacity_glyphs import LineSegmentGlyph
from src.shared.python.force_overlay.contracts import (
    ForceTorqueFrame,
    OverlayWrench,
    WrenchKind,
)
from src.shared.python.force_overlay.glyphs import (
    EllipsoidGlyph,
    ForceGlyphStyle,
    build_glyphs,
)
from src.shared.python.force_overlay.swing_plane_glyphs import (
    SwingPlaneLook,
    plane_disc,
    plane_quad_segments,
    plane_ribbon,
)

__all__ = [
    "NET_FORCE_LABEL",
    "PlaneSeries",
    "club_head_velocity",
    "fsp_plane_of",
    "isp_planes_of",
    "mackenzie_net_force_n",
    "plane_series",
    "swing_plane_overlay",
]

NET_FORCE_LABEL = "swing_plane:mackenzie_net"
_NET_SOURCE = "pinocchio:club_newton_euler"
_EPS = 1e-9
FSP_WINDOW_MS = 100.0
#: a 1-D vector from either a sequence or an array
Vec = Sequence[float] | np.ndarray


def _triple(values: Any) -> tuple[float, float, float]:
    """A fixed-length float triple from any length-3 vector."""
    arr = np.asarray(values, dtype=float)
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _path(value: Any, name: str) -> np.ndarray:
    """``value`` as a finite ``(n, 3)`` path."""
    arr = np.atleast_2d(np.asarray(value, dtype=float))
    if arr.ndim != 2 or arr.shape[1] != 3 or not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} must be a finite (n, 3) path")
    return arr


def _times(value: Any, rows: int) -> np.ndarray:
    """Finite strictly increasing sample times matching a path's row count."""
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.size != rows:
        raise ValueError(f"times must have {rows} entries, got {arr.size}")
    if not bool(np.all(np.isfinite(arr))) or bool(np.any(np.diff(arr) <= 0.0)):
        raise ValueError("times must be finite and strictly increasing")
    return arr


def club_head_velocity(times: Vec, head: Any) -> np.ndarray:
    """Rate of the recorded clubhead path: central differences, one-sided ends."""
    path = _path(head, "head")
    return np.gradient(path, _times(times, path.shape[0]), axis=0)


def fsp_plane_of(
    head: Any,
    times: Vec | None = None,
    *,
    impact_s: float | None = None,
    window_ms: float = FSP_WINDOW_MS,
) -> SwingPlaneResult:
    """Kwon's Functional Swing Plane of a clubhead path.

    ``impact_s`` selects the fitting window around impact (``window_ms`` wide);
    without it the whole recorded path is fitted, which is the plane of the
    swing the clip actually shows.

    Raises:
        ValueError: fewer than three points in the window, or a path too
            straight to define a plane.
    """
    path = _path(head, "head")
    if impact_s is not None and times is not None:
        stamps = _times(times, path.shape[0])
        half = float(window_ms) / 2000.0
        near = (stamps >= float(impact_s) - half) & (stamps <= float(impact_s) + half)
        if int(near.sum()) < 3:
            raise ValueError(
                f"the FSP window holds {int(near.sum())} states; need at least 3"
            )
        path = path[near]
    return fit_kwon_fsp_plane(path)


def isp_planes_of(head: Any, grip: Any, times: Vec) -> tuple[Any, ...]:
    """One instantaneous plane per state, or ``None`` where it is degenerate.

    The plane spans the club shaft and the clubhead velocity (the TrackMan
    convention the repo already fits). A state whose head barely moves, or
    moves along the shaft, defines no plane: it yields ``None`` and draws
    nothing rather than a guessed orientation.
    """
    path, points = _path(head, "head"), _path(grip, "grip")
    if path.shape != points.shape:
        raise ValueError("head and grip paths must have the same number of states")
    speed = club_head_velocity(times, path)
    out: list[Any] = []
    for place, rate, hold in zip(path, speed, points, strict=True):
        if float(np.linalg.norm(rate)) <= _EPS:
            out.append(None)
            continue
        try:
            out.append(compute_trackman_swing_plane(rate, hold, place))
        except ValueError:
            out.append(None)
    return tuple(out)


def mackenzie_net_force_n(mass_kg: float, com_acceleration_m_s2: Any) -> np.ndarray:
    """Net force on the club (newtons): its mass times its CoM acceleration."""
    mass = float(mass_kg)
    accel = np.asarray(com_acceleration_m_s2, dtype=float)
    if not math.isfinite(mass) or mass <= 0.0:
        raise ValueError(f"mass_kg must be finite and positive, got {mass_kg!r}")
    if accel.shape == (3,):
        accel = accel.reshape(1, 3)
    if accel.ndim != 2 or accel.shape[1] != 3 or not bool(np.all(np.isfinite(accel))):
        raise ValueError("com_acceleration_m_s2 must be a finite (n, 3) array")
    return mass * accel


@dataclass(frozen=True)
class FrameOverlay:
    """What one rendered frame adds to the scene: wires, discs and arrows."""

    wires: tuple[LineSegmentGlyph, ...] = ()
    discs: tuple[EllipsoidGlyph, ...] = ()
    arrows: tuple[Any, ...] = ()


@dataclass(frozen=True)
class PlaneSeries:
    """The swing-plane overlays of a whole rollout, addressed by state."""

    fsp: SwingPlaneResult
    isps: tuple[Any, ...]
    style: ForceGlyphStyle
    look: SwingPlaneLook
    times_s: np.ndarray
    net_force_n: np.ndarray
    head_m: np.ndarray

    def _net_arrow(self, index: int) -> tuple[Any, ...]:
        force = self.net_force_n[index]
        if float(np.linalg.norm(force)) <= _EPS:
            return ()
        wrench = OverlayWrench(
            WrenchKind.EXTERNAL,
            NET_FORCE_LABEL,
            "clubhead",
            _triple(self.head_m[index]),
            _triple(force),
            source=_NET_SOURCE,
        )
        set_ = build_glyphs(
            ForceTorqueFrame(float(self.times_s[index]), "pinocchio", (wrench,)),
            self.style,
        )
        return set_.arrows

    def at(self, index: int) -> FrameOverlay:
        """The overlay of state ``index``: the FSP quad, this ISP and its rail."""
        k = min(max(int(index), 0), len(self.isps) - 1)
        plane, nxt = self.isps[k], _next_plane(self.isps, k)
        quad = plane_quad_segments(self.fsp, self.look.fsp_rgba, self.look)
        rails = (
            ()
            if plane is None or nxt is None
            else plane_ribbon([plane, nxt], self.look.ribbon_rgba, self.look)
        )
        discs = (
            () if plane is None else (plane_disc(plane, self.look.isp_rgba, self.look),)
        )
        return FrameOverlay((*quad, *rails), discs, self._net_arrow(k))


def _next_plane(isps: Sequence[Any], index: int) -> Any:
    """The next ISP after ``index`` that has a plane, or ``None``."""
    for later in isps[index + 1 :]:
        if later is not None:
            return later
    return None


def plane_series(
    head: Any,
    grip: Any,
    net_force_n: Any,
    times: Vec,
    look: SwingPlaneLook,
    style: ForceGlyphStyle,
    *,
    impact_s: float | None = None,
) -> PlaneSeries:
    """The overlays of a rollout from its clubhead path, grip path and net force.

    ``impact_s`` confines the FSP fit to Kwon's window around impact; without it
    the plane is fitted to the whole recorded path.
    """
    path, points = _path(head, "head"), _path(grip, "grip")
    forces = _path(net_force_n, "net_force_n")
    stamps = _times(times, path.shape[0])
    if forces.shape != path.shape or points.shape != path.shape:
        raise ValueError("head, grip and net force must share one state count")
    return PlaneSeries(
        fsp=fsp_plane_of(path, stamps, impact_s=impact_s),
        isps=isp_planes_of(path, points, stamps),
        style=style,
        look=look,
        times_s=stamps,
        net_force_n=forces,
        head_m=path,
    )


def swing_plane_overlay(
    swing: Any,
    style: ForceGlyphStyle,
    look: SwingPlaneLook | None = None,
) -> Callable[[int], FrameOverlay]:
    """``state index -> FrameOverlay`` for the exported ``swing``.

    Raises:
        BackendUnavailable: MuJoCo (the face-centre path) or Pinocchio (the
            club's Newton-Euler state) is missing; no proxy is drawn.
        ValueError: the specification has no club, or its states are unusable.
    """
    from src.shared.python.simulation_backends.constrained_ztcf_zvcf import (
        constrained_acceleration_at,
    )
    from src.tools.native_viewer_export.hand_nullspace_feed import _stream
    from src.tools.native_viewer_export.overlay import (
        _impact_or_none,
        face_centre_trajectory,
    )

    stamps, head = face_centre_trajectory(swing)
    provider, q, velocity, tau = _stream(swing)
    if provider.club_newton_euler is None:
        raise ValueError("the specification has no club body to take a net force from")
    grip, force = [], []
    for k in range(q.shape[0]):
        grip.append(np.asarray(provider.frame_at(q[k])[1], dtype=float))
        closed, _lambda = constrained_acceleration_at(
            provider.provider, q[k], velocity[k], tau[k]
        )
        club = provider.club_newton_euler(q[k], velocity[k], closed)
        force.append(
            mackenzie_net_force_n(club["mass_kg"], club["com_acceleration_m_s2"])
        )
    series = plane_series(
        head,
        np.vstack(grip),
        np.vstack(force),
        stamps,
        look or SwingPlaneLook(),
        style,
        impact_s=_impact_or_none(swing),
    )
    last = q.shape[0] - 1

    def overlay(index: int) -> FrameOverlay:
        return series.at(min(max(int(index), 0), last))

    return overlay
