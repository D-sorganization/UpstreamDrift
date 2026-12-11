"""Best-match model features of the live Results Playback (#16382). Qt-free.

* GRF/CoP: the native export's overlay feed (MuJoCo contact wrenches per foot
  and net; the net arrow starts at the CoP), built once on a worker thread.
* Flexible shaft: the Euler-Bernoulli cantilever of ``physics.flexible_shaft``
  (clamped at the grip) under the head's inertial reaction ``m (g - a)``
  normal to the shaft, capped at the small-deflection range, drawn in place of
  the rigid shaft.
* Advanced graphics: MuJoCo shadow, reflection, skybox and haze flags.
* Impact: the exporter's contact verdict and impact time (the Shot card).
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.core.physics_constants import GRAVITY_M_S2
from src.shared.python.physics.flexible_shaft import (
    ShaftMaterial,
    compute_static_deflection,
    create_standard_shaft,
)

logger = logging.getLogger(__name__)
Array = NDArray[np.float64]
GRAPHICS_FLAGS = ("mjRND_SHADOW", "mjRND_REFLECTION", "mjRND_SKYBOX", "mjRND_HAZE")
GRF_PREFIX, NET_GRF = "contact:grf", "contact:grf_net"
GRAVITY_VECTOR_M_S2 = np.array([0.0, 0.0, -float(GRAVITY_M_S2)])
#: the club meshes of the shared appearance (``visual_vmesh_<n>_shaft`` / ``_head``)
CLUB_GEOMS = r"_vmesh_\d+_(shaft|head)$"


@dataclass(frozen=True)
class FeatureSettings:
    """Look and limits of the features (``max_deflection_ratio``: tip / length)."""

    cop_marker_radius_m: float = 0.03
    cop_marker_rgba: tuple[float, ...] = (1.0, 0.85, 0.1, 1.0)
    shaft_radius_m: float = 0.0055
    shaft_rgba: tuple[float, ...] = (0.92, 0.36, 0.1, 1.0)
    shaft_stations: int = 11
    head_mass_kg: float = 0.2  # when the spec's club has none
    smooth_s: float = 0.01  # moving average on the head acceleration
    max_deflection_ratio: float = 0.15

    def __post_init__(self) -> None:
        for name in ("cop_marker_radius_m", "shaft_radius_m", "head_mass_kg"):
            _check_positive(getattr(self, name), name)
        _check_positive(self.max_deflection_ratio, "max_deflection_ratio")
        if not (math.isfinite(self.smooth_s) and self.smooth_s >= 0.0):
            raise ValueError("smooth_s must be finite and >= 0")
        if self.shaft_stations < 2:
            raise ValueError("shaft_stations must be >= 2")


def _check_positive(value: float, name: str) -> None:
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")


def apply_graphics(scene: Any, enabled: bool) -> None:
    """Switch the advanced render flags of an ``MjvScene`` on or off."""
    import mujoco

    for name in GRAPHICS_FLAGS:
        scene.flags[getattr(mujoco.mjtRndFlag, name)] = bool(enabled)


def impact_text(summary: Any) -> str:
    """The exporter's impact verdict (a ``ShotSummary``); a miss keeps the
    time of the club's closest approach to the ball."""
    when = summary.impact_time_s
    if when is None:
        return "Impact: no contact in this run"
    what = "contact" if summary.contact else "no contact, closest approach"
    parts = [f"Impact: {what} at {float(when):.3f} s"]
    if summary.club_speed_mph is not None:
        parts.append(f"club {summary.club_speed_mph:.0f} mph")
    if summary.contact and summary.ball_speed_mph is not None:
        parts.append(f"ball {summary.ball_speed_mph:.0f} mph")
    return ", ".join(parts)


def _add_geom(scene: Any, kind: str, rgba: tuple[float, ...]) -> Any | None:
    """A fresh render-only geom appended to ``scene`` (None when it is full)."""
    import mujoco

    if scene.ngeom >= scene.maxgeom:
        return None
    geom = scene.geoms[scene.ngeom]
    zero, colour = np.zeros(3), np.asarray(rgba, dtype=np.float32)
    mujoco.mjv_initGeom(geom, int(kind), zero, zero, np.eye(3).ravel(), colour)
    scene.ngeom += 1
    return geom


# ---- GRF / CoP ---------------------------------------------------------------


def ground_contact_glyphs(glyphs: Any) -> Any:
    """``glyphs`` (a ``GlyphSet``) with only the ground-reaction arrows."""
    arrows = tuple(a for a in glyphs.arrows if a.label.startswith(GRF_PREFIX))
    extras = dict.fromkeys(("torque_arcs", "ellipsoids", "wires", "panels"), ())
    return replace(glyphs, arrows=arrows, **extras)


def net_cop(glyphs: Any) -> tuple[float, ...] | None:
    """The net centre of pressure: where the net GRF arrow starts, if any."""
    net = next((a for a in glyphs.arrows if a.label == NET_GRF), None)
    return None if net is None else tuple(float(c) for c in net.tail_m)


class GroundReactionOverlay:
    """The export's GRF/CoP for a played run, built once in the background."""

    def __init__(self, pose: Any, settings: FeatureSettings) -> None:
        self._pose, self._settings = pose, settings
        self._executor = ThreadPoolExecutor(1, thread_name_prefix="grf-cop")
        self._future: Future[Any] | None = None
        self._closed = False
        self._failure: str | None = None

    def _build(self) -> Any:
        from src.tools.model_explorer.playback_ball_overlay import swing_for_source
        from src.tools.native_viewer_export.overlay import (
            OverlayOptions,
            build_overlay_feed,
        )

        options = OverlayOptions(show_torque=False, forces_requested=True)
        swing = swing_for_source(self._pose)
        return build_overlay_feed(swing, self._pose.engine, options=options)[0]

    def request(self) -> Future[Any]:
        """Start (once) building the feed; the future holds it.

        After :meth:`close` no work is submitted: the future is cancelled.
        """
        if self._future is None:
            if self._closed:
                self._future = Future()
                self._future.cancel()
            else:
                self._future = self._executor.submit(self._build)
        return self._future

    @property
    def failure(self) -> str | None:
        """Why the feed is unavailable (build error or closed), else ``None``."""
        return self._failure

    def glyphs(self, index: int) -> Any | None:
        """GRF arrows of frame ``index``; ``None`` while computing or unavailable."""
        future = self.request()
        if not future.done():
            return None
        if future.cancelled():
            self._failure = "overlay closed"
            return None
        error = future.exception()
        if error is not None:
            if self._failure is None:
                logger.error("GRF/CoP feed failed: %s", error, exc_info=error)
            self._failure = f"{type(error).__name__}: {error}"
            return None
        return ground_contact_glyphs(future.result().glyphs_at(int(index)))

    def readout(self, index: int) -> str:
        """Return the GRF/CoP status text for playback frame ``index``."""
        glyphs = self.glyphs(index)
        if glyphs is None:
            if self._failure is not None:
                return f"GRF/CoP unavailable ({self._failure})"
            return "Computing GRF/CoP..."
        force = {a.label: a.magnitude for a in glyphs.arrows}
        parts = [
            f"{side} {force[f'{GRF_PREFIX}_{key}']:.0f} N"
            for side, key in (("GRF lead", "left"), ("trail", "right"))
            if f"{GRF_PREFIX}_{key}" in force
        ]
        cop = net_cop(glyphs)
        parts.append("CoP --" if cop is None else f"CoP ({cop[0]:.3f}, {cop[1]:.3f}) m")
        return ", ".join(parts)

    def decorate(self, scene: Any, index: int) -> None:
        """Add the GRF arrows and the CoP marker (nothing while computing)."""
        glyphs = self.glyphs(index)
        if glyphs is None:
            return
        import mujoco

        from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf import (
            force_glyphs,
        )
        from src.tools.native_viewer_export.arrow_style import head_span_shaft_radii

        radii = head_span_shaft_radii()
        force_glyphs.add_glyphs_to_scene(scene, glyphs, arrow_head_shaft_radii=radii)
        cop, look = net_cop(glyphs), self._settings
        sphere = mujoco.mjtGeom.mjGEOM_SPHERE
        geom = None if cop is None else _add_geom(scene, sphere, look.cop_marker_rgba)
        if geom is not None:
            geom.size[:] = look.cop_marker_radius_m
            geom.pos[:] = cop

    def close(self) -> None:
        """Cancel pending GRF work and shut the background executor down."""
        self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)


# ---- flexible shaft ------------------------------------------------------------


def shaft_deflection_profile(
    length_m: float, load_n: float, stations: int = 11
) -> Array:
    """Deflection (m) at ``stations`` from butt to tip of a graphite shaft
    under a tip load ``load_n``."""
    _check_positive(length_m, "length_m")
    if not (math.isfinite(load_n) and load_n >= 0.0):
        raise ValueError(f"load must be finite and >= 0, got {load_n!r}")
    props = create_standard_shaft(ShaftMaterial.GRAPHITE, length_m, stations)
    return np.asarray(compute_static_deflection(props, length_m, load_n), dtype=float)


def head_tip_loads(
    head_m: Array,
    axis: Array,
    time_s: Array,
    *,
    head_mass_kg: float,
    smooth_s: float = 0.01,
) -> Array:
    """Bending load (N, world) the head puts on the shaft tip per frame:
    ``m (g - a)`` minus its part along the shaft ``axis`` (``a``: the head
    path's second derivative, moving-averaged over ``smooth_s``)."""
    head, axis, t = (np.asarray(x, dtype=float) for x in (head_m, axis, time_s))
    if head.ndim != 2 or head.shape[1] != 3 or len(head) != len(t) or len(t) < 3:
        raise ValueError(f"head must be (T, 3) with T = len(time_s) >= 3: {head.shape}")
    if axis.shape != head.shape:
        raise ValueError(f"axis must match head: {axis.shape} vs {head.shape}")
    _check_positive(head_mass_kg, "head_mass_kg")
    if not (np.all(np.isfinite(t)) and np.all(np.diff(t) > 0.0)):
        raise ValueError("time_s must be finite and strictly increasing")
    norms = np.linalg.norm(axis, axis=1)
    if not (np.all(np.isfinite(norms)) and np.all(norms > 0.0)):
        raise ValueError("axis must be finite and non-zero at every frame")
    accel = np.gradient(np.gradient(head, t, axis=0), t, axis=0)
    window = max(1, int(round(smooth_s / float(np.median(np.diff(t))))))
    if window > 1:
        pad = np.pad(accel, ((window // 2, window - 1 - window // 2), (0, 0)), "edge")
        kernel = np.ones(window) / window
        accel = np.stack([np.convolve(pad[:, k], kernel, "valid") for k in range(3)], 1)
    load = head_mass_kg * (GRAVITY_VECTOR_M_S2 - accel)
    unit = axis / np.linalg.norm(axis, axis=1, keepdims=True)
    return load - np.sum(load * unit, axis=1, keepdims=True) * unit


@dataclass(frozen=True)
class ShaftTrack:
    """Per-frame rigid shaft ends and head centre (world, m)."""

    butt_m: Array
    tip_m: Array
    head_m: Array
    shaft_geom_id: int


def shaft_track(tracks: dict[str, Any]) -> ShaftTrack | None:
    """The club shaft and head from ``GolferPlayback.geom_tracks(CLUB_GEOMS)``:
    the shaft ends along its local box's long axis, the tip nearer the head.
    ``None`` without a shaft or head mesh."""
    shaft = next((t for n, t in tracks.items() if n.endswith("_shaft")), None)
    head = next((t for n, t in tracks.items() if n.endswith("_head")), None)
    if shaft is None or head is None:
        return None
    centre, half = shaft.aabb[:3], shaft.aabb[3:]
    offset = np.where(np.arange(3) == np.argmax(half), half, 0.0)
    a, b = (
        shaft.pos_m + np.einsum("tij,j->ti", shaft.mat, centre + sign * offset)
        for sign in (-1.0, 1.0)
    )
    gap = np.linalg.norm(a - head.pos_m, axis=1) - np.linalg.norm(
        b - head.pos_m, axis=1
    )
    a_tip = (gap < 0)[:, None]
    return ShaftTrack(
        np.where(a_tip, b, a), np.where(a_tip, a, b), head.pos_m, shaft.geom_id
    )


class FlexibleShaftOverlay:
    """Draws the cantilever-bent shaft in place of the rigid one."""

    def __init__(self, track: ShaftTrack, pose: Any, settings: FeatureSettings) -> None:
        self._track, self._settings = track, settings
        axis = track.tip_m - track.butt_m
        club = pose.spec.get("club", {}) if isinstance(pose.spec, dict) else {}
        loads = head_tip_loads(
            track.head_m,
            axis,
            pose.time_s,
            head_mass_kg=float(club.get("head_mass_kg", settings.head_mass_kg)),
            smooth_s=settings.smooth_s,
        )
        length = float(np.median(np.linalg.norm(axis, axis=1)))
        # deflection is linear in the load: one unit profile, scaled per frame
        unit = shaft_deflection_profile(length, 1.0, settings.shaft_stations)
        offsets = unit[None, :, None] * loads[:, None, :]
        raw_tip = np.linalg.norm(offsets[:, -1, :], axis=1)
        limit = settings.max_deflection_ratio * length
        #: frames whose static deflection leaves the small-deflection range
        self.clamped = raw_tip > limit
        scale = np.minimum(1.0, limit / np.maximum(raw_tip, 1e-12))
        self.tip_deflection_m = raw_tip * scale
        self._offsets = offsets * scale[:, None, None]

    def centreline(self, index: int) -> Array:
        """(stations, 3) points of the bent shaft at frame ``index``."""
        s = np.linspace(0.0, 1.0, self._settings.shaft_stations)[:, None]
        butt, tip = self._track.butt_m[index], self._track.tip_m[index]
        return butt + s * (tip - butt) + self._offsets[index]

    def readout(self, index: int) -> str:
        """Return the shaft tip-deflection text for frame ``index``, flagging clamped frames."""
        text = f"Shaft tip deflection {1000.0 * self.tip_deflection_m[index]:.0f} mm"
        capped = " (capped: beyond the linear beam range)"
        return text + capped if self.clamped[index] else text

    def decorate(self, scene: Any, index: int) -> None:
        """Hide the rigid shaft geom and append capsules along the bent line."""
        import mujoco

        rigid = (int(mujoco.mjtObj.mjOBJ_GEOM), self._track.shaft_geom_id)
        for k in range(scene.ngeom):
            if (scene.geoms[k].objtype, scene.geoms[k].objid) == rigid:
                scene.geoms[k].rgba[3] = 0.0
        points, capsule = self.centreline(index), mujoco.mjtGeom.mjGEOM_CAPSULE
        for a, b in zip(points[:-1], points[1:], strict=True):
            geom = _add_geom(scene, capsule, self._settings.shaft_rgba)
            if geom is None:
                return
            mujoco.mjv_connector(
                geom, int(capsule), self._settings.shaft_radius_m, a, b
            )
