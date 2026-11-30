"""3D MuJoCo scene geometry for FSP, ISP evolution, and MacKenzie overlays (#16057)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
import math
from typing import Any

import mujoco
import numpy as np
from numpy.typing import NDArray

from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.force_glyphs import (
    SceneGlyphReceipt,
    _append_connector,
)
from src.shared.python.biomechanics.isp_force_metrics import (
    IspForceDecomposition,
    decompose_mackenzie_force,
)
from src.shared.python.spatial_algebra.reference_frames import (
    compute_isp_sequence,
    fit_functional_swing_plane,
)

__all__ = [
    "Fsp3dPlaneSpec",
    "Isp3dOverlayFrame",
    "Isp3dOverlaySequence",
    "append_isp_overlays_to_mujoco_scene",
    "attach_isp_overlay",
    "build_isp_3d_overlay_sequence",
]

Vec3 = tuple[float, float, float]
Rgba = tuple[float, float, float, float]
Arr = NDArray[np.float64]
SeqIn = Sequence[Sequence[float]] | NDArray[Any]

_ISP_RGBA: Rgba = (0.95, 0.72, 0.15, 0.24)
_SHAFT_RGBA: Rgba = (0.98, 0.85, 0.25, 0.90)
_TAN_RGBA: Rgba = (0.35, 0.90, 0.85, 0.85)
_RIBBON_RGBA: Rgba = (0.98, 0.55, 0.18, 0.75)
_F_COLS: tuple[Rgba, Rgba, Rgba] = (
    (0.95, 0.25, 0.20, 0.95),
    (0.20, 0.85, 0.35, 0.95),
    (0.25, 0.55, 0.98, 0.95),
)
_MIN_LEN = 1e-6
_MAX_RIBBON = 60


def _clean_json(val: Any) -> Any:
    """Convert non-finite floats to ``None`` and tuples to lists for JSON."""
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, dict):
        return {k: _clean_json(v) for k, v in val.items()}
    return [_clean_json(v) for v in val] if isinstance(val, (list, tuple)) else val


def _pf(v: float | None) -> float:
    """Parse JSON float or ``None`` (``NaN``)."""
    return math.nan if v is None else float(v)


def _v3(a: NDArray[np.float64] | Sequence[float]) -> Vec3:
    """Convert 3-element sequence to plain float 3-tuple."""
    return (float(a[0]), float(a[1]), float(a[2]))


@dataclass(frozen=True)
class Isp3dOverlayFrame:
    """Single-frame 3D ISP triad and optional MacKenzie net-force decomposition."""

    t_s: float
    hub_m: Vec3
    head_m: Vec3
    shaft_s: Vec3
    tangent_t: Vec3
    normal_n: Vec3
    valid: bool
    mackenzie_force: IspForceDecomposition | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Isp3dOverlayFrame:
        """Deserialize frame from dictionary."""
        r = d.get("mackenzie_force")
        mf = (
            None
            if r is None
            else IspForceDecomposition(
                _pf(r["f_shaft_n"]),
                _pf(r["f_tangent_n"]),
                _pf(r["f_normal_n"]),
                _pf(r["force_magnitude_n"]),
                _pf(r["force_elevation_deg"]),
                bool(r["valid"]),
            )
        )
        return cls(
            float(d["t_s"]),
            _v3(d["hub_m"]),
            _v3(d["head_m"]),
            _v3(d["shaft_s"]),
            _v3(d["tangent_t"]),
            _v3(d["normal_n"]),
            bool(d["valid"]),
            mf,
        )


@dataclass(frozen=True)
class Fsp3dPlaneSpec:
    """3D Functional Swing Plane quad specification in world coordinates."""

    origin_m: Vec3
    normal_n: Vec3
    in_plane_x: Vec3
    in_plane_y: Vec3
    half_extent_m: float = 0.75
    rgba: Rgba = (0.20, 0.65, 0.95, 0.18)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Fsp3dPlaneSpec:
        """Deserialize FSP spec from dictionary."""
        c = d.get("rgba", (0.20, 0.65, 0.95, 0.18))
        rgba = (float(c[0]), float(c[1]), float(c[2]), float(c[3]))
        return cls(
            _v3(d["origin_m"]),
            _v3(d["normal_n"]),
            _v3(d["in_plane_x"]),
            _v3(d["in_plane_y"]),
            float(d.get("half_extent_m", 0.75)),
            rgba,
        )


@dataclass(frozen=True)
class Isp3dOverlaySequence:
    """Complete 3D ISP/FSP/MacKenzie overlay sequence for MuJoCo rendering."""

    fsp: Fsp3dPlaneSpec | None
    frames: tuple[Isp3dOverlayFrame, ...]
    ribbon_half_width_m: float = 0.012
    disc_radius_m: float = 0.35
    force_scale_m_per_n: float = 0.002
    show_isp_planes: bool = True
    show_mackenzie_forces: bool = True
    clamp_last: int | None = None

    def slice_indices(self, indices: Sequence[int]) -> Isp3dOverlaySequence:
        """Return a new sequence whose ``frames`` are pre-sliced to ``indices``."""
        return replace(
            self,
            frames=tuple(
                self.frames[
                    min(int(i), self.clamp_last)
                    if self.clamp_last is not None
                    else int(i)
                ]
                for i in indices
            ),
            clamp_last=None,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize sequence to JSON-safe dictionary."""
        return dict(_clean_json(asdict(self)))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Isp3dOverlaySequence:
        """Deserialize sequence from dictionary."""
        fr = d.get("fsp")
        fsp = None if fr is None else Fsp3dPlaneSpec.from_dict(fr)
        frames = tuple(Isp3dOverlayFrame.from_dict(f) for f in d["frames"])
        return cls(
            fsp=fsp,
            frames=frames,
            ribbon_half_width_m=float(d.get("ribbon_half_width_m", 0.012)),
            disc_radius_m=float(d.get("disc_radius_m", 0.35)),
            force_scale_m_per_n=float(d.get("force_scale_m_per_n", 0.002)),
            show_isp_planes=bool(d.get("show_isp_planes", True)),
            show_mackenzie_forces=bool(d.get("show_mackenzie_forces", True)),
        )


def _validate_inputs(
    times_s: Sequence[float] | NDArray[Any],
    hub_pos_m: SeqIn,
    head_pos_m: SeqIn,
    net_club_forces_n: SeqIn | None,
) -> tuple[Arr, Arr, Arr, Arr | None]:
    """Validate shapes and finiteness of trajectory and optional force arrays."""
    t_arr = np.asarray(times_s, dtype=np.float64)
    hub, head = np.asarray(hub_pos_m, dtype=float), np.asarray(head_pos_m, dtype=float)
    if t_arr.ndim != 1 or not bool(np.all(np.isfinite(t_arr))):
        raise ValueError("times_s must be a finite 1-D array")
    n = t_arr.shape[0]
    if n > 1 and not bool(np.all(np.diff(t_arr) > 0.0)):
        raise ValueError("times_s must be strictly increasing")
    for name, arr in (("hub_pos_m", hub), ("head_pos_m", head)):
        if arr.shape != (n, 3) or not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"{name} must be a finite ({n}, 3) array")
    frc = None if net_club_forces_n is None else np.asarray(net_club_forces_n, float)
    if frc is not None and frc.shape != (n, 3):
        raise ValueError(f"net_club_forces_n must have shape ({n}, 3)")
    return t_arr, hub, head, frc


def build_isp_3d_overlay_sequence(
    times_s: Sequence[float] | NDArray[Any],
    hub_pos_m: SeqIn,
    head_pos_m: SeqIn,
    *,
    net_club_forces_n: SeqIn | None = None,
    impact_time_s: float | None = None,
    show_isp_planes: bool = True,
    show_mackenzie_forces: bool = True,
) -> Isp3dOverlaySequence:
    """Build FSP, ISP evolution, and signed MacKenzie force overlays from swing."""
    t_arr, hub, head, frc = _validate_inputs(
        times_s, hub_pos_m, head_pos_m, net_club_forces_n
    )
    n = len(t_arr)
    if n == 0:
        return Isp3dOverlaySequence(
            None,
            (),
            show_isp_planes=show_isp_planes,
            show_mackenzie_forces=show_mackenzie_forces,
        )
    hv = (
        np.zeros((1, 3))
        if n == 1
        else np.asarray(np.gradient(hub, t_arr, axis=0), float)
    )
    dv = (
        np.zeros((1, 3))
        if n == 1
        else np.asarray(np.gradient(head, t_arr, axis=0), float)
    )
    states = compute_isp_sequence(hub, head, hv, dv)
    fsp_spec: Fsp3dPlaneSpec | None = None
    if n >= 3:
        t_imp = (
            float(impact_time_s)
            if impact_time_s is not None and math.isfinite(impact_time_s)
            else float(t_arr[int(np.argmax(np.linalg.norm(dv, axis=1)))])
        )
        fsp = fit_functional_swing_plane(head, t_arr, t_imp)
        fsp_spec = Fsp3dPlaneSpec(
            _v3(fsp.origin), _v3(fsp.normal), _v3(fsp.in_plane_x), _v3(fsp.in_plane_y)
        )
    frames = []
    for i, s in enumerate(states):
        mf = (
            None
            if frc is None
            else decompose_mackenzie_force(
                frc[i], s.shaft_axis_s, s.sweep_tangent_t, s.normal_n, valid=s.valid
            )
        )
        frames.append(
            Isp3dOverlayFrame(
                float(t_arr[i]),
                _v3(s.hub_position_m),
                _v3(s.head_position_m),
                _v3(s.shaft_axis_s),
                _v3(s.sweep_tangent_t),
                _v3(s.normal_n),
                s.valid,
                mf,
            )
        )
    return Isp3dOverlaySequence(
        fsp_spec,
        tuple(frames),
        show_isp_planes=show_isp_planes,
        show_mackenzie_forces=show_mackenzie_forces,
    )


def _geom(
    sc: mujoco.MjvScene,
    gt: int,
    sz: Sequence[float],
    pos: Vec3,
    axes: tuple[Vec3, Vec3, Vec3],
    rgba: Rgba,
) -> bool:
    """Append one oriented box or cylinder geom into ``sc``."""
    if sc.ngeom >= sc.maxgeom:
        return False
    mat = np.column_stack(axes).astype(np.float64).ravel()
    mujoco.mjv_initGeom(
        sc.geoms[sc.ngeom],
        gt,
        np.asarray(sz, float),
        np.asarray(pos, float),
        mat,
        np.asarray(rgba, np.float32),
    )
    sc.ngeom += 1
    return True


def _conns(
    sc: mujoco.MjvScene, gt: int, w: float, segs: Sequence[tuple[Arr, Arr, Rgba]]
) -> tuple[int, int]:
    """Append connector geoms for non-degenerate ``(p0, p1, rgba)`` items."""
    a = d = 0
    for p0, p1, rgba in segs:
        if float(np.linalg.norm(p1 - p0)) >= _MIN_LEN:
            ok = _append_connector(sc, gt, w, p0, p1, rgba)
            a, d = a + int(ok), d + int(not ok)
    return a, d


def append_isp_overlays_to_mujoco_scene(
    scene: mujoco.MjvScene,
    sequence: Isp3dOverlaySequence,
    frame_index: int,
    *,
    show_isp_planes: bool | None = None,
    show_mackenzie_forces: bool | None = None,
) -> SceneGlyphReceipt:
    """Render FSP quad, ISP disc, capped ribbon trail, and MacKenzie arrows."""
    if not isinstance(scene, mujoco.MjvScene):
        raise TypeError(f"scene must be a mujoco.MjvScene, got {type(scene).__name__}")
    if not sequence.frames:
        return SceneGlyphReceipt(added=0, dropped=0)
    if frame_index < 0 or frame_index >= len(sequence.frames):
        raise IndexError(f"frame_index {frame_index} out of range")
    planes = sequence.show_isp_planes if show_isp_planes is None else show_isp_planes
    forces = (
        sequence.show_mackenzie_forces
        if show_mackenzie_forces is None
        else show_mackenzie_forces
    )
    added = dropped = 0
    fr = sequence.frames[frame_index]
    if planes and sequence.fsp is not None:
        f = sequence.fsp
        axes = (f.in_plane_x, f.in_plane_y, f.normal_n)
        ok = _geom(
            scene,
            int(mujoco.mjtGeom.mjGEOM_BOX),
            (f.half_extent_m, f.half_extent_m, 0.002),
            f.origin_m,
            axes,
            f.rgba,
        )
        added, dropped = added + int(ok), dropped + int(not ok)
    if planes and fr.valid:
        axes = (fr.shaft_s, fr.tangent_t, fr.normal_n)
        ok = _geom(
            scene,
            int(mujoco.mjtGeom.mjGEOM_CYLINDER),
            (sequence.disc_radius_m, 0.002, 0.0),
            fr.hub_m,
            axes,
            _ISP_RGBA,
        )
        added, dropped = added + int(ok), dropped + int(not ok)
        hub, head = np.asarray(fr.hub_m), np.asarray(fr.head_m)
        t_tip = hub + sequence.disc_radius_m * np.asarray(fr.tangent_t)
        cap = int(mujoco.mjtGeom.mjGEOM_CAPSULE)
        a_e, d_e = _conns(
            scene, cap, 0.008, ((hub, head, _SHAFT_RGBA), (hub, t_tip, _TAN_RGBA))
        )
        s0 = max(1, frame_index - _MAX_RIBBON + 1)
        fs = sequence.frames
        rib = [
            (np.asarray(fs[i - 1].head_m), np.asarray(fs[i].head_m), _RIBBON_RGBA)
            for i in range(s0, frame_index + 1)
            if fs[i - 1].valid and fs[i].valid
        ]
        a_r, d_r = _conns(scene, cap, 2.0 * sequence.ribbon_half_width_m, rib)
        added, dropped = added + a_e + a_r, dropped + d_e + d_r
    dec = fr.mackenzie_force
    if forces and fr.valid and dec is not None and dec.valid:
        hub, sc = np.asarray(fr.hub_m, float), float(sequence.force_scale_m_per_n)
        ts = (
            (dec.f_shaft_n, fr.shaft_s, _F_COLS[0]),
            (dec.f_tangent_n, fr.tangent_t, _F_COLS[1]),
            (dec.f_normal_n, fr.normal_n, _F_COLS[2]),
        )
        arrs = [
            (hub, hub + float(v) * sc * np.asarray(ax, float), c) for v, ax, c in ts
        ]
        a_m, d_m = _conns(scene, int(mujoco.mjtGeom.mjGEOM_ARROW), 0.016, arrs)
        added, dropped = added + a_m, dropped + d_m
    return SceneGlyphReceipt(added=added, dropped=dropped)


def _net_club_forces_from_feed(feed: Any, n_frames: int) -> list[Vec3] | None:
    """Extract per-frame net club forces (N) from ``feed.grip_analyses`` if present."""
    grip_analyses = getattr(feed, "grip_analyses", None) if feed is not None else None
    if grip_analyses is None or n_frames <= 0:
        return None
    analyses = grip_analyses(list(range(n_frames)))
    if len(analyses) != n_frames:
        return None
    forces: list[Vec3] = []
    any_valid = False
    for analysis in analyses:
        f = getattr(analysis, "net_force_n", None)
        if f is not None and len(f) == 3 and all(math.isfinite(float(x)) for x in f):
            forces.append((float(f[0]), float(f[1]), float(f[2])))
            any_valid = True
        else:
            forces.append((math.nan, math.nan, math.nan))
    return forces if any_valid else None


def attach_isp_overlay(feed: Any, swing: Any, settings: Any) -> Any:
    """Attach :class:`Isp3dOverlaySequence` to ``feed`` when ISP/MacKenzie is enabled."""
    show_planes = bool(getattr(settings, "isp_overlay", False))
    show_forces = bool(getattr(settings, "mackenzie_forces", False))
    if not (show_planes or show_forces):
        return feed
    if feed is not None and getattr(feed, "isp_overlay", None) is not None:
        return feed
    from src.shared.python.force_overlay.glyphs import ForceTorqueFrame
    from src.tools.native_viewer_export import club_history
    from src.tools.native_viewer_export.overlay_feed import OverlayFeed

    times_s = swing.source_times_s
    pose = club_history._pose_model(swing.bundle.spec_bytes)
    track = club_history.build_track(
        pose,
        tuple(swing.bundle.coordinate_order),
        np.asarray(swing.q, dtype=float),
        times_s,
    )
    net_forces = _net_club_forces_from_feed(feed, len(times_s)) if show_forces else None
    impact_s = (
        settings.impact_time_s
        if getattr(settings, "impact_time_s", None) is not None
        else (swing.impact_time_s if swing.has_impact_provenance else None)
    )
    seq = build_isp_3d_overlay_sequence(
        times_s,
        track.grip_m,
        track.head_m,
        net_club_forces_n=net_forces,
        impact_time_s=impact_s,
        show_isp_planes=show_planes,
        show_mackenzie_forces=show_forces,
    )
    if feed is None:
        return OverlayFeed(
            frame_at=lambda i: ForceTorqueFrame(
                time_s=float(times_s[min(int(i), len(times_s) - 1)]),
                engine=swing.rollout_engine,
                wrenches=(),
            ),
            isp_overlay=seq,
        )
    return replace(feed, isp_overlay=seq)
