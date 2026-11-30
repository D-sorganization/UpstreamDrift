"""3D MuJoCo scene geometry for FSP, ISP evolution, and MacKenzie net-force overlays (#16057)."""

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
    "build_isp_3d_overlay_sequence",
]

Vec3 = tuple[float, float, float]
Rgba = tuple[float, float, float, float]
Arr = NDArray[np.float64]
SeqIn = Sequence[Sequence[float]] | NDArray[Any]

_ISP_DISC_RGBA: Rgba = (0.95, 0.72, 0.15, 0.24)
_SHAFT_EDGE_RGBA: Rgba = (0.98, 0.85, 0.25, 0.90)
_TANGENT_EDGE_RGBA: Rgba = (0.35, 0.90, 0.85, 0.85)
_RIBBON_RGBA: Rgba = (0.98, 0.55, 0.18, 0.75)
_FORCE_COLS: tuple[Rgba, Rgba, Rgba] = (
    (0.95, 0.25, 0.20, 0.95),
    (0.20, 0.85, 0.35, 0.95),
    (0.25, 0.55, 0.98, 0.95),
)
_MIN_ARROW_LEN_M = 1e-6
_MAX_RIBBON_SEGMENTS = 60


def _sanitize_json(val: Any) -> Any:
    """Convert non-finite floats to ``None`` and tuples to lists for JSON."""
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, dict):
        return {k: _sanitize_json(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json(v) for v in val]
    return val


def _pfloat(v: float | None) -> float:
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
        mf_raw = d.get("mackenzie_force")
        mf = (
            None
            if mf_raw is None
            else IspForceDecomposition(
                _pfloat(mf_raw["f_shaft_n"]),
                _pfloat(mf_raw["f_tangent_n"]),
                _pfloat(mf_raw["f_normal_n"]),
                _pfloat(mf_raw["force_magnitude_n"]),
                _pfloat(mf_raw["force_elevation_deg"]),
                bool(mf_raw["valid"]),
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
        return cls(
            _v3(d["origin_m"]),
            _v3(d["normal_n"]),
            _v3(d["in_plane_x"]),
            _v3(d["in_plane_y"]),
            float(d.get("half_extent_m", 0.75)),
            (float(c[0]), float(c[1]), float(c[2]), float(c[3])),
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

    def slice_indices(self, indices: Sequence[int]) -> Isp3dOverlaySequence:
        """Return a new sequence whose ``frames`` are pre-sliced to ``indices``."""
        return replace(self, frames=tuple(self.frames[int(i)] for i in indices))

    def to_dict(self) -> dict[str, Any]:
        """Serialize sequence to JSON-safe dictionary."""
        return dict(_sanitize_json(asdict(self)))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Isp3dOverlaySequence:
        """Deserialize sequence from dictionary."""
        fsp_raw = d.get("fsp")
        return cls(
            fsp=None if fsp_raw is None else Fsp3dPlaneSpec.from_dict(fsp_raw),
            frames=tuple(Isp3dOverlayFrame.from_dict(f) for f in d["frames"]),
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
    hub_arr, head_arr = (
        np.asarray(hub_pos_m, dtype=np.float64),
        np.asarray(head_pos_m, dtype=np.float64),
    )
    if t_arr.ndim != 1 or not bool(np.all(np.isfinite(t_arr))):
        raise ValueError("times_s must be a finite 1-D array")
    n = t_arr.shape[0]
    if n > 1 and not bool(np.all(np.diff(t_arr) > 0.0)):
        raise ValueError("times_s must be strictly increasing")
    for name, arr in (("hub_pos_m", hub_arr), ("head_pos_m", head_arr)):
        if arr.shape != (n, 3) or not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"{name} must be a finite ({n}, 3) array")
    forces = (
        None
        if net_club_forces_n is None
        else np.asarray(net_club_forces_n, dtype=np.float64)
    )
    if forces is not None and forces.shape != (n, 3):
        raise ValueError(f"net_club_forces_n must have shape ({n}, 3)")
    return t_arr, hub_arr, head_arr, forces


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
    """Build FSP, ISP evolution, and signed MacKenzie force overlays from swing data."""
    t_arr, hub_arr, head_arr, forces = _validate_inputs(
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
    hub_vel = (
        np.zeros((1, 3))
        if n == 1
        else np.asarray(np.gradient(hub_arr, t_arr, axis=0), dtype=np.float64)
    )
    head_vel = (
        np.zeros((1, 3))
        if n == 1
        else np.asarray(np.gradient(head_arr, t_arr, axis=0), dtype=np.float64)
    )
    isp_states = compute_isp_sequence(hub_arr, head_arr, hub_vel, head_vel)
    fsp_spec: Fsp3dPlaneSpec | None = None
    if n >= 3:
        t_imp = (
            float(impact_time_s)
            if impact_time_s is not None and math.isfinite(impact_time_s)
            else float(t_arr[int(np.argmax(np.linalg.norm(head_vel, axis=1)))])
        )
        fsp = fit_functional_swing_plane(head_arr, t_arr, t_imp)
        fsp_spec = Fsp3dPlaneSpec(
            _v3(fsp.origin), _v3(fsp.normal), _v3(fsp.in_plane_x), _v3(fsp.in_plane_y)
        )
    frames = tuple(
        Isp3dOverlayFrame(
            float(t_arr[i]),
            _v3(st.hub_position_m),
            _v3(st.head_position_m),
            _v3(st.shaft_axis_s),
            _v3(st.sweep_tangent_t),
            _v3(st.normal_n),
            st.valid,
            None
            if forces is None
            else decompose_mackenzie_force(
                forces[i],
                st.shaft_axis_s,
                st.sweep_tangent_t,
                st.normal_n,
                valid=st.valid,
            ),
        )
        for i, st in enumerate(isp_states)
    )
    return Isp3dOverlaySequence(
        fsp_spec,
        frames,
        show_isp_planes=show_isp_planes,
        show_mackenzie_forces=show_mackenzie_forces,
    )


def _append_oriented_geom(
    scene: mujoco.MjvScene,
    geom_type: int,
    size: Sequence[float],
    pos: Vec3,
    axes_cols: tuple[Vec3, Vec3, Vec3],
    rgba: Rgba,
) -> bool:
    """Append one oriented box or cylinder geom into ``scene``."""
    if scene.ngeom >= scene.maxgeom:
        return False
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        geom_type,
        np.asarray(size, dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.column_stack(axes_cols).astype(np.float64).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1
    return True


def _append_connectors(
    scene: mujoco.MjvScene,
    geom_type: int,
    width: float,
    segments: Sequence[tuple[Arr, Arr, Rgba]],
) -> tuple[int, int]:
    """Append connector geoms for non-degenerate ``(p0, p1, rgba)`` items."""
    added = dropped = 0
    for p0, p1, rgba in segments:
        if float(np.linalg.norm(p1 - p0)) < _MIN_ARROW_LEN_M:
            continue
        ok = _append_connector(scene, geom_type, width, p0, p1, rgba)
        added, dropped = added + int(ok), dropped + int(not ok)
    return added, dropped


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
        raise IndexError(
            f"frame_index {frame_index} out of range for {len(sequence.frames)} frames"
        )
    planes = sequence.show_isp_planes if show_isp_planes is None else show_isp_planes
    forces = (
        sequence.show_mackenzie_forces
        if show_mackenzie_forces is None
        else show_mackenzie_forces
    )
    added = dropped = 0
    frame = sequence.frames[frame_index]
    if planes and sequence.fsp is not None:
        fsp = sequence.fsp
        ok = _append_oriented_geom(
            scene,
            int(mujoco.mjtGeom.mjGEOM_BOX),
            (fsp.half_extent_m, fsp.half_extent_m, 0.002),
            fsp.origin_m,
            (fsp.in_plane_x, fsp.in_plane_y, fsp.normal_n),
            fsp.rgba,
        )
        added, dropped = added + int(ok), dropped + int(not ok)
    if planes and frame.valid:
        ok = _append_oriented_geom(
            scene,
            int(mujoco.mjtGeom.mjGEOM_CYLINDER),
            (sequence.disc_radius_m, 0.002, 0.0),
            frame.hub_m,
            (frame.shaft_s, frame.tangent_t, frame.normal_n),
            _ISP_DISC_RGBA,
        )
        added, dropped = added + int(ok), dropped + int(not ok)
        hub, head = np.asarray(frame.hub_m), np.asarray(frame.head_m)
        t_tip = hub + sequence.disc_radius_m * np.asarray(frame.tangent_t)
        cap_t = int(mujoco.mjtGeom.mjGEOM_CAPSULE)
        a_e, d_e = _append_connectors(
            scene,
            cap_t,
            0.008,
            ((hub, head, _SHAFT_EDGE_RGBA), (hub, t_tip, _TANGENT_EDGE_RGBA)),
        )
        start = max(1, frame_index - _MAX_RIBBON_SEGMENTS + 1)
        ribbon = [
            (
                np.asarray(sequence.frames[i - 1].head_m),
                np.asarray(sequence.frames[i].head_m),
                _RIBBON_RGBA,
            )
            for i in range(start, frame_index + 1)
            if sequence.frames[i - 1].valid and sequence.frames[i].valid
        ]
        a_r, d_r = _append_connectors(
            scene, cap_t, 2.0 * sequence.ribbon_half_width_m, ribbon
        )
        added, dropped = added + a_e + a_r, dropped + d_e + d_r
    decomp = frame.mackenzie_force
    if forces and frame.valid and decomp is not None and decomp.valid:
        hub, scale = (
            np.asarray(frame.hub_m, dtype=np.float64),
            float(sequence.force_scale_m_per_n),
        )
        arrows = [
            (hub, hub + float(val) * scale * np.asarray(ax, dtype=np.float64), col)
            for val, ax, col in (
                (decomp.f_shaft_n, frame.shaft_s, _FORCE_COLS[0]),
                (decomp.f_tangent_n, frame.tangent_t, _FORCE_COLS[1]),
                (decomp.f_normal_n, frame.normal_n, _FORCE_COLS[2]),
            )
        ]
        a_m, d_m = _append_connectors(
            scene, int(mujoco.mjtGeom.mjGEOM_ARROW), 0.016, arrows
        )
        added, dropped = added + a_m, dropped + d_m
    return SceneGlyphReceipt(added=added, dropped=dropped)
