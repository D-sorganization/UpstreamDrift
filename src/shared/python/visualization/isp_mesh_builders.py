"""Pure-Python Instantaneous Swing Plane (ISP) mesh builders (#16021)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.biomechanics.isp_scene_schema import IspSceneV1
from src.shared.python.visualization.fsp_renderer import FspRenderConfig, FspRenderer

_EPS = 1e-12
_AX_COL = {"s": (0.9, 0.2, 0.2), "t": (0.2, 0.8, 0.3), "n": (0.2, 0.5, 0.9)}


class IspVisualMode(str, Enum):
    """Supported ISP 3D visualization modes."""

    DISC = "disc"
    WEDGE_ARC = "wedge_arc"
    TRANSVERSE_RIBBON = "transverse_ribbon"
    FORCE_ARROWS = "force_arrows"
    FSP_OVERLAY = "fsp_overlay"


@dataclass(frozen=True)
class MeshGeometry:
    """Immutable triangular mesh container with validated array shapes."""

    vertices: NDArray[np.float64]
    faces: NDArray[np.int32]
    normals: NDArray[np.float64]
    colors: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        """Validate vertex, face, normal, and optional color array shapes."""
        v = np.asarray(self.vertices, dtype=np.float64)
        f = np.asarray(self.faces, dtype=np.int32)
        n = np.asarray(self.normals, dtype=np.float64)
        ok = v.ndim == 2 and v.shape[1] == 3 and f.ndim == 2 and f.shape[1] == 3
        if not ok or n.shape != v.shape:
            raise ValueError("Invalid mesh array shapes")
        if len(v) and len(f) and (int(f.min()) < 0 or int(f.max()) >= len(v)):
            raise ValueError("face indices out of bounds")
        for k, val in (("vertices", v), ("faces", f), ("normals", n)):
            object.__setattr__(self, k, val)
        if self.colors is not None:
            c = np.asarray(self.colors, dtype=np.float64)
            if c.ndim != 2 or c.shape[0] != len(v) or c.shape[1] not in (3, 4):
                raise ValueError("colors must have shape (V, 3|4)")
            object.__setattr__(self, "colors", c)


def _vec3(vec: Any, name: str, unit: bool = False) -> NDArray[np.float64]:
    """Validate a finite 3-vector and optionally normalize it."""
    arr = np.asarray(vec, dtype=np.float64)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 3-vector")
    if not unit:
        return arr
    norm = float(np.linalg.norm(arr))
    if norm <= _EPS:
        raise ValueError(f"{name} must be non-zero")
    return arr / norm


def _basis(ax: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return orthonormal vectors (u, v) orthogonal to *ax*."""
    seed = np.zeros(3)
    seed[int(np.argmin(np.abs(ax)))] = 1.0
    u = seed - float(np.dot(seed, ax)) * ax
    u /= float(np.linalg.norm(u))
    v = np.cross(ax, u).astype(np.float64)
    return u, v / max(float(np.linalg.norm(v)), _EPS)


def _fan(
    hub: Any, s: Any, t: Any, n: Any, r: float, ang: NDArray[Any], closed: bool
) -> MeshGeometry:
    """Build a planar triangle fan in (s, t) centered at *hub*."""
    if r <= 0.0 or not math.isfinite(r):
        raise ValueError("radius_m must be finite and > 0")
    hv, sh = _vec3(hub, "hub"), _vec3(s, "s", True)
    th, nh = _vec3(t, "t", True), _vec3(n, "n", True)
    ring = hv + r * (np.cos(ang)[:, None] * sh + np.sin(ang)[:, None] * th)
    verts = np.vstack([hv[None, :], ring]).astype(np.float64)
    nf = len(ang) if closed else len(ang) - 1
    idx = np.arange(nf, dtype=np.int32)
    nxt = ((idx + 1) % nf) + 1 if closed else idx + 2
    faces = np.column_stack([np.zeros(nf, dtype=np.int32), idx + 1, nxt])
    if float(np.dot(np.cross(sh, th), nh)) < 0.0:
        faces = faces[:, [0, 2, 1]].copy()
    return MeshGeometry(verts, faces, np.tile(nh, (len(verts), 1)))


def build_isp_disc_mesh(
    hub: Any, s: Any, t: Any, n: Any, *, radius_m: float = 0.8, segments: int = 24
) -> MeshGeometry:
    """Build a planar circular disc mesh centered at *hub* in (s, t)."""
    if segments < 3:
        raise ValueError("segments must be >= 3")
    ang = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    return _fan(hub, s, t, n, radius_m, ang, True)


def build_isp_wedge_arc_mesh(
    hub: Any,
    s: Any,
    t: Any,
    n: Any,
    *,
    radius_m: float = 0.8,
    half_angle_deg: float = 35.0,
    segments: int = 16,
) -> MeshGeometry:
    """Build a circular sector mesh spanning +/- *half_angle_deg* around *s*."""
    bad = half_angle_deg <= 0.0 or half_angle_deg > 180.0
    if bad or not math.isfinite(half_angle_deg) or segments < 1:
        raise ValueError("half_angle_deg must be in (0, 180] and segments >= 1")
    hr = math.radians(half_angle_deg)
    return _fan(hub, s, t, n, radius_m, np.linspace(-hr, hr, segments + 1), False)


def build_gap_aware_ribbon_meshes(
    times_s: Any,
    hubs: Any,
    normals: Any,
    tangents: Any,
    valid_mask: Any,
    *,
    half_width_m: float = 0.15,
    max_gap_s: float = 0.05,
) -> tuple[MeshGeometry, ...]:
    """Build twist-preserving ribbon strips split across invalid frames or gaps."""
    if half_width_m <= 0.0 or max_gap_s <= 0.0:
        raise ValueError("half_width_m and max_gap_s must be > 0")
    t, h, n, tg = (np.asarray(x, float) for x in (times_s, hubs, normals, tangents))
    mask, np_ = np.asarray(valid_mask, bool), len(t)
    ok_n = t.ndim == 1 and mask.shape == (np_,)
    if not ok_n or any(a.shape != (np_, 3) for a in (h, n, tg)):
        raise ValueError("ribbon array lengths and shapes must match")
    runs, start = [], None
    for i, ok in enumerate(mask):
        gap = start is not None and not (0.0 <= float(t[i] - t[i - 1]) <= max_gap_s)
        if not ok or gap:
            if start is not None and i - start >= 2:
                runs.append((start, i))
            start = i if ok else None
        elif start is None:
            start = i
    if start is not None and np_ - start >= 2:
        runs.append((start, np_))
    strips: list[MeshGeometry] = []
    for a, b in runs:
        m = b - a
        ns, tgs = n[a:b], tg[a:b]
        n_n = np.linalg.norm(ns, axis=1, keepdims=True)
        t_n = np.linalg.norm(tgs, axis=1, keepdims=True)
        if np.any(n_n <= _EPS) or np.any(t_n <= _EPS) or not np.all(np.isfinite(ns)):
            raise ValueError("ribbon normals and tangents must be finite and non-zero")
        nh, th = ns / n_n, tgs / t_n
        bn = np.cross(nh, th)
        bl = np.linalg.norm(bn, axis=1, keepdims=True)
        bn = np.where(bl > _EPS, bn / np.maximum(bl, _EPS), _basis(nh[0])[0])
        verts = np.empty((2 * m, 3))
        verts[0::2] = h[a:b] - half_width_m * bn
        verts[1::2] = h[a:b] + half_width_m * bn
        ki = np.arange(m - 1, dtype=np.int32)
        faces = np.empty((2 * (m - 1), 3), dtype=np.int32)
        faces[0::2] = np.column_stack([2 * ki, 2 * ki + 1, 2 * ki + 2])
        faces[1::2] = np.column_stack([2 * ki + 1, 2 * ki + 3, 2 * ki + 2])
        strips.append(MeshGeometry(verts, faces, np.repeat(nh, 2, axis=0)))
    return tuple(strips)


def build_mackenzie_force_arrow_meshes(
    hub: Any,
    s: Any,
    t: Any,
    n: Any,
    force_components_n: Mapping[str, float] | Sequence[float] | NDArray[np.float64],
    *,
    scale_m_per_n: float = 0.005,
) -> dict[str, MeshGeometry]:
    """Build signed 3D arrow meshes along (s, t, n) anchored at *hub*."""
    if scale_m_per_n <= 0.0 or not math.isfinite(scale_m_per_n):
        raise ValueError("scale_m_per_n must be finite and > 0")
    hv = _vec3(hub, "hub")
    if isinstance(force_components_n, Mapping):
        comps = {k: float(force_components_n.get(k, 0.0)) for k in ("s", "t", "n")}
    else:
        fv = _vec3(force_components_n, "force_components_n")
        comps = {"s": float(fv[0]), "t": float(fv[1]), "n": float(fv[2])}
    fl: list[list[int]] = []
    for i in range(4):
        a, b = 1 + i, 1 + (i + 1) % 4
        fl += [[0, b, a], [a, b, b + 4], [a, b + 4, a + 4]]
        fl += [[a + 4, b + 4, b + 8], [a + 4, b + 8, a + 8], [a + 8, b + 8, 13]]
    faces, out = np.asarray(fl, dtype=np.int32), {}
    for ax, raw in (("s", s), ("t", t), ("n", n)):
        av, mag = _vec3(raw, ax, True), comps[ax]
        if not math.isfinite(mag):
            raise ValueError(f"force component '{ax}' must be finite")
        ln = abs(mag) * scale_m_per_n
        if ln <= _EPS:
            continue
        d = av if mag >= 0.0 else -av
        sl, sr, (u, v) = 0.75 * ln, min(0.012, 0.05 * ln), _basis(d)
        ring = np.vstack([u, v, -u, -v])
        cn = (ring + 0.35 * d) / np.linalg.norm(ring + 0.35 * d, axis=1, keepdims=True)
        p, tip = hv + sl * d, (hv + ln * d)[None, :]
        ps, ph = p + sr * ring, p + 2.2 * sr * ring
        pts = np.vstack([hv[None, :], hv + sr * ring, ps, ph, tip])
        norms = np.vstack([-d[None, :], ring, ring, cn, d[None, :]])
        out[ax] = MeshGeometry(pts, faces, norms, np.tile(_AX_COL[ax], (14, 1)))
    return out


def scene_from_isp_scene_v1(
    scene: IspSceneV1 | Mapping[str, Any], *, frame_index: int | None = None
) -> dict[str, Any]:
    """Convert a validated ``isp_scene.v1`` record into a helper render scene.

    The mapping carries per-frame ribbon inputs plus an anchor triad from
    *frame_index* (default: last valid frame). ``force_components_n`` is
    emitted only when the anchor frame carries a real MacKenzie
    decomposition, so force-arrow mode never renders invented magnitudes.
    """
    if isinstance(scene, Mapping):
        scene = IspSceneV1.from_dict(scene)
    elif not isinstance(scene, IspSceneV1):
        raise TypeError("scene must be an IspSceneV1 instance or mapping")
    frames = scene.frames
    if not frames:
        raise ValueError("scene must contain at least one frame")
    if frame_index is None:
        anchor = next((f for f in reversed(frames) if f.valid), None)
        if anchor is None:
            raise ValueError("scene has no valid frames")
    else:
        if not 0 <= frame_index < len(frames):
            raise ValueError(
                f"frame_index {frame_index} out of range for {len(frames)} frames"
            )
        anchor = frames[frame_index]
        if not anchor.valid:
            raise ValueError(
                f"frame_index {frame_index} selects a frame that is not valid"
            )
    out: dict[str, Any] = {
        "times_s": np.array([f.t_s for f in frames], dtype=float),
        "hubs": np.array([f.hub_m for f in frames], dtype=float),
        "normals": np.array([f.normal_n for f in frames], dtype=float),
        "tangents": np.array([f.tangent_t for f in frames], dtype=float),
        "valid_mask": np.array([f.valid for f in frames], dtype=bool),
        "hub": np.array(anchor.hub_m, dtype=float),
        "s": np.array(anchor.shaft_s, dtype=float),
        "t": np.array(anchor.tangent_t, dtype=float),
        "n": np.array(anchor.normal_n, dtype=float),
    }
    mf = anchor.mackenzie_force
    if mf is not None:
        out["force_components_n"] = {
            "s": mf.f_shaft_n,
            "t": mf.f_tangent_n,
            "n": mf.f_normal_n,
        }
    if scene.fsp is not None:
        out["plane"] = {
            "centroid": np.array(scene.fsp.origin_m, dtype=float),
            "normal": np.array(scene.fsp.normal_n, dtype=float),
        }
        out["mean_deviation"] = float(scene.fsp.rmse_m)
    return out


def _kw(sd: Mapping[str, Any], *keys: str) -> dict[str, Any]:
    """Extract optional scalar keyword overrides from an isp_scene mapping."""
    return {k: sd[k] for k in keys if k in sd}


@dataclass
class IspTabRenderHelper:
    """Headless-safe helper linking ISP mode selection, builders, and FspRenderer."""

    mode: IspVisualMode = IspVisualMode.FSP_OVERLAY
    fsp_config: FspRenderConfig = field(default_factory=FspRenderConfig)
    fsp_renderer: FspRenderer = field(init=False)

    def __post_init__(self) -> None:
        """Initialize the underlying FspRenderer with *fsp_config*."""
        self.set_mode(self.mode)
        self.fsp_renderer = FspRenderer(self.fsp_config)

    def set_mode(self, mode: IspVisualMode | str) -> IspVisualMode:
        """Validate, update, and return the active visual mode."""
        val = mode if isinstance(mode, IspVisualMode) else str(mode).strip().lower()
        self.mode = IspVisualMode(val)
        return self.mode

    def render_fsp_overlay(self, vp: Any, res: Any, mean_dev: float = 0.0) -> object:
        """Delegate translucent FSP square rendering to FspRenderer."""
        return self.fsp_renderer.render(vp, res, mean_deviation=mean_dev)

    def clear_fsp_overlay(self, vp: Any) -> None:
        """Remove any previously rendered FSP overlay from *vp*."""
        self.fsp_renderer.clear(vp)

    def build_meshes(self, sd: Mapping[str, Any]) -> dict[str, MeshGeometry]:
        """Dispatch mesh construction for the active mode from an isp_scene dict."""
        m = self.mode
        if m == IspVisualMode.TRANSVERSE_RIBBON:
            args = [
                sd[k] for k in ("times_s", "hubs", "normals", "tangents", "valid_mask")
            ]
            st = build_gap_aware_ribbon_meshes(
                *args, **_kw(sd, "half_width_m", "max_gap_s")
            )
            return {f"ribbon_{i}": s for i, s in enumerate(st)}
        h, s, t, n = sd["hub"], sd["s"], sd["t"], sd["n"]
        if m == IspVisualMode.DISC:
            dm = build_isp_disc_mesh(h, s, t, n, **_kw(sd, "radius_m", "segments"))
            return {"disc": dm}
        if m == IspVisualMode.WEDGE_ARC:
            kw = _kw(sd, "radius_m", "half_angle_deg", "segments")
            return {"wedge_arc": build_isp_wedge_arc_mesh(h, s, t, n, **kw)}
        if m == IspVisualMode.FORCE_ARROWS:
            fc, kw = sd.get("force_components_n", (0, 0, 0)), _kw(sd, "scale_m_per_n")
            return build_mackenzie_force_arrow_meshes(h, s, t, n, fc, **kw)
        src = sd["plane"] if isinstance(sd.get("plane"), Mapping) else sd
        c = _vec3(src.get("centroid", h), "centroid")
        nv = _vec3(src.get("normal", n), "normal", True)
        hs = float(sd.get("plane_size", self.fsp_config.plane_size))
        verts, faces = FspRenderer._build_square_mesh(nv, c, hs)
        rgb = self.fsp_renderer._pick_color(float(sd.get("mean_deviation", 0.0)))
        col = np.tile((*map(float, rgb[:3]), float(self.fsp_config.alpha)), (4, 1))
        fsp = MeshGeometry(verts, faces.astype(np.int32), np.tile(nv, (4, 1)), col)
        return {"fsp_overlay": fsp}

    def build_scene_from_trajectory(
        self, t: Any, p: Any, c: Any, n: Any
    ) -> dict[str, Any]:
        """Synthesize a trajectory-only isp_scene dict (carries no force data).

        Force arrows require a real MacKenzie decomposition supplied through
        :func:`scene_from_isp_scene_v1`; invented magnitudes are never drawn.
        """
        nh = _vec3(n, "normal", True)
        sh, th = _basis(nh)
        tg = np.gradient(p, axis=0) if len(p) >= 2 else np.tile(th, (len(p), 1))
        nm = np.linalg.norm(tg, axis=1, keepdims=True)
        tg = np.where(nm > _EPS, tg / np.maximum(nm, _EPS), th)
        ca, ts, hp = np.asarray(c, float), np.asarray(t, float), np.asarray(p, float)
        d: dict[str, Any] = {"hub": ca, "s": sh, "t": th, "n": nh}
        d.update(centroid=ca, normal=nh, times_s=ts, hubs=hp, tangents=tg)
        d.update(normals=np.tile(nh, (len(p), 1)), valid_mask=np.ones(len(p), bool))
        return d
