"""Unit tests for ISP mesh builders and SwingPlaneTab mode integration (#16021)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.shared.python.dashboard.advanced_analysis import SwingPlaneTab
from src.shared.python.visualization import isp_mesh_builders as imb
from src.shared.python.visualization.fsp_renderer import FspRenderConfig

pytestmark = pytest.mark.unit


class _MockViewport:
    """Minimal viewport double for FspRenderer delegation checks."""

    def __init__(self) -> None:
        """Initialize recorded mesh lists."""
        self.added, self.removed = [], []

    def add_mesh(self, v: Any, f: Any, *, color: Any, alpha: float) -> Any:
        """Record an added mesh and return a handle."""
        self.added.append((v, f, color, alpha))
        return len(self.added)

    def remove_mesh(self, handle: object) -> None:
        """Record a removed mesh handle."""
        self.removed.append(handle)


class _MockRecorder:
    """Minimal recorder double providing synthetic club-head positions."""

    def get_time_series(self, key: str) -> tuple[np.ndarray, np.ndarray | None]:
        """Return club_head_position series or empty data."""
        t = np.linspace(0.0, 0.8, 30)
        p = np.column_stack([np.cos(t), np.sin(t), 0.4 * t + 0.5])
        return (t, p) if key == "club_head_position" else (np.array([]), None)


def _ok(m: imb.MeshGeometry) -> None:
    """Verify structural invariants on a MeshGeometry instance."""
    v, f, n = m.vertices, m.faces, m.normals
    assert v.ndim == 2 and v.shape[1] == 3 and v.dtype == np.float64
    assert f.ndim == 2 and f.shape[1] == 3 and f.dtype == np.int32
    assert np.all(np.isfinite(v)) and np.all(f >= 0) and np.all(f < len(v))
    assert n.shape == v.shape and np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-6)


def test_builders_and_tab(qtbot: Any) -> None:
    """Builders, helper dispatch, and SwingPlaneTab satisfy all #16021 invariants."""
    assert len(list(imb.IspVisualMode)) == 5
    tri = np.array([[0, 1, 2]], np.int32)
    mesh = imb.MeshGeometry(np.zeros((3, 3)), tri, np.tile([0, 0, 1], (3, 1)))
    with pytest.raises(FrozenInstanceError):
        mesh.colors = None  # type: ignore[misc]
    with pytest.raises(ValueError):
        imb.MeshGeometry(np.zeros((3, 2)), tri, np.zeros((3, 3)))
    hub, s, t = np.array([1.0, -0.5, 1.2]), np.array([1, 0, 0]), np.array([0, 0.6, 0.8])
    n = np.cross(s, t)
    disc = imb.build_isp_disc_mesh(hub, s, t, n, radius_m=0.75, segments=24)
    _ok(disc)
    assert disc.vertices.shape == (25, 3) and disc.faces.shape == (24, 3)
    assert np.allclose((disc.vertices - hub) @ n, 0.0, atol=1e-9)
    t0 = disc.vertices[disc.faces[0]]
    assert float(np.dot(np.cross(t0[1] - t0[0], t0[2] - t0[0]), n)) > 0.0
    wedge = imb.build_isp_wedge_arc_mesh(hub, s, t, n, radius_m=0.9, half_angle_deg=35)
    _ok(wedge)
    assert wedge.vertices.shape == (18, 3) and wedge.faces.shape == (16, 3)
    dirs, s35 = (wedge.vertices[1:] - hub) / 0.9, np.sin(np.deg2rad(35.0))
    assert float(np.dot(dirs[0], t)) == pytest.approx(-s35, abs=1e-7)
    assert float(np.dot(dirs[-1], t)) == pytest.approx(s35, abs=1e-7)
    with pytest.raises(ValueError):
        imb.build_isp_disc_mesh(hub, s, t, n, radius_m=0.0)
    with pytest.raises(ValueError):
        imb.build_isp_wedge_arc_mesh(hub, s, t, n, half_angle_deg=0.0)
    ts = np.array([0.00, 0.01, 0.02, 0.03, 0.15, 0.16, 0.17, 0.18, 0.19])
    hubs = np.column_stack([ts * 2.0, np.zeros(9), np.ones(9)])
    nrm, tgt = np.tile([0, 0, 1], (9, 1)), np.tile([1, 0, 0], (9, 1))
    mask = [True, True, False, True, True, True, True, True, True]
    strips = imb.build_gap_aware_ribbon_meshes(ts, hubs, nrm, tgt, mask, max_gap_s=0.05)
    assert len(strips) == 2 and strips[0].vertices.shape == (4, 3)
    assert strips[1].vertices.shape == (10, 3) and all(_ok(x) is None for x in strips)
    t2, ang = np.linspace(0.0, 0.04, 5), np.linspace(0.0, np.pi / 2.0, 5)
    n2 = np.column_stack([np.zeros(5), np.cos(ang), np.sin(ang)])
    h2 = np.column_stack([t2, np.zeros(5), np.zeros(5)])
    tw = imb.build_gap_aware_ribbon_meshes(t2, h2, n2, tgt[:5], np.ones(5, bool))
    v = tw[0].vertices
    e0, e1 = v[1] - v[0], v[-1] - v[-2]
    assert len(tw) == 1 and float(np.dot(e0, e1)) == pytest.approx(0, abs=1e-7)
    r0 = imb.build_gap_aware_ribbon_meshes(ts[:2], hubs[:2], nrm[:2], tgt[:2], [1, 0])
    assert r0 == ()
    hub2, (ax_s, ax_t, ax_n) = np.array([0.5, 0.5, 1.0]), np.eye(3)
    fc = {"s": 100, "t": -40}
    ar = imb.build_mackenzie_force_arrow_meshes(hub2, ax_s, ax_t, ax_n, fc)
    assert set(ar) == {"s", "t"} and all(_ok(m) is None for m in ar.values())
    assert float(np.max((ar["s"].vertices - hub2) @ ax_s)) == pytest.approx(0.5)
    assert float(np.min((ar["t"].vertices - hub2) @ ax_t)) == pytest.approx(-0.2)
    vec = imb.build_mackenzie_force_arrow_meshes(hub2, ax_s, ax_t, ax_n, [20, 10, -30])
    assert set(vec) == {"s", "t", "n"}
    helper = imb.IspTabRenderHelper(fsp_config=FspRenderConfig(alpha=0.45))
    t_s, pos = _MockRecorder().get_time_series("club_head_position")
    sc = helper.build_scene_from_trajectory(t_s, pos, np.zeros(3), [0, 0, 1])
    for mode in imb.IspVisualMode:
        helper.set_mode(mode.value)
        meshes = helper.build_meshes(sc)
        assert len(meshes) >= 1 and all(_ok(m) is None for m in meshes.values())
    vp, pl = _MockViewport(), SimpleNamespace(normal=[0, 0, 1], centroid=[0, 0, 1])
    assert helper.render_fsp_overlay(vp, SimpleNamespace(plane=pl)) is not None
    assert vp.added[0][3] == pytest.approx(0.45)
    helper.clear_fsp_overlay(vp)
    assert len(vp.removed) == 1
    tab = SwingPlaneTab(_MockRecorder())
    qtbot.addWidget(tab)
    assert tab.isp_visual_mode == imb.IspVisualMode.FSP_OVERLAY and tab.ax3d.collections
    for mode in imb.IspVisualMode:
        tab.set_isp_visual_mode(mode)
        assert tab.isp_visual_mode == mode and len(tab.ax3d.collections) > 0
    tab.set_isp_scene_data(sc)
    tab.set_isp_visual_mode(imb.IspVisualMode.FORCE_ARROWS)
    assert len(tab.ax3d.collections) > 1
