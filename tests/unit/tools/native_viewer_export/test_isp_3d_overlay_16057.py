"""Unit tests for 3D MuJoCo ISP, FSP, and MacKenzie net-force overlays (#16057)."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from src.tools.native_viewer_export import request_schema as rs
from src.tools.native_viewer_export.backends._scene_overlays import apply_scene_overlays
from src.tools.native_viewer_export.isp_3d_overlay import (
    Fsp3dPlaneSpec,
    Isp3dOverlayFrame,
    Isp3dOverlaySequence,
    append_isp_overlays_to_mujoco_scene,
    build_isp_3d_overlay_sequence,
)

pytestmark = pytest.mark.unit


def _make_empty_scene(maxgeom: int = 200) -> mujoco.MjvScene:
    """Create a minimal MuJoCo MjvScene with ``maxgeom`` pre-allocated slots."""
    model = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
    return mujoco.MjvScene(model, maxgeom=maxgeom)


def _planar_swing_data(
    n_frames: int = 15, *, stall_index: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a synthetic planar golf-swing trajectory and net club forces."""
    times = np.linspace(0.0, 0.28, n_frames)
    angles = np.linspace(-math.pi / 3.0, math.pi / 3.0, n_frames)
    zeros = np.zeros(n_frames)
    ones = np.ones(n_frames)
    hub = np.column_stack([0.2 * np.sin(angles), zeros, 1.1 - 0.05 * np.cos(angles)])
    head = hub + np.column_stack([np.sin(angles), 0.25 * ones, -np.cos(angles)])
    if stall_index is not None:
        head[stall_index] = hub[stall_index]
    forces = np.column_stack(
        [120.0 * np.cos(angles), -40.0 * ones, 80.0 * np.sin(angles)]
    )
    return times, hub, head, forces


def test_build_isp_3d_overlay_sequence_computes_fsp_isp_and_mackenzie() -> None:
    """build_isp_3d_overlay_sequence populates FSP, ISP triads, and MacKenzie forces."""
    times, hub, head, forces = _planar_swing_data()
    seq = build_isp_3d_overlay_sequence(
        times,
        hub,
        head,
        net_club_forces_n=forces,
        impact_time_s=float(times[len(times) // 2]),
    )
    assert isinstance(seq, Isp3dOverlaySequence)
    assert isinstance(seq.fsp, Fsp3dPlaneSpec)
    assert len(seq.frames) == len(times)

    mid = seq.frames[len(times) // 2]
    assert isinstance(mid, Isp3dOverlayFrame)
    assert mid.valid is True
    assert mid.mackenzie_force is not None
    assert mid.mackenzie_force.valid is True

    s, t, n = (
        np.asarray(mid.shaft_s),
        np.asarray(mid.tangent_t),
        np.asarray(mid.normal_n),
    )
    for vec in (s, t, n):
        assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)
    assert abs(float(np.dot(s, t))) < 1e-5 and abs(float(np.dot(s, n))) < 1e-5

    f_mid = forces[len(times) // 2]
    assert math.isclose(
        mid.mackenzie_force.f_shaft_n, float(np.dot(f_mid, s)), rel_tol=1e-5
    )
    assert math.isclose(
        mid.mackenzie_force.f_tangent_n, float(np.dot(f_mid, t)), rel_tol=1e-5
    )
    assert math.isclose(
        mid.mackenzie_force.f_normal_n, float(np.dot(f_mid, n)), rel_tol=1e-5
    )


def test_build_isp_3d_overlay_sequence_validates_force_shape() -> None:
    """Mismatched net_club_forces_n shape raises ValueError."""
    times, hub, head, _ = _planar_swing_data(n_frames=6)
    with pytest.raises(ValueError, match="net_club_forces_n"):
        build_isp_3d_overlay_sequence(
            times, hub, head, net_club_forces_n=np.zeros((3, 3))
        )


def _count_type(scene: mujoco.MjvScene, geom_type: mujoco.mjtGeom) -> int:
    """Count geoms of ``geom_type`` currently populated in ``scene``."""
    target = int(geom_type)
    return sum(1 for i in range(scene.ngeom) if int(scene.geoms[i].type) == target)


def test_append_isp_overlays_renders_fsp_disc_ribbon_and_arrows() -> None:
    """append_isp_overlays_to_mujoco_scene emits box, cylinder, capsules, and arrows."""
    times, hub, head, forces = _planar_swing_data(n_frames=10)
    seq = build_isp_3d_overlay_sequence(times, hub, head, net_club_forces_n=forces)
    scene = _make_empty_scene(maxgeom=256)
    receipt = append_isp_overlays_to_mujoco_scene(scene, seq, frame_index=6)
    assert receipt.added == scene.ngeom and receipt.dropped == 0
    assert _count_type(scene, mujoco.mjtGeom.mjGEOM_BOX) == 1
    assert _count_type(scene, mujoco.mjtGeom.mjGEOM_CYLINDER) == 1
    assert _count_type(scene, mujoco.mjtGeom.mjGEOM_ARROW) == 3
    assert _count_type(scene, mujoco.mjtGeom.mjGEOM_CAPSULE) >= 5


def test_append_isp_overlays_breaks_ribbon_and_respects_maxgeom() -> None:
    """Invalid interior frames break the ribbon trail and maxgeom caps scene writes."""
    t_ok, h_ok, hd_ok, f_ok = _planar_swing_data(n_frames=10)
    seq_ok = build_isp_3d_overlay_sequence(t_ok, h_ok, hd_ok, net_club_forces_n=f_ok)
    scene_ok = _make_empty_scene(maxgeom=256)
    append_isp_overlays_to_mujoco_scene(scene_ok, seq_ok, frame_index=8)

    t_gap, h_gap, hd_gap, _ = _planar_swing_data(n_frames=10, stall_index=4)
    seq_gap = build_isp_3d_overlay_sequence(t_gap, h_gap, hd_gap)
    assert seq_gap.frames[4].valid is False
    scene_gap = _make_empty_scene(maxgeom=256)
    append_isp_overlays_to_mujoco_scene(scene_gap, seq_gap, frame_index=8)
    cap = mujoco.mjtGeom.mjGEOM_CAPSULE
    assert _count_type(scene_gap, cap) == _count_type(scene_ok, cap) - 2

    scene_tight = _make_empty_scene(maxgeom=3)
    receipt = append_isp_overlays_to_mujoco_scene(scene_tight, seq_ok, frame_index=5)
    assert scene_tight.ngeom == 3 and receipt.added == 3 and receipt.dropped > 0


def test_apply_scene_overlays_isp_hook_is_opt_in() -> None:
    """apply_scene_overlays preserves default behavior when isp_overlay is None."""
    model = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
    scene_default = mujoco.MjvScene(model, maxgeom=128)
    apply_scene_overlays(model, scene_default, 0, None, None, None)
    assert scene_default.ngeom == 0

    times, hub, head, forces = _planar_swing_data(n_frames=6)
    seq = build_isp_3d_overlay_sequence(times, hub, head, net_club_forces_n=forces)
    scene_isp = mujoco.MjvScene(model, maxgeom=128)
    apply_scene_overlays(model, scene_isp, 3, None, None, None, isp_overlay=seq)
    assert scene_isp.ngeom > 0


def test_request_schema_isp_overlay_options_defaults_and_override() -> None:
    """request_schema exposes show_isp_planes and show_mackenzie_forces defaulting to False."""
    defaults = rs.extract_isp_overlay_options(None)
    assert not defaults.show_isp_planes and not defaults.show_mackenzie_forces
    opts = {"options": {"show_isp_planes": True, "show_mackenzie_forces": True}}
    enabled = rs.extract_isp_overlay_options(opts)
    assert enabled.show_isp_planes and enabled.show_mackenzie_forces
