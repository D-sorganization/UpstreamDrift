"""Unit tests for 3D MuJoCo ISP, FSP, and MacKenzie net-force overlays (#16057)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from src.shared.python.force_overlay.glyphs import ForceTorqueFrame
from src.shared.python.motion_matching.same_input import InputBundle
from src.tools.native_viewer_export import request_schema as rs
from src.tools.native_viewer_export.backends import mujoco_worker
from src.tools.native_viewer_export.backends._scene_overlays import apply_scene_overlays
from src.tools.native_viewer_export.backends._subprocess import stage_job
from src.tools.native_viewer_export.backends._worker_job import WorkerJob
from src.tools.native_viewer_export.core import ExportSettings, SwingInput
from src.tools.native_viewer_export.isp_3d_overlay import (
    Fsp3dPlaneSpec,
    Isp3dOverlayFrame,
    Isp3dOverlaySequence,
    append_isp_overlays_to_mujoco_scene,
    build_isp_3d_overlay_sequence,
)
from src.tools.native_viewer_export.overlay_feed import OverlayFeed

pytestmark = pytest.mark.unit


def _make_empty_scene(maxgeom: int = 200) -> mujoco.MjvScene:
    model = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
    return mujoco.MjvScene(model, maxgeom=maxgeom)


def _planar_swing_data(
    n_frames: int = 15, *, stall_index: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    times = np.linspace(0.0, 0.28, n_frames)
    angles = np.linspace(-math.pi / 3.0, math.pi / 3.0, n_frames)
    zeros, ones = np.zeros(n_frames), np.ones(n_frames)
    hub = np.column_stack([0.2 * np.sin(angles), zeros, 1.1 - 0.05 * np.cos(angles)])
    head = hub + np.column_stack([np.sin(angles), 0.25 * ones, -np.cos(angles)])
    if stall_index is not None:
        head[stall_index] = hub[stall_index]
    forces = np.column_stack(
        [120.0 * np.cos(angles), -40.0 * ones, 80.0 * np.sin(angles)]
    )
    return times, hub, head, forces


def _count_type(scene: mujoco.MjvScene, geom_type: mujoco.mjtGeom) -> int:
    target = int(geom_type)
    return sum(1 for i in range(scene.ngeom) if int(scene.geoms[i].type) == target)


def test_build_isp_3d_overlay_sequence_computes_fsp_isp_and_mackenzie() -> None:
    times, hub, head, forces = _planar_swing_data()
    seq = build_isp_3d_overlay_sequence(
        times, hub, head, net_club_forces_n=forces, impact_time_s=float(times[7])
    )
    assert isinstance(seq, Isp3dOverlaySequence) and isinstance(seq.fsp, Fsp3dPlaneSpec)
    assert len(seq.frames) == len(times)
    mid = seq.frames[7]
    assert isinstance(mid, Isp3dOverlayFrame) and mid.valid
    assert mid.mackenzie_force is not None and mid.mackenzie_force.valid
    s, t, n = (
        np.asarray(mid.shaft_s),
        np.asarray(mid.tangent_t),
        np.asarray(mid.normal_n),
    )
    for vec in (s, t, n):
        assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)
    assert abs(float(np.dot(s, t))) < 1e-5 and abs(float(np.dot(s, n))) < 1e-5
    f_mid = forces[7]
    assert math.isclose(
        mid.mackenzie_force.f_shaft_n, float(np.dot(f_mid, s)), rel_tol=1e-5
    )
    assert math.isclose(
        mid.mackenzie_force.f_tangent_n, float(np.dot(f_mid, t)), rel_tol=1e-5
    )
    assert math.isclose(
        mid.mackenzie_force.f_normal_n, float(np.dot(f_mid, n)), rel_tol=1e-5
    )


def test_validate_inputs_rejects_bad_times_and_shapes() -> None:
    times, hub, head, _ = _planar_swing_data(n_frames=6)
    with pytest.raises(ValueError, match="net_club_forces_n"):
        build_isp_3d_overlay_sequence(
            times, hub, head, net_club_forces_n=np.zeros((3, 3))
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        build_isp_3d_overlay_sequence(np.zeros(6), hub, head)
    bad_t = times.copy()
    bad_t[0] = math.nan
    with pytest.raises(ValueError, match="times_s"):
        build_isp_3d_overlay_sequence(bad_t, hub, head)
    with pytest.raises(ValueError, match="hub_pos_m"):
        build_isp_3d_overlay_sequence(times, np.zeros((3, 3)), head)


def test_append_isp_overlays_renders_and_respects_toggles() -> None:
    times, hub, head, forces = _planar_swing_data(n_frames=10)
    seq = build_isp_3d_overlay_sequence(times, hub, head, net_club_forces_n=forces)
    scene = _make_empty_scene(maxgeom=256)
    receipt = append_isp_overlays_to_mujoco_scene(scene, seq, frame_index=6)
    assert receipt.added == scene.ngeom and receipt.dropped == 0
    assert _count_type(scene, mujoco.mjtGeom.mjGEOM_BOX) == 1
    assert _count_type(scene, mujoco.mjtGeom.mjGEOM_CYLINDER) == 1
    assert _count_type(scene, mujoco.mjtGeom.mjGEOM_ARROW) == 3
    assert _count_type(scene, mujoco.mjtGeom.mjGEOM_CAPSULE) >= 5

    no_planes = _make_empty_scene(maxgeom=64)
    append_isp_overlays_to_mujoco_scene(no_planes, seq, 6, show_isp_planes=False)
    assert _count_type(no_planes, mujoco.mjtGeom.mjGEOM_BOX) == 0
    assert _count_type(no_planes, mujoco.mjtGeom.mjGEOM_CYLINDER) == 0
    assert _count_type(no_planes, mujoco.mjtGeom.mjGEOM_ARROW) == 3

    no_forces = _make_empty_scene(maxgeom=64)
    append_isp_overlays_to_mujoco_scene(no_forces, seq, 6, show_mackenzie_forces=False)
    assert _count_type(no_forces, mujoco.mjtGeom.mjGEOM_ARROW) == 0
    assert _count_type(no_forces, mujoco.mjtGeom.mjGEOM_BOX) == 1

    with pytest.raises(IndexError):
        append_isp_overlays_to_mujoco_scene(no_forces, seq, frame_index=99)


def test_append_isp_overlays_breaks_ribbon_caps_window_and_maxgeom() -> None:
    t_ok, h_ok, hd_ok, f_ok = _planar_swing_data(n_frames=10)
    seq_ok = build_isp_3d_overlay_sequence(t_ok, h_ok, hd_ok, net_club_forces_n=f_ok)
    scene_ok = _make_empty_scene(maxgeom=256)
    append_isp_overlays_to_mujoco_scene(scene_ok, seq_ok, frame_index=8)

    t_gap, h_gap, hd_gap, _ = _planar_swing_data(n_frames=10, stall_index=4)
    seq_gap = build_isp_3d_overlay_sequence(t_gap, h_gap, hd_gap)
    assert not seq_gap.frames[4].valid
    scene_gap = _make_empty_scene(maxgeom=256)
    append_isp_overlays_to_mujoco_scene(scene_gap, seq_gap, frame_index=8)
    cap = mujoco.mjtGeom.mjGEOM_CAPSULE
    assert _count_type(scene_gap, cap) == _count_type(scene_ok, cap) - 2

    t_long, h_long, hd_long, _ = _planar_swing_data(n_frames=80)
    seq_long = build_isp_3d_overlay_sequence(t_long, h_long, hd_long)
    scene_long = _make_empty_scene(maxgeom=256)
    append_isp_overlays_to_mujoco_scene(scene_long, seq_long, frame_index=79)
    assert _count_type(scene_long, cap) == 62  # 2 triad edges + 60 capped ribbon segs

    scene_tight = _make_empty_scene(maxgeom=3)
    receipt = append_isp_overlays_to_mujoco_scene(scene_tight, seq_ok, frame_index=5)
    assert scene_tight.ngeom == 3 and receipt.added == 3 and receipt.dropped > 0


def test_apply_scene_overlays_isp_hook_is_opt_in() -> None:
    model = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
    scene_default = mujoco.MjvScene(model, maxgeom=128)
    apply_scene_overlays(model, scene_default, 0, None, None, None)
    assert scene_default.ngeom == 0

    times, hub, head, forces = _planar_swing_data(n_frames=6)
    seq = build_isp_3d_overlay_sequence(times, hub, head, net_club_forces_n=forces)
    scene_isp = mujoco.MjvScene(model, maxgeom=128)
    apply_scene_overlays(model, scene_isp, 3, None, None, None, isp_overlay=seq)
    assert scene_isp.ngeom > 0


def test_request_schema_accepts_isp_and_mackenzie_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    defaults = rs.extract_isp_overlay_options(None)
    assert not defaults.show_isp_planes and not defaults.show_mackenzie_forces
    enabled = rs.extract_isp_overlay_options(
        {"options": {"isp_overlay": True, "mackenzie_forces": True}}
    )
    assert enabled.show_isp_planes and enabled.show_mackenzie_forces
    bundle_p = tmp_path / "b.npz"
    bundle_p.write_bytes(b"")
    monkeypatch.setattr(rs, "allowed_roots", lambda: ((tmp_path,), tmp_path))
    validated = rs.validate(
        {
            "options": {
                "bundle": str(bundle_p),
                "out": str(tmp_path / "out"),
                "swing": "s",
                "isp_overlay": True,
                "mackenzie_forces": True,
            }
        }
    )
    assert (
        "--isp-overlay" in validated["argv"]
        and "--mackenzie-forces" in validated["argv"]
    )


def test_isp_sequence_roundtrip_and_worker_job_length_check(tmp_path: Path) -> None:
    times, hub, head, forces = _planar_swing_data(n_frames=6, stall_index=2)
    seq = build_isp_3d_overlay_sequence(times, hub, head, net_club_forces_n=forces)
    restored = Isp3dOverlaySequence.from_dict(json.loads(json.dumps(seq.to_dict())))
    assert len(restored.frames) == 6 and restored.fsp == seq.fsp
    assert restored.frames[2].mackenzie_force is not None
    assert math.isnan(restored.frames[2].mackenzie_force.f_shaft_n)

    isp_path = tmp_path / "isp.json"
    isp_path.write_text(
        json.dumps(seq.slice_indices([0, 2]).to_dict()), encoding="utf-8"
    )
    job = WorkerJob(
        "b",
        "q",
        [0, 2, 4],
        ["face_on"],
        64,
        64,
        [0.0, 0.0, 0.0],
        None,
        str(tmp_path),
        isp_overlay_path=str(isp_path),
    )
    with pytest.raises(ValueError, match="isp_overlay frames"):
        job.load_isp_overlay()


def test_mujoco_worker_end_to_end_renders_isp_fsp_mackenzie_geoms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xml = '<mujoco><worldbody><body name="b"><joint name="j" type="hinge"/><geom size="0.05"/></body></worldbody></mujoco>'
    q = np.zeros((5, 1), dtype=np.float64)
    bundle = InputBundle(
        spec_bytes=b'{"coordinate_order": ["j"]}',
        coordinate_order=("j",),
        dt_s=0.02,
        q0=q[0],
        v0=q[0],
        efforts=q[:-1],
        reference_q=q,
        reference_v=q,
        reference_engine="mujoco",
    )
    swing = SwingInput(
        bundle=bundle, q=q, swing="s", club="driver", rollout_engine="mujoco"
    )
    times, hub, head, forces = _planar_swing_data(n_frames=5)
    seq = build_isp_3d_overlay_sequence(times, hub, head, net_club_forces_n=forces)
    feed = OverlayFeed(
        frame_at=lambda _i: ForceTorqueFrame(time_s=0.0, engine="mujoco", wrenches=()),
        isp_overlay=seq,
    )
    settings = ExportSettings(
        views=("face_on",),
        width=32,
        height=32,
        multiview=False,
        ball=False,
        isp_overlay=True,
        mackenzie_forces=True,
    )
    job = stage_job(swing, settings, [0, 2, 4], feed, tmp_path)
    job_file = tmp_path / "job.json"
    job.dump(job_file)

    captured_counts: list[dict[str, int]] = []

    class _FakeRenderer:
        def __init__(self, model: mujoco.MjModel, _h: int, _w: int) -> None:
            self.scene = mujoco.MjvScene(model, maxgeom=256)

        def update_scene(self, _data: mujoco.MjData, camera: object = None) -> None:
            self.scene.ngeom = 0

        def render(self) -> np.ndarray:
            captured_counts.append(
                {
                    "box": _count_type(self.scene, mujoco.mjtGeom.mjGEOM_BOX),
                    "cyl": _count_type(self.scene, mujoco.mjtGeom.mjGEOM_CYLINDER),
                    "cap": _count_type(self.scene, mujoco.mjtGeom.mjGEOM_CAPSULE),
                    "arr": _count_type(self.scene, mujoco.mjtGeom.mjGEOM_ARROW),
                }
            )
            return np.zeros((32, 32, 3), dtype=np.uint8)

        def close(self) -> None:
            pass

    monkeypatch.setattr(mujoco_worker, "build_scene_xml", lambda *_a, **_kw: (xml, {}))
    monkeypatch.setattr(mujoco_worker, "light_scene", lambda x, _l: x)
    monkeypatch.setattr(mujoco, "Renderer", _FakeRenderer)
    monkeypatch.setattr(
        mujoco_worker,
        "load_scene_extent",
        lambda: SimpleNamespace(ground_half_extent_m=5.0),
    )
    mujoco_worker.main(str(job_file))
    assert len(captured_counts) == 3
    assert all(
        c["box"] == 1 and c["cyl"] == 1 and c["cap"] >= 2 and c["arr"] == 3
        for c in captured_counts
    )
    assert job.frame_path("face_on", 2).is_file()
