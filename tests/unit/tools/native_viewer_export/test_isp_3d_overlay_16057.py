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


def _make_scene(maxgeom: int = 200) -> mujoco.MjvScene:
    return mujoco.MjvScene(
        mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>"), maxgeom=maxgeom
    )


def _swing(
    n: int = 15, *, stall: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t, a = np.linspace(0.0, 0.28, n), np.linspace(-math.pi / 3.0, math.pi / 3.0, n)
    z, o = np.zeros(n), np.ones(n)
    hub = np.column_stack([0.2 * np.sin(a), z, 1.1 - 0.05 * np.cos(a)])
    head = hub + np.column_stack([np.sin(a), 0.25 * o, -np.cos(a)])
    if stall is not None:
        head[stall] = hub[stall]
    forces = np.column_stack([120.0 * np.cos(a), -40.0 * o, 80.0 * np.sin(a)])
    return t, hub, head, forces


def _count(scene: mujoco.MjvScene, gtype: mujoco.mjtGeom) -> int:
    return sum(1 for i in range(scene.ngeom) if int(scene.geoms[i].type) == int(gtype))


def test_build_isp_3d_overlay_sequence_computes_fsp_isp_and_mackenzie() -> None:
    t, hub, head, forces = _swing()
    seq = build_isp_3d_overlay_sequence(
        t, hub, head, net_club_forces_n=forces, impact_time_s=float(t[7])
    )
    assert (
        isinstance(seq, Isp3dOverlaySequence)
        and isinstance(seq.fsp, Fsp3dPlaneSpec)
        and len(seq.frames) == len(t)
    )
    mid = seq.frames[7]
    assert (
        isinstance(mid, Isp3dOverlayFrame)
        and mid.valid
        and mid.mackenzie_force is not None
        and mid.mackenzie_force.valid
    )
    s, tn, n = (
        np.asarray(mid.shaft_s),
        np.asarray(mid.tangent_t),
        np.asarray(mid.normal_n),
    )
    assert all(np.isclose(np.linalg.norm(v), 1.0, atol=1e-5) for v in (s, tn, n))
    assert abs(float(np.dot(s, tn))) < 1e-5 and abs(float(np.dot(s, n))) < 1e-5
    f = forces[7]
    assert math.isclose(
        mid.mackenzie_force.f_shaft_n, float(np.dot(f, s)), rel_tol=1e-5
    )
    assert math.isclose(
        mid.mackenzie_force.f_tangent_n, float(np.dot(f, tn)), rel_tol=1e-5
    )
    assert math.isclose(
        mid.mackenzie_force.f_normal_n, float(np.dot(f, n)), rel_tol=1e-5
    )


def test_validate_inputs_rejects_bad_times_and_shapes() -> None:
    t, hub, head, _ = _swing(6)
    with pytest.raises(ValueError, match="net_club_forces_n"):
        build_isp_3d_overlay_sequence(t, hub, head, net_club_forces_n=np.zeros((3, 3)))
    with pytest.raises(ValueError, match="strictly increasing"):
        build_isp_3d_overlay_sequence(np.zeros(6), hub, head)
    bad_t = t.copy()
    bad_t[0] = math.nan
    with pytest.raises(ValueError, match="times_s"):
        build_isp_3d_overlay_sequence(bad_t, hub, head)
    with pytest.raises(ValueError, match="hub_pos_m"):
        build_isp_3d_overlay_sequence(t, np.zeros((3, 3)), head)


def test_append_isp_overlays_renders_and_respects_toggles() -> None:
    t, hub, head, forces = _swing(10)
    seq = build_isp_3d_overlay_sequence(t, hub, head, net_club_forces_n=forces)
    sc = _make_scene(256)
    r = append_isp_overlays_to_mujoco_scene(sc, seq, frame_index=6)
    assert r.added == sc.ngeom and r.dropped == 0
    assert (
        _count(sc, mujoco.mjtGeom.mjGEOM_BOX) == 1
        and _count(sc, mujoco.mjtGeom.mjGEOM_CYLINDER) == 1
    )
    assert (
        _count(sc, mujoco.mjtGeom.mjGEOM_ARROW) == 3
        and _count(sc, mujoco.mjtGeom.mjGEOM_CAPSULE) >= 5
    )

    no_p = _make_scene(64)
    append_isp_overlays_to_mujoco_scene(no_p, seq, 6, show_isp_planes=False)
    assert (
        _count(no_p, mujoco.mjtGeom.mjGEOM_BOX) == 0
        and _count(no_p, mujoco.mjtGeom.mjGEOM_CYLINDER) == 0
        and _count(no_p, mujoco.mjtGeom.mjGEOM_ARROW) == 3
    )

    no_f = _make_scene(64)
    append_isp_overlays_to_mujoco_scene(no_f, seq, 6, show_mackenzie_forces=False)
    assert (
        _count(no_f, mujoco.mjtGeom.mjGEOM_ARROW) == 0
        and _count(no_f, mujoco.mjtGeom.mjGEOM_BOX) == 1
    )

    with pytest.raises(IndexError):
        append_isp_overlays_to_mujoco_scene(no_f, seq, frame_index=99)


def test_append_isp_overlays_breaks_ribbon_caps_window_and_maxgeom() -> None:
    t_ok, h_ok, hd_ok, f_ok = _swing(10)
    seq_ok = build_isp_3d_overlay_sequence(t_ok, h_ok, hd_ok, net_club_forces_n=f_ok)
    sc_ok = _make_scene(256)
    append_isp_overlays_to_mujoco_scene(sc_ok, seq_ok, frame_index=8)

    t_g, h_g, hd_g, _ = _swing(10, stall=4)
    seq_g = build_isp_3d_overlay_sequence(t_g, h_g, hd_g)
    assert not seq_g.frames[4].valid
    sc_g = _make_scene(256)
    append_isp_overlays_to_mujoco_scene(sc_g, seq_g, frame_index=8)
    cap = mujoco.mjtGeom.mjGEOM_CAPSULE
    assert _count(sc_g, cap) == _count(sc_ok, cap) - 2

    t_l, h_l, hd_l, _ = _swing(80)
    sc_l = _make_scene(256)
    append_isp_overlays_to_mujoco_scene(
        sc_l, build_isp_3d_overlay_sequence(t_l, h_l, hd_l), frame_index=79
    )
    assert _count(sc_l, cap) == 62  # 2 triad edges + 60 capped ribbon segments

    sc_t = _make_scene(3)
    r = append_isp_overlays_to_mujoco_scene(sc_t, seq_ok, frame_index=5)
    assert sc_t.ngeom == 3 and r.added == 3 and r.dropped > 0


def test_apply_scene_overlays_isp_hook_is_opt_in() -> None:
    m = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
    sc0 = mujoco.MjvScene(m, maxgeom=128)
    apply_scene_overlays(m, sc0, 0, None, None, None)
    assert sc0.ngeom == 0
    t, hub, head, forces = _swing(6)
    sc1 = mujoco.MjvScene(m, maxgeom=128)
    apply_scene_overlays(
        m,
        sc1,
        3,
        None,
        None,
        None,
        isp_overlay=build_isp_3d_overlay_sequence(
            t, hub, head, net_club_forces_n=forces
        ),
    )
    assert sc1.ngeom > 0


def test_request_schema_accepts_isp_and_mackenzie_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d = rs.extract_isp_overlay_options(None)
    assert not d.show_isp_planes and not d.show_mackenzie_forces
    e = rs.extract_isp_overlay_options(
        {"options": {"isp_overlay": True, "mackenzie_forces": True}}
    )
    assert e.show_isp_planes and e.show_mackenzie_forces
    bp = tmp_path / "b.npz"
    bp.write_bytes(b"")
    monkeypatch.setattr(rs, "allowed_roots", lambda: ((tmp_path,), tmp_path))
    v = rs.validate(
        {
            "options": {
                "bundle": str(bp),
                "out": str(tmp_path / "o"),
                "swing": "s",
                "isp_overlay": True,
                "mackenzie_forces": True,
            }
        }
    )
    assert "--isp-overlay" in v["argv"] and "--mackenzie-forces" in v["argv"]


def test_isp_sequence_roundtrip_and_worker_job_length_check(tmp_path: Path) -> None:
    t, hub, head, forces = _swing(6, stall=2)
    seq = build_isp_3d_overlay_sequence(t, hub, head, net_club_forces_n=forces)
    restored = Isp3dOverlaySequence.from_dict(json.loads(json.dumps(seq.to_dict())))
    assert len(restored.frames) == 6 and restored.fsp == seq.fsp
    assert restored.frames[2].mackenzie_force is not None and math.isnan(
        restored.frames[2].mackenzie_force.f_shaft_n
    )
    p = tmp_path / "isp.json"
    p.write_text(json.dumps(seq.slice_indices([0, 2]).to_dict()), encoding="utf-8")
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
        isp_overlay_path=str(p),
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
    t, hub, head, forces = _swing(5)
    feed = OverlayFeed(
        frame_at=lambda _i: ForceTorqueFrame(time_s=0.0, engine="mujoco", wrenches=()),
        isp_overlay=build_isp_3d_overlay_sequence(
            t, hub, head, net_club_forces_n=forces
        ),
    )
    job = stage_job(
        swing,
        ExportSettings(
            views=("face_on",), width=32, height=32, multiview=False, ball=False
        ),
        [0, 2, 4],
        feed,
        tmp_path,
    )
    jf = tmp_path / "job.json"
    job.dump(jf)
    counts: list[tuple[int, int, int, int]] = []

    class _FakeRenderer:
        def __init__(self, model: mujoco.MjModel, _h: int, _w: int) -> None:
            self.scene = mujoco.MjvScene(model, maxgeom=256)

        def update_scene(self, _d: mujoco.MjData, camera: object = None) -> None:
            self.scene.ngeom = 0

        def render(self) -> np.ndarray:
            counts.append(
                (
                    _count(self.scene, mujoco.mjtGeom.mjGEOM_BOX),
                    _count(self.scene, mujoco.mjtGeom.mjGEOM_CYLINDER),
                    _count(self.scene, mujoco.mjtGeom.mjGEOM_CAPSULE),
                    _count(self.scene, mujoco.mjtGeom.mjGEOM_ARROW),
                )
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
    mujoco_worker.main(str(jf))
    assert len(counts) == 3 and all(
        b == 1 and cy == 1 and ca >= 2 and ar == 3 for b, cy, ca, ar in counts
    )
    assert job.frame_path("face_on", 2).is_file()
