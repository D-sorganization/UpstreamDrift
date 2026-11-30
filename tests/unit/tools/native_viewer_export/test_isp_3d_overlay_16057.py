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


def _scene(maxgeom: int = 200) -> mujoco.MjvScene:
    m = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
    return mujoco.MjvScene(m, maxgeom=maxgeom)


def _swing(
    n: int = 15, *, stall: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 0.28, n)
    a = np.linspace(-math.pi / 3.0, math.pi / 3.0, n)
    z, o = np.zeros(n), np.ones(n)
    hub = np.column_stack([0.2 * np.sin(a), z, 1.1 - 0.05 * np.cos(a)])
    head = hub + np.column_stack([np.sin(a), 0.25 * o, -np.cos(a)])
    if stall is not None:
        head[stall] = hub[stall]
    frc = np.column_stack([120.0 * np.cos(a), -40.0 * o, 80.0 * np.sin(a)])
    return t, hub, head, frc


def _cnt(sc: mujoco.MjvScene, gt: mujoco.mjtGeom) -> int:
    return sum(1 for i in range(sc.ngeom) if int(sc.geoms[i].type) == int(gt))


def test_build_isp_3d_overlay_sequence_computes_fsp_isp_and_mackenzie() -> None:
    t, hub, head, frc = _swing()
    seq = build_isp_3d_overlay_sequence(
        t, hub, head, net_club_forces_n=frc, impact_time_s=float(t[7])
    )
    assert isinstance(seq.fsp, Fsp3dPlaneSpec) and len(seq.frames) == len(t)
    mid = seq.frames[7]
    assert isinstance(mid, Isp3dOverlayFrame) and mid.valid
    assert mid.mackenzie_force is not None and mid.mackenzie_force.valid
    s, tn, n = (
        np.asarray(mid.shaft_s),
        np.asarray(mid.tangent_t),
        np.asarray(mid.normal_n),
    )
    assert all(np.isclose(np.linalg.norm(v), 1.0, atol=1e-5) for v in (s, tn, n))
    assert abs(float(np.dot(s, tn))) < 1e-5 and abs(float(np.dot(s, n))) < 1e-5
    f = frc[7]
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
    t, hub, head, frc = _swing(10)
    seq = build_isp_3d_overlay_sequence(t, hub, head, net_club_forces_n=frc)
    sc = _scene(256)
    r = append_isp_overlays_to_mujoco_scene(sc, seq, frame_index=6)
    assert r.added == sc.ngeom and r.dropped == 0
    g = mujoco.mjtGeom
    assert (
        _cnt(sc, g.mjGEOM_BOX),
        _cnt(sc, g.mjGEOM_CYLINDER),
        _cnt(sc, g.mjGEOM_ARROW),
    ) == (1, 1, 3)
    assert _cnt(sc, g.mjGEOM_CAPSULE) >= 5

    no_p = _scene(64)
    append_isp_overlays_to_mujoco_scene(no_p, seq, 6, show_isp_planes=False)
    assert (
        _cnt(no_p, g.mjGEOM_BOX),
        _cnt(no_p, g.mjGEOM_CYLINDER),
        _cnt(no_p, g.mjGEOM_ARROW),
    ) == (0, 0, 3)

    no_f = _scene(64)
    append_isp_overlays_to_mujoco_scene(no_f, seq, 6, show_mackenzie_forces=False)
    assert _cnt(no_f, g.mjGEOM_ARROW) == 0 and _cnt(no_f, g.mjGEOM_BOX) == 1
    with pytest.raises(IndexError):
        append_isp_overlays_to_mujoco_scene(no_f, seq, frame_index=99)


def test_append_isp_overlays_breaks_ribbon_caps_window_and_maxgeom() -> None:
    t_ok, h_ok, hd_ok, f_ok = _swing(10)
    seq_ok = build_isp_3d_overlay_sequence(t_ok, h_ok, hd_ok, net_club_forces_n=f_ok)
    sc_ok = _scene(256)
    append_isp_overlays_to_mujoco_scene(sc_ok, seq_ok, frame_index=8)

    t_g, h_g, hd_g, _ = _swing(10, stall=4)
    seq_g = build_isp_3d_overlay_sequence(t_g, h_g, hd_g)
    assert not seq_g.frames[4].valid
    sc_g = _scene(256)
    append_isp_overlays_to_mujoco_scene(sc_g, seq_g, frame_index=8)
    cap = mujoco.mjtGeom.mjGEOM_CAPSULE
    assert _cnt(sc_g, cap) == _cnt(sc_ok, cap) - 2

    t_l, h_l, hd_l, _ = _swing(80)
    sc_l = _scene(256)
    append_isp_overlays_to_mujoco_scene(
        sc_l, build_isp_3d_overlay_sequence(t_l, h_l, hd_l), 79
    )
    assert _cnt(sc_l, cap) == 62

    sc_t = _scene(3)
    r = append_isp_overlays_to_mujoco_scene(sc_t, seq_ok, frame_index=5)
    assert sc_t.ngeom == 3 and r.added == 3 and r.dropped > 0


def test_apply_scene_overlays_isp_hook_is_opt_in() -> None:
    m = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
    sc0 = mujoco.MjvScene(m, maxgeom=128)
    apply_scene_overlays(m, sc0, 0, None, None, None)
    assert sc0.ngeom == 0
    t, hub, head, frc = _swing(6)
    sc1 = mujoco.MjvScene(m, maxgeom=128)
    seq = build_isp_3d_overlay_sequence(t, hub, head, net_club_forces_n=frc)
    apply_scene_overlays(m, sc1, 3, None, None, None, isp_overlay=seq)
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
    opts = {
        "bundle": str(bp),
        "out": str(tmp_path / "o"),
        "swing": "s",
        "isp_overlay": True,
        "mackenzie_forces": True,
    }
    v = rs.validate({"options": opts})
    assert "--isp-overlay" in v["argv"] and "--mackenzie-forces" in v["argv"]


def test_isp_sequence_roundtrip_and_worker_job_length_check(tmp_path: Path) -> None:
    t, hub, head, frc = _swing(6, stall=2)
    seq = build_isp_3d_overlay_sequence(t, hub, head, net_club_forces_n=frc)
    restored = Isp3dOverlaySequence.from_dict(json.loads(json.dumps(seq.to_dict())))
    assert len(restored.frames) == 6 and restored.fsp == seq.fsp
    assert restored.frames[2].mackenzie_force is not None
    assert math.isnan(restored.frames[2].mackenzie_force.f_shaft_n)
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
        b'{"coordinate_order": ["j"]}', ("j",), 0.02, q[0], q[0], q[:-1], q, q, "mujoco"
    )
    swing = SwingInput(
        bundle=bundle, q=q, swing="s", club="driver", rollout_engine="mujoco"
    )
    t, hub, head, frc = _swing(5)
    seq = build_isp_3d_overlay_sequence(t, hub, head, net_club_forces_n=frc)
    feed = OverlayFeed(
        frame_at=lambda _i: ForceTorqueFrame(time_s=0.0, engine="mujoco", wrenches=()),
        isp_overlay=seq,
    )
    st = ExportSettings(
        views=("face_on",), width=32, height=32, multiview=False, ball=False
    )
    job = stage_job(swing, st, [0, 2, 4], feed, tmp_path)
    jf = tmp_path / "job.json"
    job.dump(jf)
    counts: list[tuple[int, int, int, int]] = []
    g = mujoco.mjtGeom

    class _FakeRenderer:
        def __init__(self, model: mujoco.MjModel, _h: int, _w: int) -> None:
            self.scene = mujoco.MjvScene(model, maxgeom=256)

        def update_scene(self, _d: mujoco.MjData, camera: object = None) -> None:
            self.scene.ngeom = 0

        def render(self) -> np.ndarray:
            counts.append(
                (
                    _cnt(self.scene, g.mjGEOM_BOX),
                    _cnt(self.scene, g.mjGEOM_CYLINDER),
                    _cnt(self.scene, g.mjGEOM_CAPSULE),
                    _cnt(self.scene, g.mjGEOM_ARROW),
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


def test_cli_build_settings_wires_isp_and_mackenzie_flags() -> None:
    from src.tools.native_viewer_export.cli import build_parser, build_settings

    args = build_parser().parse_args(
        [
            "--bundle",
            "b.npz",
            "--out",
            "o",
            "--swing",
            "s",
            "--isp-overlay",
            "--mackenzie-forces",
        ]
    )
    settings = build_settings(args)
    assert settings.isp_overlay is True
    assert settings.mackenzie_forces is True


def test_export_swing_attaches_isp_overlay_and_stages_worker_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tools.native_viewer_export import club_history
    from src.tools.native_viewer_export.core import export_swing

    n = 10
    t, hub, head, frc = _swing(n)
    q = np.zeros((n, 1), dtype=np.float64)
    dt = float(t[1] - t[0])
    bundle = InputBundle(
        b'{"coordinate_order": ["j"]}', ("j",), dt, q[0], q[0], q[:-1], q, q, "mujoco"
    )
    swing = SwingInput(
        bundle=bundle, q=q, swing="s", club="driver", rollout_engine="mujoco"
    )
    monkeypatch.setattr(club_history, "_pose_model", lambda _spec: object())
    monkeypatch.setattr(
        club_history,
        "build_track",
        lambda _pose, _order, _rows, times: club_history.ClubTrack(
            times_s=times, head_m=head, grip_m=hub
        ),
    )

    feed = OverlayFeed(
        frame_at=lambda _i: ForceTorqueFrame(time_s=0.0, engine="mujoco", wrenches=()),
        grip_analyses=lambda idxs: [
            SimpleNamespace(net_force_n=tuple(float(x) for x in frc[int(i)]))
            for i in idxs
        ],
    )
    captured: list[tuple[SwingInput, list[int], OverlayFeed | None]] = []

    class _FakeBackend:
        engine = "mujoco"

        def unavailable_reason(self) -> str | None:
            return None

        def render(
            self,
            shown: SwingInput,
            settings: ExportSettings,
            indices: list[int],
            overlay: OverlayFeed | None,
        ):
            captured.append((shown, list(indices), overlay))
            for _ in indices:
                yield {"face_on": np.zeros((32, 32, 3), dtype=np.uint8)}

    class _FakeWriter:
        def append_data(self, _frame: np.ndarray) -> None:
            pass

        def close(self) -> None:
            pass

    st = ExportSettings(
        views=("face_on",),
        width=32,
        height=32,
        fps=30,
        speeds=(1.0,),
        multiview=False,
        ball=False,
        hud=False,
        impact_card=False,
        model_card_panel=False,
        isp_overlay=True,
        mackenzie_forces=True,
    )
    export_swing(
        _FakeBackend(),  # type: ignore[arg-type]
        swing,
        st,
        tmp_path / "out",
        overlay=feed,
        writer_factory=lambda _p, _fps: _FakeWriter(),
    )
    assert len(captured) == 1
    shown, indices, shown_feed = captured[0]
    assert shown_feed is not None
    assert isinstance(shown_feed.isp_overlay, Isp3dOverlaySequence)
    assert len(shown_feed.isp_overlay.frames) == len(indices)
    assert shown_feed.isp_overlay.show_isp_planes is True
    assert shown_feed.isp_overlay.show_mackenzie_forces is True
    assert shown_feed.isp_overlay.frames[0].mackenzie_force is not None

    work = tmp_path / "work"
    work.mkdir()
    job = stage_job(shown, st, indices, shown_feed, work)
    assert job.isp_overlay_path is not None
    loaded = job.load_isp_overlay()
    assert isinstance(loaded, Isp3dOverlaySequence)
    assert len(loaded.frames) == len(indices)
