"""Unit tests for NecroMatcher broadcast stage & multi-angle compositor."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import defusedxml.ElementTree as DET
import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from src.engines.physics_engines.mujoco.python import (
    body_skin_layer,
    necromatcher_compositor as comp,
    necromatcher_stage as stage,
)

pytestmark = pytest.mark.unit
_MJCF = """<mujoco model="stub"><worldbody>
  <geom name="ground" type="plane" size="5 5 0.1" contype="1" conaffinity="1"/>
  <body name="Pelvis" pos="0 0 0.95"><freejoint name="root"/>
    <geom name="p_c" type="sphere" size="0.1" mass="10"/>
    <body name="Thorax" pos="0 0 0.35"><joint name="sy" type="hinge" axis="0 0 1"/>
      <geom name="t_c" type="capsule" size="0.1 0.2" mass="15"/>
      <body name="Head" pos="0 0 0.35"><joint name="ny" type="hinge" axis="0 0 1"/>
        <geom name="h_c" type="sphere" size="0.09" mass="4"/>
      </body></body></body></worldbody></mujoco>"""


def _view(seed: int, n: int = 960) -> np.ndarray:
    g = np.linspace(40, 210, n, dtype=np.uint8)
    img = np.empty((n, n, 3), np.uint8)
    img[..., 0], img[..., 1] = g[:, None], g[None, :]
    img[..., 2] = np.random.default_rng(seed).integers(50, 180, (n, n), np.uint8)
    return img


@pytest.mark.parametrize("era_theme", ["tour", "classic_1920s"])
def test_inject_tee_box_stage_visual_only_invariance(era_theme: str) -> None:
    base = mujoco.MjModel.from_xml_string(_MJCF)
    names = {base.geom(i).name for i in range(base.ngeom)}
    xml = stage.inject_tee_box_stage(
        _MJCF, ball_pos_m=(0.55, 0, 0.063), era_theme=era_theme
    )
    st = mujoco.MjModel.from_xml_string(xml)
    assert (st.nq, st.nv) == (base.nq, base.nv)
    assert body_skin_layer.colliding_visual_geoms(st, names) == []
    for gn in ("necromatcher_ball", "nm_tee_shaft", "nm_tee_cup"):
        gid = mujoco.mj_name2id(st, mujoco.mjtObj.mjOBJ_GEOM, gn)
        assert gid >= 0 and not st.geom_contype[gid] and not st.geom_conaffinity[gid]
        assert int(st.geom_group[gid]) == 1
    assert pytest.approx(0.021335) == stage.BALL_RADIUS_M
    q = DET.fromstring(xml).find("./visual/quality")
    assert q is not None and q.attrib["shadowsize"] == "8192"
    assert q.attrib["offsamples"] == "8"


def test_compute_stage_cameras_five_views() -> None:
    xml = stage.inject_tee_box_stage(_MJCF, ball_pos_m=(0.55, 0, 0.063))
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    cams = stage.compute_stage_cameras(m, d, d.qpos.copy(), (0.55, 0, 0.063))
    keys = ("face_on", "dtl", "head_threequarter", "head_profile", "attire_closeup")
    assert set(cams) == set(keys)
    assert cams["head_threequarter"]["distance"] < cams["attire_closeup"]["distance"]
    assert cams["attire_closeup"]["distance"] < cams["face_on"]["distance"]
    assert all(c["distance"] > 0 and len(c["lookat"]) == 3 for c in cams.values())


def test_compose_dual_angle_and_qc_sheets() -> None:
    face, dtl = _view(1), _view(2)
    hud: dict[str, object] = {
        "display_name": "Ben Hogan",
        "era": "1953",
        "club": "Persimmon",
    }
    hud |= {"tier": "TIER 1", "phase": 4, "phase_label": "P4 TOP", "time_s": 0.742}
    hud |= {"tempo_ratio": 3.0, "x_factor_deg": 48.2, "chs_mph": 108.5, "chs_ms": 48.5}
    hud |= {"lead_heel_lift_mm": 12.4, "stance_ratio": 1.08, "grip_gap_mm": 1.8}
    frame = comp.compose_dual_angle_frame(face, dtl, hud)
    assert frame.shape == (1080, 1920, 3) and frame.dtype == np.uint8
    assert float(frame[:52].std()) > 5.0 and float(frame[1012:].std()) > 5.0
    phases = ("Address", "Top", "Early Downswing", "Impact", "Follow-Through")
    sheet = comp.build_keyframe_qc_sheet(
        [(p, f"t={i * 0.2:.2f}s", face, dtl) for i, p in enumerate(phases)], "QC"
    )
    assert sheet.ndim == 3 and sheet.shape[1:] == (960, 3)
    assert comp.check_render_qc(sheet, expected_grip_mm=1.8)["passed"]
    blank = np.zeros((100, 100, 3), np.uint8)
    assert not comp.check_render_qc(blank, expected_grip_mm=8.0)["passed"]
    cu = comp.build_closeup_qc_sheet(face, dtl, face, "Close-Up QC")
    assert cu.ndim == 3 and cu.shape[1:] == (1536, 3) and float(cu.std()) > 10.0


def test_encode_h264_mp4_roundtrip_ffprobe(tmp_path: Path) -> None:
    frames = [
        comp.compose_dual_angle_frame(_view(i), _view(i + 9), {"display_name": f"F{i}"})
        for i in range(4)
    ]
    out = comp.encode_h264_mp4(frames, tmp_path / "clip.mp4", fps=30, crf=20)
    assert out.is_file() and out.stat().st_size > 0
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-of", "json"]
    cmd += ["-show_entries", "stream=codec_name,width,height", str(out)]
    raw = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    st = json.loads(raw)["streams"][0]
    assert (st["codec_name"], st["width"], st["height"]) == ("h264", 1920, 1080)
