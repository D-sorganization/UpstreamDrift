"""Unit tests for NecroMatcher broadcast stage & multi-angle compositor."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import time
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
from src.shared.python.video_codec.mp4_writer import find_ffmpeg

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
    xml = stage.inject_tee_box_stage(_MJCF, ball_pos_m=(0.55, 0, 0.063), era_theme=era_theme)  # fmt: skip
    st = mujoco.MjModel.from_xml_string(xml)
    assert (st.nq, st.nv) == (base.nq, base.nv)
    assert body_skin_layer.colliding_visual_geoms(st, names) == []
    for gn in ("necromatcher_ball", "nm_tee_shaft", "nm_tee_cup"):
        gid = mujoco.mj_name2id(st, mujoco.mjtObj.mjOBJ_GEOM, gn)
        assert gid >= 0 and not st.geom_contype[gid] and not st.geom_conaffinity[gid] and int(st.geom_group[gid]) == 1  # fmt: skip
    q = DET.fromstring(xml).find("./visual/quality")
    assert q is not None and q.attrib["shadowsize"] == "8192" and q.attrib["offsamples"] == "8" and pytest.approx(0.021335) == stage.BALL_RADIUS_M  # fmt: skip


def test_compute_stage_cameras_five_views() -> None:
    xml = stage.inject_tee_box_stage(_MJCF, ball_pos_m=(0.55, 0, 0.063))
    m, d = mujoco.MjModel.from_xml_string(xml), None
    d = mujoco.MjData(m)
    cams = stage.compute_stage_cameras(m, d, d.qpos.copy(), (0.55, 0, 0.063))
    # MuJoCo azimuth points from the camera toward the subject. Here
    # the ball is on +x and the target on +y.
    face = math.radians(cams["face_on"]["azimuth"])
    dtl = math.radians(cams["dtl"]["azimuth"])
    assert math.cos(face) < -0.99
    assert math.sin(dtl) > 0.95
    assert set(cams) == {"face_on", "dtl", "head_threequarter", "head_profile", "attire_closeup"}  # fmt: skip
    assert cams["head_threequarter"]["distance"] < cams["attire_closeup"]["distance"] < cams["face_on"]["distance"]  # fmt: skip


def test_compose_dual_angle_and_qc_sheets() -> None:
    face, dtl = _view(1), _view(2)
    hud: dict[str, object] = {"display_name": "Ben Hogan", "era": "1953", "club": "Persimmon", "tier": "TIER 1", "phase": 4, "phase_label": "P4 TOP", "time_s": 0.742, "tempo_ratio": 3.0, "x_factor_deg": 48.2, "chs_mph": 108.5, "chs_ms": 48.5, "lead_heel_lift_mm": 12.4, "stance_ratio": 1.08, "grip_gap_mm": 1.8}  # fmt: skip
    frame = comp.compose_dual_angle_frame(face, dtl, hud)
    assert frame.shape == (1080, 1920, 3) and frame.dtype == np.uint8 and float(frame[:52].std()) > 5.0 and float(frame[1012:].std()) > 5.0  # fmt: skip
    # Compare an unobscured interior region below the two angle labels.
    y, x = comp.HEADER_H + 100, comp.VIEW_W
    np.testing.assert_array_equal(frame[y : y + 100, 100:200], face[100:200, 100:200])
    np.testing.assert_array_equal(
        frame[y : y + 100, x + 100 : x + 200], dtl[100:200, 100:200]
    )
    phases = ("Address", "Top", "Early Downswing", "Impact", "Follow-Through")
    sheet = comp.build_keyframe_qc_sheet([(p, f"t={i * 0.2:.2f}s", face, dtl) for i, p in enumerate(phases)], "QC")  # fmt: skip
    assert sheet.shape[1:] == (960, 3) and comp.check_render_qc(sheet, expected_grip_mm=1.8)["passed"]  # fmt: skip
    assert not comp.check_render_qc(np.zeros((100, 100, 3), np.uint8), expected_grip_mm=8.0)["passed"]  # fmt: skip
    cu = comp.build_closeup_qc_sheet(face, dtl, face, "Close-Up QC")
    assert cu.shape[1:] == (1536, 3) and float(cu.std()) > 10.0


def test_authored_estimate_is_never_shown_as_a_measured_tier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pills: list[tuple[str, object]] = []
    real = comp._pill

    def spy(d, x, y, text, color, *rest):
        pills.append((text, color))
        real(d, x, y, text, color, *rest)

    monkeypatch.setattr(comp, "_pill", spy)
    hud = {"tier": "A", "evidence_tier": "authored-estimate"}
    comp.compose_dual_angle_frame(_view(1), _view(2), hud)
    assert pills[0] == ("AUTHORED-ESTIMATE", (54, 96, 144))


def test_render_qc_reports_each_failure_independently() -> None:
    def only_reason(image: np.ndarray, grip: float) -> str:
        result = comp.check_render_qc(image, expected_grip_mm=grip)
        assert not result["passed"]
        (reason,) = result["reasons"]
        return str(reason)

    assert "grip gap" in only_reason(_view(1, 100), 8.0)
    assert "resolution" in only_reason(_view(1, 32), 1.0)
    # A dim patch covering 2% has enough percentile spread but little variance.
    dim = np.zeros((100, 100, 3), dtype=np.uint8)
    dim[:2] = 12
    assert "blank image" in only_reason(dim, 1.0)
    # A few bright pixels increase variance without lifting the 99th percentile.
    sparse = np.zeros_like(dim)
    sparse[0, :50] = 255
    assert "low dynamic range" in only_reason(sparse, 1.0)


def _probe_video_stream(path: Path) -> tuple[str, int, int]:
    if ffprobe := shutil.which("ffprobe"):
        cmd = [ffprobe, "-v", "error", "-select_streams", "v:0", "-of", "json", "-show_entries", "stream=codec_name,width,height", str(path)]  # fmt: skip
        st = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)["streams"][0]  # fmt: skip
        return (str(st["codec_name"]), int(st["width"]), int(st["height"]))
    ffmpeg = find_ffmpeg()
    assert ffmpeg is not None
    proc = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path)], capture_output=True, text=True, check=False)  # fmt: skip
    match = re.search(r"Video:\s*(\w+)[^\n]*?,\s*(\d+)x(\d+)", proc.stderr)
    assert match is not None, proc.stderr
    return (match.group(1), int(match.group(2)), int(match.group(3)))


def test_encode_h264_mp4_roundtrip_ffprobe(tmp_path: Path) -> None:
    frames = [comp.compose_dual_angle_frame(_view(i), _view(i + 9), {"display_name": f"F{i}"}) for i in range(4)]  # fmt: skip
    out = comp.encode_h264_mp4(frames, tmp_path / "clip.mp4", fps=30, crf=20)
    assert _probe_video_stream(out) == ("h264", 1920, 1080)


def test_missing_encoder(monkeypatch, tmp_path):
    monkeypatch.setattr(comp, "find_ffmpeg", lambda: None)
    with pytest.raises(RuntimeError, match="ffmpeg executable not found"):
        comp.encode_h264_mp4([], tmp_path / "clip.mp4")


def _fake_encoder(monkeypatch, script):
    """Exercise real OS pipes with a controlled imageio fallback executable."""
    import sys
    from types import SimpleNamespace

    launch = subprocess.Popen
    children = []

    def start(args, **kwargs):
        assert args[0] == "bundled-ffmpeg"
        child = launch([sys.executable, "-c", script, args[-1]], **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(shutil, "which", lambda *_: None)
    monkeypatch.setitem(
        sys.modules,
        "imageio_ffmpeg",
        SimpleNamespace(get_ffmpeg_exe=lambda: "bundled-ffmpeg"),
    )
    monkeypatch.setattr(subprocess, "Popen", start)
    return children


def test_noisy_fallback_encoder(monkeypatch, tmp_path):
    monkeypatch.setattr(comp, "_ENCODE_TIMEOUT_S", 5.0)
    children = _fake_encoder(
        monkeypatch,
        """
import sys
from pathlib import Path
sys.stderr.buffer.write(b'x' * 2000000)
Path(sys.argv[1]).write_bytes(sys.stdin.buffer.read())
""",
    )
    rgb = _view(3, 256)
    out = comp.encode_h264_mp4([rgb], tmp_path / "out.mp4", width=256, height=256)
    assert children[0].returncode == 0
    assert out.read_bytes() == rgb.tobytes()


@pytest.mark.parametrize("read_input", [True, False])
def test_encoder_timeout_during_wait_or_write(monkeypatch, tmp_path, read_input):
    script = "import time, sys\n"
    if read_input:
        script += "sys.stdin.buffer.read()\n"
    children = _fake_encoder(monkeypatch, script + "time.sleep(15)")
    monkeypatch.setattr(comp, "_ENCODE_TIMEOUT_S", 0.5)
    out = tmp_path / "out.mp4"
    out.write_bytes(b"good")
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="ffmpeg"):
        comp.encode_h264_mp4([_view(2, 1024)], out, width=1024, height=1024)
    # Allow CI scheduling noise but never wait for the stub's 15 s sleep.
    assert time.monotonic() - started < 5.0
    assert children[0].returncode is not None
    assert out.read_bytes() == b"good"
    assert list(tmp_path.iterdir()) == [out]


def test_encoder_preserves_diagnostics_and_output(monkeypatch, tmp_path):
    _fake_encoder(
        monkeypatch,
        """
import sys
from pathlib import Path
Path(sys.argv[1]).write_bytes(b'partial')
sys.exit('codec missing')
""",
    )
    out = tmp_path / "out.mp4"
    out.write_bytes(b"good")
    with pytest.raises(RuntimeError, match="codec missing"):
        comp.encode_h264_mp4([_view(1, 1024)], out, width=1024, height=1024)
    assert out.read_bytes() == b"good"


def test_encoder_rejects_nonzero_exit_after_consuming_every_frame(
    monkeypatch, tmp_path
):
    """No broken pipe or empty input can mask a missing exit-code check."""
    _fake_encoder(
        monkeypatch,
        """
import sys
from pathlib import Path
data = sys.stdin.buffer.read()
assert len(data) == 64 * 64 * 3
Path(sys.argv[1]).write_bytes(b'partial')
sys.exit(1)
""",
    )
    out = tmp_path / "clip.mp4"
    out.write_bytes(b"good")
    with pytest.raises(RuntimeError, match="frames=1, rc=1"):
        comp.encode_h264_mp4([_view(1, 64)], out, width=64, height=64)
    assert out.read_bytes() == b"good"
    assert list(tmp_path.iterdir()) == [out]


@pytest.mark.parametrize("failure", [ValueError, KeyboardInterrupt])
def test_bad_frame_source_preserves_output(monkeypatch, tmp_path, failure):
    children = _fake_encoder(monkeypatch, "import sys; sys.stdin.buffer.read()")

    def frames():
        yield _view(1, 64)
        raise failure

    out = tmp_path / "out.mp4"
    with pytest.raises(failure):
        comp.encode_h264_mp4(frames(), out, width=64, height=64)
    assert children[0].returncode is not None
    assert not out.exists()


def test_empty_encode_preserves_existing_clip(monkeypatch, tmp_path):
    _fake_encoder(
        monkeypatch,
        "import sys; from pathlib import Path; Path(sys.argv[1]).write_bytes(b'header')",
    )
    target = tmp_path / "clip.mp4"
    target.write_bytes(b"original")
    with pytest.raises(RuntimeError, match="frames=0"):
        comp.encode_h264_mp4([], target)
    assert target.read_bytes() == b"original"
