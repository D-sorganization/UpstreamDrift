"""Decoded delivery checks for Showcase 07."""

import runpy

import numpy as np
import pytest

from scripts.showcase07 import check_core, polarity, shell


pytestmark = pytest.mark.unit


@pytest.mark.parametrize("failure", ["sleeve", "swapped", "tiny", "good"])
def test_elbow(failure):
    frame = np.full((100, 100, 3), (230, 97, 0), np.uint8)
    mask = np.zeros(frame.shape[:2], bool)
    mask[40:60, 40:60] = True
    if failure == "sleeve":
        frame[40:50] = (25, 35, 80)
    if failure == "swapped":
        frame[mask] = (0, 136, 204)
    if failure == "tiny":
        mask[41:] = False
    if failure == "good":
        assert check_core(frame, mask, 1, "elbow") == 1
    else:
        with pytest.raises(ValueError, match="elbow"):
            check_core(frame, mask, 1, "elbow")


def test_signed_deadband():
    assert [polarity(x) for x in (-30, -1, 0, 1, 30)] == [-1, 0, 0, 0, 1]


@pytest.mark.parametrize(
    "bad", [True, False, float("nan"), float("inf"), float("-inf"), "30", None]
)
def test_polarity_rejects_invalid_inputs(bad):
    with pytest.raises((TypeError, ValueError)):
        polarity(bad)


@pytest.mark.parametrize("bad_sign", [True, False, 0, 2, "1"])
def test_check_core_rejects_invalid_sign(bad_sign):
    frame = np.full((100, 100, 3), (230, 97, 0), np.uint8)
    mask = np.zeros(frame.shape[:2], bool)
    mask[40:60, 40:60] = True
    with pytest.raises((TypeError, ValueError)):
        check_core(frame, mask, bad_sign, "elbow")


def test_shader():
    from unittest.mock import MagicMock

    nodes = MagicMock()
    shell(nodes)
    assert {call.args[0] for call in nodes.n.call_args_list} >= {
        "ShaderNodeLayerWeight",
        "ShaderNodeNewGeometry",
        "ShaderNodeBsdfTransparent",
        "ShaderNodeEmission",
        "ShaderNodeMixShader",
    }


@pytest.mark.parametrize("damage", ["sleeve", "swapped", "clean", "truncated"])
def test_decoded_delivery(tmp_path, damage):
    from scripts.showcase07 import BONES, paint, ribbons, verify

    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "delivery.mp4"
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1920, 1080)
    )
    if not writer.isOpened():
        pytest.skip("No MP4 encoder")
    segments = [
        (
            np.array([[20, 20 + j * 22], [150, 20 + j * 22]]),
            [1, 1],
            1 if j == 3 else -1,
            16,
        )
        for j in range(len(BONES))
    ]
    shape = (280, 180)
    ids, stripes = ribbons(shape, segments)
    view = np.zeros((*shape, 3), np.uint8)
    paint(view, segments, ids, stripes)
    panes = {
        key: (x, 100, shape, segments, {4, 5}) for key, x in [("fo", 100), ("dtl", 800)]
    }
    frame = np.zeros((1080, 1920, 3), np.uint8)
    # Even a huge correctly colored HUD cannot rescue a hidden elbow.
    frame[:, 1400:] = (230, 97, 0)
    for x, *_ in panes.values():
        frame[100:380, x : x + 180] = view
    try:
        for i in range(6):
            if i == 4 and damage in ("swapped", "sleeve"):
                frame[100:380, 800:980][ids == 4] = (
                    (0, 136, 204) if damage == "swapped" else (40, 40, 40)
                )
            writer.write(frame[:, :, ::-1])
    finally:
        writer.release()
    expected = dict.fromkeys(range(6), panes)
    if damage == "clean":
        assert min(verify(path, expected, 6).values()) >= 0.70
    else:
        with pytest.raises(
            ValueError, match="frame 6" if damage == "truncated" else "4/dtl/LSInputX"
        ):
            verify(path, expected, 7 if damage == "truncated" else 6)


def test_private_full_mode_has_no_unguarded_encode(tmp_path, monkeypatch):
    from scripts.showcase07 import install

    monkeypatch.chdir(tmp_path)
    legacy = tmp_path / "render_sbs_videos.py"
    original = """import shutil
import subprocess

def main(key="01_impact"):
    if key == "01_impact":
        return subprocess.__name__, shutil.__name__
    elif key == "07_shading":
        encode_mp4()
    else: raise ValueError

if __name__ == "__main__":
    main()
"""
    legacy.write_text(original)
    with pytest.raises(ValueError):
        install(tmp_path)
    assert legacy.read_text() == original
    (tmp_path / "visibility.json").write_text("{}")
    install(tmp_path)
    source = legacy.read_text()
    compile(source, str(legacy), "exec")
    assert runpy.run_path(str(legacy))["main"]() == ("subprocess", "shutil")
    assert "encode_mp4()" not in source
    assert source.index("check=True") < source.index("candidate.replace")
    assert legacy.with_suffix(".py.pre-hologram").read_text() == original


@pytest.fixture
def synthetic_swing(monkeypatch, tmp_path):
    """Exercise compose with the private SBS, motion files and encoder substituted."""
    import importlib.util
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    from scripts import showcase07 as video

    cv2 = pytest.importorskip("cv2")
    names = sorted({bone[2] for bone in video.BONES}) + ["offscreen"]
    samples = np.array([300, -100, 100, -50, -200, 150, -900.0])
    loads = np.tile(samples[:, None], (1, len(names)))
    loads[:, -1] = 5000
    grf = np.zeros((7, 3))
    grf[:, 2] = [700, 800, 900, 1000, 1100, 1200, 4000]
    data = {"axial_loads_n": loads, "grf_net_cw": grf, "cop_net_cw": grf / 1000}
    weight = {"body_weight_n": 800.0}
    summary = {"axial_loads": {"body_short_names": names}, "grf_cop": weight}
    cams = {"fo": 1, "dtl": -1}
    timeline = [{"u": u, "tb": -0.01, "cam": cams} for u in (0, 1, 2, 3, 4, 4.75)]
    arrows, poses, labels, frames = [], [], [], []

    def project(camera, points, w, h):
        arrows.append((camera, np.array(points)))
        return np.array([[60, 90], [60 + camera * 20, 20]]), None

    def encode(path, sequence, frame, hold_frames):
        for i, q in enumerate(sequence):
            frames.append(frame(i, q)[930:1018, 36:412].copy())
        path.touch()
        return len(sequence)

    def text(im, label, *args, **kwargs):
        labels.append(label)
        return put_text(im, label, *args, **kwargs)

    put_text = cv2.putText
    monkeypatch.setattr(cv2, "putText", text)
    tl = SimpleNamespace(
        I=5,
        TI=0.0,
        timeline=lambda: timeline,
        px=project,
        keyframes=lambda: {"04_impact": 5, "02_top": 2},
        PANE=dict.fromkeys(cams, (180, 120)),
    )
    sbs = Mock(
        tl=tl,
        POS={"fo": (0, 100), "dtl": (800, 100)},
        VIDEO_COPY={"07_shading": {"filename": "test.mp4"}},
        sample_series=lambda a, u: a[int(u)],
        encode_mp4=encode,
    )
    sbs.load_summary.return_value = {"wave2": summary}
    sbs._load_npz.return_value = data
    sbs.compose_07_shading.return_value = np.zeros((1080, 1920, 3), np.uint8)
    monkeypatch.setattr(
        importlib.util, "spec_from_file_location", Mock(return_value=Mock())
    )
    monkeypatch.setattr(importlib.util, "module_from_spec", lambda spec: sbs)
    model = Mock()
    model.MjModel.from_xml_path.return_value.body_pos = np.zeros(1)
    model.MjData.return_value.qpos = np.zeros(64)
    model.mj_forward.side_effect = lambda m, pose: poses.append(pose.qpos[0])
    monkeypatch.setitem(sys.modules, "mujoco", model)
    positions = np.tile(np.arange(7.0)[:, None], (1, 64))
    files = {"Q": positions, "body_pos": [0], "b_ode": positions[:, :8]}
    monkeypatch.setattr(np, "load", lambda path: files)
    monkeypatch.setattr(video, "_decorate_canvas", lambda r: None)
    monkeypatch.setattr(video, "project", lambda *args: [])
    monkeypatch.setattr(video, "verify", lambda *args: {})
    return SimpleNamespace(
        run=lambda: video.compose(tmp_path),
        data=data,
        weight=weight,
        frames=frames,
        arrows=arrows,
        poses=poses,
        labels=labels,
        timeline=timeline,
        tl=tl,
    )


@pytest.mark.parametrize("unit,limit", [("N", 300), ("MPa", 3)])
def test_compose_locks_scales_and_synchronizes_impact(synthetic_swing, unit, limit):
    swing = synthetic_swing
    if unit == "MPa":
        swing.data["axial_stress_mpa"] = swing.data["axial_loads_n"] / 100
    swing.run()
    assert swing.poses == [0, 1, 2, 3, 4, 5]
    assert [camera for camera, _ in swing.arrows] == [1, -1] * 6
    for _, points in swing.arrows[-2:]:
        np.testing.assert_allclose(points[:, 2], [1.2, 1.2 + 1200 * 0.0006])
    assert swing.labels.count("Impact  0 ms") == 1
    assert "Vertical GRF  1200 N  /  150% BW" in swing.labels
    assert swing.labels.count(f"-{limit} {unit}") == 6
    assert swing.labels.count(f"+{limit} {unit}") == 6
    assert swing.labels.count("0") == 6
    assert len(swing.frames) == 6
    assert all(np.any(frame) for frame in swing.frames)
    assert not np.array_equal(swing.frames[0], swing.frames[1])


@pytest.mark.parametrize("weight", [0, -1, True, "800", np.inf, np.nan, 10**400])
def test_compose_rejects_invalid_body_weight(synthetic_swing, weight):
    synthetic_swing.weight["body_weight_n"] = weight
    with pytest.raises((ValueError, TypeError), match="body weight"):
        synthetic_swing.run()
    assert not synthetic_swing.frames


@pytest.mark.parametrize(
    "failure", ["shape", "nan", "infinite", "opposite", "bool", "text"]
)
def test_compose_refuses_unusable_stress(synthetic_swing, failure):
    data = synthetic_swing.data
    stress = data["axial_loads_n"] / 100
    if failure == "shape":
        stress = stress[:-1]
    elif failure in {"nan", "infinite", "opposite"}:
        stress[1, 0] = {"nan": np.nan, "infinite": np.inf, "opposite": 1}[failure]
    else:
        stress = stress.astype(bool if failure == "bool" else str)
    data["axial_stress_mpa"] = stress
    with pytest.raises((TypeError, ValueError), match="stress"):
        synthetic_swing.run()
    assert not synthetic_swing.frames


def test_shell_uses_same_impact_sample_as_arrows(
    synthetic_swing, monkeypatch, tmp_path
):
    from unittest.mock import MagicMock, Mock, call

    from scripts.showcase07 import render

    swing = synthetic_swing
    update, ball = Mock(), Mock()
    swing.tl.ballat = ball
    scene = {
        "D": Mock(),
        "NT": MagicMock(),
        "cy": Mock(),
        "SK": [],
        "GE": [],
        "TLN": swing.timeline,
        "fade_for": lambda q: 1,
        "BO": Mock(),
        "tl": swing.tl,
        "sc": Mock(),
        "bpy": Mock(),
        "set_camera": Mock(),
        "update_golfer_and_shading": update,
    }
    monkeypatch.setattr("sys.argv", ["blender", "--", "shell"])
    monkeypatch.setattr(runpy, "run_path", lambda _: scene)
    render(tmp_path)
    assert update.call_args_list[-2:] == [call(5, 1)] * 2
    assert ball.call_args_list[-2:] == [call(0)] * 2
    assert swing.timeline[-1]["u"] == 4.75


def test_ribbon_depth_and_polarity_reversal():
    from scripts.showcase07 import ribbons

    points = np.array([[10.0, 20], [90.0, 20]])
    near = (points, [1, 1], -1, 12)
    far = (points, [2, 2], 1, 12)
    for pair in ((near, far), (far, near)):
        ids, stripes = ribbons((40, 100), list(pair))
        assert np.all(ids[20, 10:91] == (1 if pair[0] is near else 2))
        assert np.any(stripes)
    _, tension = ribbons((40, 100), [far])
    assert not np.any(tension)


def test_projected_shaft_fibers_reverse_with_bend():
    from types import SimpleNamespace

    from scripts.showcase07 import BONES, project

    def project_bend(bend):
        shaft = np.array([[0, 0], [20, 0], [40, bend], [60, bend], [80, bend]])
        tl = SimpleNamespace(
            cw=lambda p: p,
            px=lambda cam, points, w, h: (shaft[: len(points)], np.ones(len(points))),
            PANE={"fo": (120, 100)},
        )
        pose = SimpleNamespace(joint=lambda key: SimpleNamespace(xanchor=None))
        loads = {name: 30.0 for _, _, name, _ in BONES}
        segments = project(
            SimpleNamespace(tl=tl), pose, {"cam": {"fo": 0}}, "fo", loads
        )
        return [s[2] for s in segments[len(BONES) :]]

    assert project_bend(0) == []
    assert project_bend(5) == [1, -1, -1, 1]
    assert project_bend(-5) == [-1, 1, 1, -1]


@pytest.mark.parametrize("bad", [np.nan, np.inf, True, "invalid", -1, 5])
def test_compose_rejects_invalid_preimpact_sample(synthetic_swing, bad):
    synthetic_swing.timeline[0]["u"] = bad
    with pytest.raises((ValueError, TypeError), match="pre-impact"):
        synthetic_swing.run()


def test_compose_rejects_ambiguous_force_columns(synthetic_swing):
    synthetic_swing.data["axial_loads_n"] = synthetic_swing.data[
        "axial_loads_n"
    ].astype(bool)
    with pytest.raises((TypeError, ValueError), match="axial loads"):
        synthetic_swing.run()


@pytest.mark.parametrize("field", ["grf_net_cw", "cop_net_cw"])
@pytest.mark.parametrize("defect", ["short", "nonfinite", "bool", "wrong_axis"])
def test_rejects_invalid_arrow_samples(synthetic_swing, field, defect):
    a = synthetic_swing.data[field]
    if defect == "nonfinite":
        a[5, 2] = np.nan
    elif defect == "short":
        a = a[:5]
    elif defect == "bool":
        a = a.astype(bool)
    else:
        a = a[:, :2]
    synthetic_swing.data[field] = a
    with pytest.raises(ValueError, match=field):
        synthetic_swing.run()
    assert not synthetic_swing.frames
