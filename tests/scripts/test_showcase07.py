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
