"""Synthetic end-to-end checks for fitted showcase inputs (#17978)."""

from hashlib import sha256
from pathlib import Path
import subprocess
from typing import Any

import cv2
import numpy as np
import pytest

from src.shared.python.showcase.side_by_side_cli import (
    EXIT_CONTRACT_ERROR,
    build_pacing_schedule,
    main,
)
from tests.unit.motion_capture.test_swinglab_parsers import _make_c3d, _make_rw3

pytestmark = pytest.mark.unit


def _fit(root: Path, ext: str) -> tuple[Path, Path]:
    source = root / f"swing.{ext}"
    fit = root / "fit.npz"
    points = np.ones((24, 1, 3))
    source.write_bytes(
        _make_c3d(points, ("GRIP",))
        if ext == "c3d"
        else _make_rw3(points, ("GRIP",)).encode()
    )
    rng = np.random.default_rng(17978)
    xyz = rng.normal(size=(24, 19, 3)) * 0.25
    xyz[:, :, 2] += 1
    np.savez(
        fit,
        source_sha256=sha256(source.read_bytes()).hexdigest(),
        impact_frame=16,
        joints_m=xyz,
        grip_wrench=rng.normal(size=(24, 6)),
        ground_wrench=rng.normal(size=(24, 6)),
    )
    return source, fit


@pytest.mark.parametrize("ext", ["rw3", "c3d"])
def test_encodes_both_fitted_formats(tmp_path: Path, ext: str) -> None:
    source, fit = _fit(tmp_path, ext)
    output = tmp_path / "clip.mp4"
    args = [str(source), str(output)]
    if ext == "c3d":
        fit.rename(f"{source}.showcase.npz")
    else:
        args.extend(["--fit", str(fit)])
    assert main(args) == 0
    probe = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "stream=codec_name,codec_tag_string,pix_fmt",
    ]
    stream = subprocess.check_output(
        [*probe, "-of", "csv=p=0", str(output)],
        text=True,
    )
    assert stream.strip() == "h264,avc1,yuv420p"
    video = cv2.VideoCapture(str(output))
    try:
        assert video.get(cv2.CAP_PROP_FPS) == 30
        frames = []
        while True:
            ok, frame = video.read()
            if not ok:
                break
            assert frame.shape == (1080, 1920, 3)
            frames.append(sha256(frame.tobytes()).digest())
        assert len(set(frames)) == len(frames) == 10
    finally:
        video.release()


def test_wrong_fit_leaves_previous_video_intact(tmp_path: Path) -> None:
    source, fit = _fit(tmp_path, "c3d")
    source.write_bytes(source.read_bytes() + b"modified")
    output = tmp_path / "clip.mp4"
    output.write_bytes(b"previous")
    assert main([str(source), str(output), "--fit", str(fit)]) == EXIT_CONTRACT_ERROR
    assert output.read_bytes() == b"previous"


def test_contact_between_video_ticks_is_rendered_once() -> None:
    ticks = build_pacing_schedule([i / 96 for i in range(137)], 101)
    assert [tick.index for tick in ticks if tick.source_time_s == 101 / 96] == [63]


@pytest.mark.parametrize(
    "key,value",
    [
        ("impact_frame", True),
        ("joints_m", np.zeros((25, 19, 3))),
        ("ground_wrench", np.full((24, 6), np.nan)),
    ],
)
def test_misaligned_fit_rejected(tmp_path: Path, key: str, value: object) -> None:
    source, fit = _fit(tmp_path, "c3d")
    with np.load(fit) as data:
        fields: dict[str, Any] = dict(data)
    fields.update({key: value})
    np.savez(fit, **fields)
    output = tmp_path / "clip.mp4"
    assert main([str(source), str(output), "--fit", str(fit)]) == EXIT_CONTRACT_ERROR
    assert not output.exists()
