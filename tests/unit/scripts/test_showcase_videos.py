"""Overlay helpers and the one-command video build, on synthetic frames (#18279)."""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path
from typing import Any

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
Image = pytest.importorskip("PIL.Image")

from scripts.showcase_videos import __main__ as cli  # noqa: E402
from scripts.showcase_videos import build, camera, draw, videos  # noqa: E402

pytestmark = pytest.mark.unit

CAMERA = {"eye": [-6.0, 0.0, 1.0], "at": [0.0, 0.0, 1.0], "fov": 30.0}


def _work(folder: Path, count: int = 4) -> Path:
    """A tiny synthetic work folder: flat grey frames and two cameras."""
    folder.mkdir()
    timeline: dict[str, Any] = {
        "frames": [{"frame": i, "ball": [0.0, 0.1 * i, 1.0]} for i in range(count)],
        "cam": {"fo": CAMERA, "dtl": {**CAMERA, "eye": [0.0, 6.0, 1.0]}},
        "pane": {"fo": [64, 48], "dtl": [32, 48]},
        "keys": [0, count - 1],
    }
    (folder / "tl_demo.json").write_text(json.dumps(timeline), encoding="utf-8")
    for kind in ("fr_demo", "ks_demo"):
        for name, size in timeline["pane"].items():
            (folder / kind / name).mkdir(parents=True)
            samples = range(count) if kind == "fr_demo" else timeline["keys"]
            for i in samples:
                Image.new("RGB", tuple(size), (90, 90, 90)).save(
                    folder / kind / name / f"{i:05d}.png"
                )
    return folder


def _writer(frames: Iterator[Any], path: Path, fps: float, size: Any) -> Any:
    count = sum(1 for frame in frames if frame.shape == (size[1], size[0], 3))
    path.write_bytes(b"video %d" % count)
    return "libx264", count


def test_target_projects_to_the_pane_centre_and_up_is_up() -> None:
    view = camera.Camera((-6.0, 0.0, 1.0), (0.0, 0.0, 1.0), 30.0, 64, 48)
    pixels, depth = view.project([[0.0, 0.0, 1.0], [0.0, 0.0, 1.5]])
    assert pixels[0] == pytest.approx([32.0, 24.0])
    assert pixels[1][1] < pixels[0][1]
    assert depth == pytest.approx([6.0, 6.0])


def test_bad_camera_is_refused() -> None:
    with pytest.raises(ValueError):
        camera.Camera((0.0, 0.0, 1.0), (0.0, 0.0, 2.0), 30.0, 64, 48)
    with pytest.raises(ValueError):
        camera.Camera((-6.0, 0.0, 1.0), (0.0, 0.0, 1.0), 0.0, 64, 48)


def test_polyline_marks_the_projected_path_only() -> None:
    view = camera.Camera((-6.0, 0.0, 1.0), (0.0, 0.0, 1.0), 30.0, 64, 48)
    blank = np.zeros((48, 64, 3), np.uint8)
    drawn = draw.polyline(blank, view, [[0, -0.5, 1], [0, 0.5, 1]], (255, 0, 0))
    assert drawn[24, 32, 0] > 200
    assert drawn[2, 2].sum() == 0
    assert blank.sum() == 0


def test_one_command_writes_videos_and_a_manifest(tmp_path: Path) -> None:
    work, out = _work(tmp_path / "work"), tmp_path / "out"
    path = build.build(work, out, "demo", commit="a" * 40, writer=_writer, mode="keys")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["commit"] == "a" * 40
    assert manifest["videos"]["ball-path"]["frames"] == 2
    assert set(manifest["outputs"]) == {f"{n}.mp4" for n in videos.VIDEOS}
    assert "tl_demo.json" in manifest["inputs"]
    assert "ks_demo/fo/00000.png" in manifest["inputs"]
    assert str(tmp_path) not in path.read_text(encoding="utf-8")


def test_missing_frame_stops_before_any_video_is_written(tmp_path: Path) -> None:
    work, out = _work(tmp_path / "work"), tmp_path / "out"
    (work / "fr_demo" / "dtl" / "00002.png").unlink()
    with pytest.raises(FileNotFoundError):
        build.build(work, out, "demo", commit="c" * 40, writer=_writer)
    assert not out.exists()


def test_unknown_video_and_output_inside_work_are_refused(tmp_path: Path) -> None:
    work = _work(tmp_path / "work")
    with pytest.raises(ValueError, match="unknown video"):
        build.build(work, tmp_path / "o", "demo", commit="d" * 40, names=["nope"])
    with pytest.raises(ValueError, match="outside"):
        build.build(work, work / "out", "demo", commit="d" * 40)


def test_cli_lists_every_video_and_requires_arguments(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["--list"]) == 0
    listed = capsys.readouterr().out
    assert all(name in listed for name in videos.VIDEOS)
    with pytest.raises(SystemExit):
        cli.main([])
