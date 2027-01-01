"""Fail-closed Blender frame launcher and lightweight stamp (#18279)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from scripts.showcase_frames.__main__ import main
from scripts.showcase_frames.job import RenderJob, render
from scripts.showcase_frames.lightweight import lightweight_path, stamp_lightweight

pytestmark = pytest.mark.unit


def _job(tmp_path: Path, mode: str = "keys") -> RenderJob:
    timeline = {"frames": [{}, {}, {}], "keys": [0, 2]}
    (tmp_path / "tl_swing.json").write_text(json.dumps(timeline), encoding="utf-8")
    (tmp_path / "static_swing.json").write_text(json.dumps({"geoms": []}))
    for name in ("mesh_swing.npz", "scene.py", "blender"):
        (tmp_path / name).write_bytes(b"x")
    return RenderJob(
        blender=tmp_path / "blender",
        scene=tmp_path / "scene.py",
        work=tmp_path,
        key="swing",
        mode=mode,
        samples=36,
    )


def _blender(job: RenderJob, samples: tuple[int, ...], code: int = 0):
    """A stand-in for Blender that writes the given samples and exits ``code``."""

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        assert command[-4:] == ["--", job.key, job.mode, "36"]
        assert command[command.index("--python-exit-code") + 1] == "1"
        assert kwargs["env"]["SHOWCASE_WORK"] == str(job.work.resolve())  # type: ignore[index]
        for pane in ("fo", "dtl"):
            folder = job.frame_folder / pane
            folder.mkdir(parents=True, exist_ok=True)
            for i in samples:
                (folder / f"{i:05d}.png").write_bytes(b"png")
        return subprocess.CompletedProcess(command, code)

    return run


@pytest.mark.parametrize(
    ("mode", "samples", "folder"),
    [("keys", (0, 2), "ks_swing"), ("full", (0, 1, 2), "fr_swing")],
)
def test_render_counts_every_expected_frame(tmp_path, mode, samples, folder) -> None:
    job = _job(tmp_path, mode)
    assert render(job, run=_blender(job, samples)) == 2 * len(samples)
    assert job.frame_folder == tmp_path / folder


def test_missing_frames_fail_even_when_blender_exits_zero(tmp_path) -> None:
    job = _job(tmp_path, "full")
    with pytest.raises(RuntimeError, match="2 frame"):
        render(job, run=_blender(job, (0, 1)))


def test_blender_error_exit_fails(tmp_path) -> None:
    job = _job(tmp_path)
    with pytest.raises(RuntimeError, match="exit code 1"):
        render(job, run=_blender(job, (0, 2), code=1))


@pytest.mark.parametrize("name", ["blender", "scene.py", "mesh_swing.npz"])
def test_missing_input_stops_before_blender_runs(tmp_path, name) -> None:
    job = _job(tmp_path)
    (tmp_path / name).unlink()

    def never(*args: object, **kwargs: object) -> subprocess.CompletedProcess:
        raise AssertionError("Blender must not start")

    with pytest.raises(FileNotFoundError, match=name):
        render(job, run=never)


@pytest.mark.parametrize(
    "change", [{"mode": "preview"}, {"samples": 0}, {"key": "../swing"}]
)
def test_job_rejects_bad_arguments(tmp_path, change) -> None:
    good = vars(_job(tmp_path))
    with pytest.raises(ValueError):
        RenderJob(**{**good, **change})


@pytest.mark.parametrize("samples", [True, 2.5, float("nan"), "36"])
def test_job_rejects_non_integer_samples(tmp_path, samples) -> None:
    good = vars(_job(tmp_path))
    with pytest.raises(TypeError, match="samples"):
        RenderJob(**{**good, "samples": samples})


@pytest.mark.parametrize(
    "timeline", ["{", "{}", '{"frames": [], "keys": []}', '{"frames":[1],"keys":[4]}']
)
def test_bad_timeline_is_rejected(tmp_path, timeline) -> None:
    job = _job(tmp_path)
    (tmp_path / "tl_swing.json").write_text(timeline, encoding="utf-8")
    with pytest.raises(ValueError, match="tl_swing.json"):
        render(job, run=_blender(job, (0,)))


def test_cli_fails_closed_without_blender(tmp_path, monkeypatch, capsys) -> None:
    _job(tmp_path)
    monkeypatch.delenv("BLENDER", raising=False)
    monkeypatch.setattr("shutil.which", lambda name: None)
    argv = ["--scene", str(tmp_path / "scene.py"), "--work", str(tmp_path)]
    assert main([*argv, "--key", "swing"]) == 2
    assert "Blender not found" in capsys.readouterr().err


def test_lightweight_name_is_marked_once() -> None:
    marked = lightweight_path(Path("out/video.mp4"))
    assert marked == Path("out/video_LIGHTWEIGHT_PREVIEW.mp4")
    assert lightweight_path(marked) == marked


def test_lightweight_stamp_draws_on_a_copy() -> None:
    frame = np.zeros((360, 640, 3), np.uint8)
    stamped = stamp_lightweight(frame)
    assert stamped.shape == frame.shape and stamped[:80].max() > 200
    assert not frame.any()
    with pytest.raises(ValueError):
        stamp_lightweight(np.zeros((360, 640), np.uint8))
