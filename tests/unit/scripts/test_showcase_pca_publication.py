"""Synthetic PCA renderer input and publication regressions (#18319)."""

from __future__ import annotations

import builtins
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts.showcase_pca import render

pytestmark = pytest.mark.unit


def _inputs(tmp_path: Path, u: Any = 0, dt: Any = 0.01) -> Path:
    np.savez(
        tmp_path / "B.npz",
        spec=b"{}",
        reference_q=np.zeros((4, 1)),
        manifest=json.dumps({"dt_s": dt}),
    )
    timeline: dict[str, Any] = {"frames": [{"u": u}, {"u": 1}, {"u": 2}, {"u": 3}]}
    timeline["cam"] = {"fo": {}}
    (tmp_path / "tl_k.json").write_text(json.dumps(timeline), encoding="utf-8")
    np.savez(tmp_path / "mesh_k.npz", O=np.zeros(3))
    folder = tmp_path / "fr_k" / "fo"
    folder.mkdir(parents=True)
    for i in range(4):
        (folder / f"{i:05d}.png").write_bytes(b"synthetic frame placeholder")
    return tmp_path / "B.npz"


@pytest.mark.parametrize(
    "u",
    [
        True,
        False,
        "1",
        None,
        [],
        {},
        -0.4,
        3.1,
        4,
        1e100,
        float("nan"),
        float("inf"),
        -float("inf"),
    ],
)
def test_native_positions_are_validated_before_rounding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, u: Any
) -> None:
    bundle = _inputs(tmp_path, u=u)

    def unexpected_load(*args: Any) -> None:
        pytest.fail("invalid native position reached the model loader")

    monkeypatch.setattr(render, "load_swing", unexpected_load)
    with pytest.raises(ValueError, match="timeline"):
        render.render_video(bundle, tmp_path, "k", tmp_path / "out.mp4")
    assert not list(tmp_path.glob("out*"))


@pytest.mark.parametrize(
    "dt",
    [
        True,
        False,
        "0.01",
        None,
        [],
        {},
        0,
        -1,
        float("nan"),
        float("inf"),
        -float("inf"),
    ],
)
def test_timestep_is_rejected_before_loading_physics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dt: Any
) -> None:
    bundle = _inputs(tmp_path, dt=dt)
    original_import = builtins.__import__

    def guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "mujoco":
            pytest.fail("invalid timestep reached the physics import")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with pytest.raises(ValueError, match="dt_s"):
        render.load_swing(bundle, np.array([0, 1, 2, 3]))


@pytest.fixture
def synthetic_renderer(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Record sample/row mapping without loading a physics engine or codec."""
    trace: dict[str, Any] = {}

    def load(_bundle: Path, samples: np.ndarray) -> render.Swing:
        trace["samples"] = samples.tolist()
        return render.Swing(
            None,
            np.eye(len(samples), 4),
            samples * 0.01,
            ["HipInputZ", "NeckInputX", "LEInput", "REInput"],
            np.arange(4),
            [1, 2, 3, 4],
        )

    def images(_swing: Any, parts: Any, rows: Any, *_args: Any) -> Any:
        trace["rows"] = rows
        return iter([np.zeros((1, 1, 3), dtype=np.uint8)] * len(parts) * len(rows))

    def write(images: Any, path: Path, *_args: Any) -> tuple[str, int]:
        count = sum(1 for _ in images)
        path.write_bytes(b"synthetic video")
        return "fake", count

    monkeypatch.setattr(render, "load_swing", load)
    monkeypatch.setattr(render, "frames", images)
    monkeypatch.setattr(render, "write_mp4", write)
    return trace


def test_fractional_holds_are_drawn_and_counted_once(
    tmp_path: Path, synthetic_renderer: dict[str, Any]
) -> None:
    bundle = _inputs(tmp_path)
    timeline = json.loads((tmp_path / "tl_k.json").read_text("utf-8"))
    timeline["frames"] = [{"u": u} for u in [0, 0.2, 1, 1.2, 2, 3, 3]]
    (tmp_path / "tl_k.json").write_text(json.dumps(timeline), encoding="utf-8")
    folder = tmp_path / "fr_k" / "fo"
    for i in range(4, 7):
        (folder / f"{i:05d}.png").write_bytes(b"synthetic frame placeholder")
    assert render.render_video(bundle, tmp_path, "k", tmp_path / "out.mp4") == (
        "fake",
        21,
    )
    assert synthetic_renderer == {
        "samples": [0, 1, 2, 3],
        "rows": [0, 0, 1, 1, 2, 3, 3],
    }


@pytest.mark.parametrize("failure", ["video", "table", "foreign_table"])
def test_failed_publication_rolls_back_and_allows_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    synthetic_renderer: dict[str, Any],
) -> None:
    bundle = _inputs(tmp_path, u=0.2)
    original = render.os.link

    def fail_publish(path: Path, target: Path) -> None:
        suffix = ".mp4" if failure == "video" else ".json"
        if target == tmp_path / f"out{suffix}":
            if failure == "foreign_table":
                target.write_text("another invocation", encoding="utf-8")
            raise OSError("injected publication failure")
        original(path, target)

    with monkeypatch.context() as publication:
        publication.setattr(render.os, "link", fail_publish)
        with pytest.raises(OSError, match="injected publication failure"):
            render.render_video(bundle, tmp_path, "k", tmp_path / "out.mp4")
    if failure == "foreign_table":
        assert (tmp_path / "out.json").read_text("utf-8") == "another invocation"
        assert not (tmp_path / "out.mp4").exists()
        assert not list(tmp_path.glob("*.partial.*"))
        return
    assert not list(tmp_path.glob("out*"))
    assert render.render_video(bundle, tmp_path, "k", tmp_path / "out.mp4") == (
        "fake",
        12,
    )
    assert (tmp_path / "out.mp4").read_bytes() == b"synthetic video"
    assert json.loads((tmp_path / "out.json").read_text("utf-8"))
    assert not list(tmp_path.glob("*.partial.*"))


@pytest.mark.parametrize("suffix", ["mp4", "json"])
def test_foreign_staging_file_survives_interleaved_creation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    suffix: str,
    synthetic_renderer: dict[str, Any],
) -> None:
    bundle = _inputs(tmp_path)
    foreign = tmp_path / f"out.partial.{suffix}"
    original_load = render.load_swing
    original_write = render.write_mp4

    def load(*args: Any) -> render.Swing:
        swing = original_load(*args)
        if suffix == "mp4":
            foreign.write_bytes(b"another invocation")
        return swing

    def write(*args: Any) -> tuple[str, int]:
        result = original_write(*args)
        if suffix == "json":
            foreign.write_bytes(b"another invocation")
        return result

    monkeypatch.setattr(render, "load_swing", load)
    monkeypatch.setattr(render, "write_mp4", write)
    with pytest.raises(FileExistsError):
        render.render_video(bundle, tmp_path, "k", tmp_path / "out.mp4")
    assert foreign.read_bytes() == b"another invocation"
    assert list(tmp_path.glob("out*")) == [foreign]


@pytest.mark.parametrize(
    ("suffix", "fail_table"), [("mp4", False), ("json", False), ("mp4", True)]
)
def test_consumed_staging_path_can_be_reused_without_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    suffix: str,
    fail_table: bool,
    synthetic_renderer: dict[str, Any],
) -> None:
    bundle = _inputs(tmp_path)
    foreign = tmp_path / f"out.partial.{suffix}"
    original_link = render.os.link
    original_unlink = Path.unlink

    def link(path: Path, target: Path) -> None:
        if fail_table and target == tmp_path / "out.json":
            raise OSError("injected table publication failure")
        original_link(path, target)

    def interleaved_unlink(path: Path, missing_ok: bool = False) -> None:
        original_unlink(path, missing_ok=missing_ok)
        if path == foreign:
            path.write_bytes(b"another invocation")

    monkeypatch.setattr(render.os, "link", link)
    monkeypatch.setattr(Path, "unlink", interleaved_unlink)
    if fail_table:
        with pytest.raises(OSError, match="injected table publication failure"):
            render.render_video(bundle, tmp_path, "k", tmp_path / "out.mp4")
        assert not (tmp_path / "out.mp4").exists()
        assert not (tmp_path / "out.json").exists()
    else:
        assert render.render_video(bundle, tmp_path, "k", tmp_path / "out.mp4") == (
            "fake",
            12,
        )
        assert (tmp_path / "out.mp4").read_bytes() == b"synthetic video"
        assert json.loads((tmp_path / "out.json").read_text("utf-8"))
    assert foreign.read_bytes() == b"another invocation"
    assert list(tmp_path.glob("*.partial.*")) == [foreign]


@pytest.mark.parametrize("suffix", ["mp4", "json"])
def test_final_file_created_after_preflight_is_not_overwritten(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    suffix: str,
    synthetic_renderer: dict[str, Any],
) -> None:
    bundle = _inputs(tmp_path)
    foreign = tmp_path / f"out.{suffix}"
    original_load = render.load_swing

    def load(*args: Any) -> render.Swing:
        foreign.write_bytes(b"another invocation")
        return original_load(*args)

    monkeypatch.setattr(render, "load_swing", load)
    with pytest.raises(FileExistsError):
        render.render_video(bundle, tmp_path, "k", tmp_path / "out.mp4")
    assert foreign.read_bytes() == b"another invocation"
    assert list(tmp_path.glob("out*")) == [foreign]


def test_delayed_invocation_keeps_the_completed_outputs_of_another(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthetic_renderer: dict[str, Any],
) -> None:
    bundle = _inputs(tmp_path)
    out = tmp_path / "out.mp4"
    original_load = render.load_swing
    completed: dict[str, bytes] = {}

    def load(*args: Any) -> render.Swing:
        monkeypatch.setattr(render, "load_swing", original_load)
        render.render_video(bundle, tmp_path, "k", out)
        out.write_bytes(b"first finisher")
        completed.update({p.name: p.read_bytes() for p in tmp_path.glob("out*")})
        return original_load(*args)

    monkeypatch.setattr(render, "load_swing", load)
    with pytest.raises(FileExistsError):
        render.render_video(bundle, tmp_path, "k", out)
    assert sorted(completed) == ["out.json", "out.mp4"]
    assert {p.name: p.read_bytes() for p in tmp_path.glob("out*")} == completed
