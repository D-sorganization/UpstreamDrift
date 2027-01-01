"""Both panels follow one physics sample, without Blender or an OpenGL driver."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import pytest

from scripts import inertia_showcase as show
from scripts import inertia_showcase_golfer as golfer
from scripts import inertia_showcase_plate as plates
from scripts import inertia_showcase_render as rendering
from src.engines.physics_engines.mujoco.python.inertia_view_export import (
    MujocoBodyPoses,
)
from src.shared.python.body_part_viz.inertia_export import (
    InertiaView,
    build_inertia_view,
)
from src.shared.python.model_appearance.canonical_golfer_gate import (
    require_canonical_golfer,
)
from src.shared.python.model_appearance.golfer_model_versions import (
    deprecated_parts,
)
from src.shared.python.motion_matching.same_input import InputBundle

pytestmark = [pytest.mark.unit, pytest.mark.requires_mujoco]


@pytest.fixture(scope="module")
def short() -> InputBundle:
    """Two clearly different poses of the public example."""
    full = show.example()
    return replace(
        full,
        reference_q=full.reference_q[[0, 18]],
        reference_v=full.reference_v[[0, 18]],
        efforts=full.efforts[:1],
    )


@pytest.fixture(scope="module")
def view(short: InputBundle) -> InertiaView:
    built = build_inertia_view(
        short.spec_bytes,
        short.reference_q,
        MujocoBodyPoses(short.spec_bytes),
        np.arange(2),
    )
    built.document["engine_version"] = "synthetic"
    return built


def _cameras(view: InertiaView) -> dict[str, rendering.Camera]:
    return {pane: rendering.Camera.fit(a, view) for pane, _, a in golfer.PANES}


@pytest.fixture(scope="module")
def exported(
    short: InputBundle, view: InertiaView, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, np.ndarray]:
    work = tmp_path_factory.mktemp("golfer")
    return work, golfer.export_golfer(short, work, _cameras(view))


def test_example_is_the_current_golfer_model() -> None:
    spec = json.loads(show.example().spec_bytes)
    assert not deprecated_parts(spec)
    require_canonical_golfer(spec)


def test_skin_export_draws_the_current_golfer_at_each_physics_sample(
    short: InputBundle, view: InertiaView, exported: tuple[Path, np.ndarray]
) -> None:
    work, origin = exported
    static = json.loads((work / f"static_{golfer.KEY}.json").read_text("utf-8"))
    skins = {s["name"] for s in static["skins"]}
    assert {"body_skin_skin", "hand_skin_L", "hand_skin_R"} <= skins
    with np.load(work / f"mesh_{golfer.KEY}.npz") as mesh:
        vertices, centres, turns = mesh["V"], mesh["X"], mesh["R"]
    assert not np.allclose(vertices[0], vertices[1], atol=1e-3)
    # Club parts must ride the physics club frame of their own sample.
    head = [g["name"] for g in static["geoms"]].index("visual_vmesh_10_head")
    pose = MujocoBodyPoses(short.spec_bytes)
    (name,) = [n for n in pose(short.reference_q[0]) if n.endswith("Clubface Vector")]
    local = []
    for i, q in enumerate(short.reference_q):
        frame = pose(np.asarray(q))[name]
        local.append(frame[:3, :3].T @ (centres[i, head] + origin - frame[:3, 3]))
    assert turns.shape[:2] == centres.shape[:2]
    np.testing.assert_allclose(local[0], local[1], atol=2e-2)
    timeline = json.loads((work / f"tl_{golfer.KEY}.json").read_text("utf-8"))
    assert [f["u"] for f in timeline["frames"]] == [0, 1]
    for pane, camera in _cameras(view).items():
        np.testing.assert_allclose(timeline["cam"][pane]["eye"], camera.eye - origin)
        np.testing.assert_allclose(timeline["cam"][pane]["at"], camera.at - origin)
        assert timeline["cam"][pane]["fov"] == pytest.approx(camera.fov_deg)
        assert timeline["pane"][pane] == [rendering.SIZE, rendering.SIZE]


def test_course_ground_is_under_the_golfers_soles(
    exported: tuple[Path, np.ndarray],
) -> None:
    work, _ = exported
    static = json.loads((work / f"static_{golfer.KEY}.json").read_text("utf-8"))
    with np.load(work / f"mesh_{golfer.KEY}.npz") as mesh:
        centres, turns = mesh["X"], mesh["R"]
    lowest = min(
        (np.array(g["verts"]) @ turns[0, i].reshape(3, 3).T + centres[0, i])[:, 2].min()
        for i, g in enumerate(static["geoms"])
        if "sole" in g["name"]
    )
    assert lowest == pytest.approx(0.0, abs=5e-3)


def test_missing_blender_stops_without_a_substitute(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("BLENDER", raising=False)
    monkeypatch.setattr(golfer.shutil, "which", lambda _: None)
    with pytest.raises(FileNotFoundError, match="Blender"):
        golfer.find_blender(None)
    with pytest.raises(FileNotFoundError, match="Blender"):
        golfer.find_blender(tmp_path / "absent")


def _fake_blender(command: list[str], **_: Any) -> subprocess.CompletedProcess:
    """Write a frame whose grey level names its sample and pane."""
    work = Path(command[command.index("--") + 1])
    for value, (pane, _, _) in enumerate(golfer.PANES):
        folder = work / f"fr_{golfer.KEY}" / pane
        folder.mkdir(parents=True)
        for i in range(2):
            level = 100 + 10 * value + i
            size = (rendering.SIZE, rendering.SIZE)
            Image.new("RGB", size, (level,) * 3).save(folder / f"{i:05d}.png")
    return subprocess.CompletedProcess(command, 0)


def test_incomplete_blender_output_is_refused(tmp_path: Path) -> None:
    (tmp_path / f"tl_{golfer.KEY}.json").write_text('{"frames": [{}]}')
    with pytest.raises(RuntimeError, match="frame"):
        golfer.render_golfer(
            Path("blender"),
            tmp_path,
            run=lambda c, **_: subprocess.CompletedProcess(c, 0),
        )


def test_render_pairs_each_blender_frame_with_its_own_sample(
    short: InputBundle,
    view: InertiaView,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import imageio.v2 as imageio
    import mujoco as mj
    from src.tools.native_viewer_export import core

    plated: list[tuple[int, int]] = []
    solids: list[int] = []

    class Renderer:
        def __init__(self, *_: Any) -> None:
            self.scene = SimpleNamespace(camera=[])

        def __enter__(self) -> Renderer:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def update_scene(self, _: Any) -> None:
            return None

        def render(self) -> np.ndarray:
            return np.zeros((rendering.SIZE, rendering.SIZE, 3), dtype=np.uint8)

    class Reader:
        def get_meta_data(self) -> dict[str, Any]:
            return {"size": (plates.WIDTH, plates.HEIGHT), "fps": 1 / short.dt_s}

        def iter_data(self) -> range:
            return range(2)

        def close(self) -> None:
            return None

    monkeypatch.setattr(mj, "Renderer", Renderer)
    monkeypatch.setattr(
        core,
        "imageio_writer",
        lambda *_, **__: SimpleNamespace(append_data=len, close=lambda: None),
    )
    monkeypatch.setattr(imageio, "get_reader", lambda *_: Reader())
    monkeypatch.setattr(golfer.subprocess, "run", _fake_blender)
    monkeypatch.setattr(golfer, "find_blender", lambda _: Path("blender"))
    monkeypatch.setattr(golfer, "export_golfer", lambda *_: np.zeros(3))
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / f"tl_{golfer.KEY}.json").write_text('{"frames": [0, 1]}')
    monkeypatch.setattr(
        rendering, "draw_solids", lambda _scene, _view, i: solids.append(i)
    )
    monkeypatch.setattr(
        plates,
        "plate",
        lambda skin, _s, _c, _v, i, _f: plated.append((int(skin[0, 0, 0]), i)) or skin,
    )
    out = rendering.render(short, view, tmp_path / "work", tmp_path, None)

    assert plated == [(100, 0), (101, 1), (110, 0), (111, 1)]
    assert solids == [0, 1, 0, 1]
    assert sorted(out) == ["front", "oblique"]


def test_plate_marks_the_requested_samples_centres(
    view: InertiaView, monkeypatch: pytest.MonkeyPatch
) -> None:
    marks: list[tuple[float, float, bool]] = []
    monkeypatch.setattr(
        plates,
        "_marker",
        lambda _draw, x, y, system: marks.append((x, y, system)),
    )
    camera = rendering.Camera.fit(32.0, view)
    blank = np.zeros((rendering.SIZE, rendering.SIZE, 3), dtype=np.uint8)
    plates.plate(blank, blank, camera, view, 1, 24.0)

    top, count = 129, len(view.positions_m[1])
    system = camera.project(view.whole_body_com_m[1]) + [0, top]
    solids = camera.project(view.positions_m[1]) + [rendering.SIZE, top]
    assert not np.allclose(view.positions_m[0], view.positions_m[1])
    np.testing.assert_allclose(marks[0][:2], system)
    np.testing.assert_allclose([m[:2] for m in marks[1 : count + 1]], solids)
    np.testing.assert_allclose(marks[count + 1][:2], system + [rendering.SIZE, 0])


def test_plate_names_the_current_golfer(
    view: InertiaView, monkeypatch: pytest.MonkeyPatch
) -> None:
    written: list[str] = []
    original = ImageDraw.ImageDraw.text

    def record(self: Any, xy: Any, text: str, *args: Any, **kwargs: Any) -> None:
        written.append(text)
        original(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    blank = np.zeros((rendering.SIZE, rendering.SIZE, 3), dtype=np.uint8)
    plates.plate(blank, blank, rendering.Camera.fit(32.0, view), view, 0, 24.0)
    assert "Current Golfer, Blender Cycles" in written
    assert not [t for t in written if "Deprecated" in t or "LIGHTWEIGHT" in t]


def test_render_without_a_report_is_refused(tmp_path: Path) -> None:
    out = tmp_path / "unverified"
    assert show.main(["build", str(out)]) == 0
    with pytest.raises(ValueError, match="report"):
        show.main(["render", str(out)])
    assert not (out / "clips").exists()
