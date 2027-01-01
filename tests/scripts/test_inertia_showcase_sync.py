"""Both panels follow one physics sample, without needing an OpenGL driver."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import ImageDraw
import pytest

from scripts import inertia_showcase as show
from scripts import inertia_showcase_plate as plates
from scripts import inertia_showcase_render as rendering
from src.engines.physics_engines.mujoco.python.inertia_view_export import (
    MujocoBodyPoses,
)
from src.shared.python.body_part_viz.inertia_export import (
    InertiaView,
    build_inertia_view,
)
from src.shared.python.model_appearance.skinned_body import build_skinned_body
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


def test_render_poses_skin_and_solids_at_the_same_sample(
    short: InputBundle,
    view: InertiaView,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import imageio.v2 as imageio
    import mujoco as mj
    from src.tools.native_viewer_export import core

    skins: list[tuple[np.ndarray, np.ndarray]] = []
    solids: list[int] = []
    plated: list[int] = []

    class Renderer:
        def __init__(self, *_: Any) -> None:
            self.scene = SimpleNamespace(camera=[])

        def __enter__(self) -> Renderer:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def update_scene(self, data: Any) -> None:
            skins.append((data.xpos.copy(), data.xmat.copy()))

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
    monkeypatch.setattr(
        rendering, "draw_solids", lambda _scene, _view, i: solids.append(i)
    )
    monkeypatch.setattr(
        plates,
        "plate",
        lambda skin, _solid, _camera, _view, i, _fps: plated.append(i) or skin,
    )
    rendering.render(short, view, 32.0, tmp_path / "pair.mp4")

    assert solids == plated == [0, 1]
    body = build_skinned_body(
        json.loads(short.spec_bytes),
        spec_sha256=short.spec_sha256,
        sides=24,
    )
    names = [
        name for i, name in enumerate(body.bone_names) if (body.joints[:, 0] == i).any()
    ]
    pose = MujocoBodyPoses(short.spec_bytes)
    model, _ = rendering._skin(short)
    for (positions, matrices), q in zip(skins, short.reference_q, strict=True):
        world = pose(np.asarray(q))
        for j, name in enumerate(names):
            rest = body.rest_poses[body.bone_names.index(name)]
            expected = world[name] @ np.linalg.inv(rest)
            bone = j + 1  # body 0 is the world
            # MuJoCo recentres mesh geoms, not their mocap bodies.
            np.testing.assert_allclose(positions[bone], expected[:3, 3], atol=1e-9)
            np.testing.assert_allclose(
                matrices[bone].reshape(3, 3), expected[:3, :3], atol=1e-9
            )
    assert model.nbody == len(names) + 1
    assert not np.allclose(skins[0][1], skins[1][1])


def _camera(view: InertiaView) -> rendering.Camera:
    return rendering.Camera.fit(32.0, view)


def test_plate_marks_the_requested_samples_centres(
    view: InertiaView, monkeypatch: pytest.MonkeyPatch
) -> None:
    marks: list[tuple[float, float, bool]] = []
    monkeypatch.setattr(
        plates,
        "_marker",
        lambda _draw, x, y, system: marks.append((x, y, system)),
    )
    camera = _camera(view)
    blank = np.zeros((rendering.SIZE, rendering.SIZE, 3), dtype=np.uint8)
    plates.plate(blank, blank, camera, view, 1, 24.0)

    top, count = 129, len(view.positions_m[1])
    system = camera.project(view.whole_body_com_m[1]) + [0, top]
    solids = camera.project(view.positions_m[1]) + [rendering.SIZE, top]
    assert not np.allclose(view.positions_m[0], view.positions_m[1])
    np.testing.assert_allclose(marks[0][:2], system)
    np.testing.assert_allclose([m[:2] for m in marks[1 : count + 1]], solids)
    np.testing.assert_allclose(marks[count + 1][:2], system + [rendering.SIZE, 0])


def test_every_plate_is_stamped_as_a_lightweight_preview(
    view: InertiaView, monkeypatch: pytest.MonkeyPatch
) -> None:
    written: list[str] = []
    original = ImageDraw.ImageDraw.text

    def record(self: Any, xy: Any, text: str, *args: Any, **kwargs: Any) -> None:
        written.append(text)
        original(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    blank = np.zeros((rendering.SIZE, rendering.SIZE, 3), dtype=np.uint8)
    for i in range(2):
        written.clear()
        plates.plate(blank, blank, _camera(view), view, i, 24.0)
        assert "LIGHTWEIGHT PREVIEW" in written
        assert "Deprecated Loft Stand-In Mesh" in written


def test_clip_names_carry_the_lightweight_suffix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake(*args: Any) -> dict[str, Any]:
        args[3].write_bytes(b"clip")
        return {"fps": 24}

    monkeypatch.setattr(show, "render", fake)
    out = tmp_path / "named"
    assert show.main(["all", str(out)]) == 0
    assert sorted(p.name for p in (out / "clips").iterdir()) == [
        f"{angle}_LIGHTWEIGHT_PREVIEW.{kind}"
        for angle in ("front", "oblique")
        for kind in ("json", "mp4")
    ]


def test_render_without_a_report_is_refused(tmp_path: Path) -> None:
    out = tmp_path / "unverified"
    assert show.main(["build", str(out)]) == 0
    with pytest.raises(ValueError, match="report"):
        show.main(["render", str(out)])
    assert not (out / "clips").exists()
