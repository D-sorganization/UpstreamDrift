"""Synthetic regressions for the tracked baked-scene hair consumer (#18391)."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from scripts.showcase_frames.__main__ import main
from scripts.showcase_frames.job import RenderJob

pytestmark = pytest.mark.unit


def test_cli_selects_tracked_scene_by_default(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(
        "scripts.showcase_frames.__main__.render", lambda job: seen.append(job) or 2
    )
    assert (
        main(["--blender", "blender", "--work", str(tmp_path), "--key", "synthetic"])
        == 0
    )
    assert (
        seen[0].scene == Path(__file__).parents[3] / "scripts/showcase_frames/scene.py"
    )


def _scene():
    from scripts.showcase_frames.scene import PARTS

    objects = {name: SimpleNamespace(type="MESH") for name in PARTS}
    objects.update({pane: SimpleNamespace(type="CAMERA") for pane in ("fo", "dtl")})

    class Scene(dict):
        render = SimpleNamespace(engine="CYCLES", image_settings=SimpleNamespace())
        cycles = SimpleNamespace(samples=36)
        collection = object()
        frame_start, frame_end = 1, 20

        def frame_set(self, frame):
            self.frame_current = frame

    scene = Scene(
        showcase_parts=json.dumps({name: name for name in PARTS}),
        showcase_cameras=json.dumps({pane: pane for pane in ("fo", "dtl")}),
    )
    scene.objects = objects
    return scene


def test_tracked_consumer_adds_hair_before_each_view(tmp_path, monkeypatch):
    from scripts.showcase_frames import scene as consumer

    scene = _scene()
    events = []
    stale = tmp_path / "fo" / "00000.png"
    stale.parent.mkdir()
    stale.write_bytes(b"old cap frame")
    monkeypatch.setattr(
        consumer, "build", lambda parts, link: events.append(("hair", parts, link))
    )

    def render(**kwargs):
        assert events[0][0] == "hair"
        events.append(("render", scene.frame_current, scene.camera))
        Path(scene.render.filepath).write_bytes(b"synthetic")
        return {"FINISHED"}

    monkeypatch.setitem(
        sys.modules,
        "bpy",
        SimpleNamespace(ops=SimpleNamespace(render=SimpleNamespace(render=render))),
    )
    timeline = {"frames": [{"frame": 2}, {"frame": 12}], "keys": [0, 1]}
    consumer.render_loaded(scene, timeline, tmp_path, "keys", 1)
    assert len(events) == 5
    assert events[0][1]["hair"] is scene.objects["hair"]
    assert events[0][2] is scene.collection
    assert sorted(
        p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.png")
    ) == ["dtl/00000.png", "dtl/00001.png", "fo/00000.png", "fo/00001.png"]
    assert [e[1] for e in events[1:]] == [2, 2, 12, 12]
    assert stale.read_bytes() == b"synthetic"


@pytest.mark.parametrize(
    "defect", ["missing_head", "wrong_camera", "wrong_engine", "bad_frame"]
)
def test_defective_scene_fails_before_hair_or_render(tmp_path, monkeypatch, defect):
    from scripts.showcase_frames import scene as consumer

    scene = _scene()
    timeline = {"frames": [{"frame": 2}], "keys": [0]}
    if defect == "missing_head":
        del scene.objects["head"]
    elif defect == "wrong_camera":
        scene.objects["dtl"].type = "MESH"
    elif defect == "wrong_engine":
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    else:
        timeline["frames"][0]["frame"] = 200
    monkeypatch.setattr(
        consumer, "build", lambda *args: pytest.fail("mutated defective scene")
    )
    with pytest.raises(ValueError):
        consumer.render_loaded(scene, timeline, tmp_path, "keys", 1)


def test_default_route_requires_baked_scene_without_unused_pose_exports(tmp_path):
    script = Path(__file__).parents[3] / "scripts/showcase_frames/scene.py"
    job = RenderJob(script, script, tmp_path, "synthetic", "keys", 1)
    job.timeline.write_text('{"frames":[{"frame":1}],"keys":[0]}')
    assert job.missing_inputs() == [tmp_path / "scene_synthetic.blend"]
