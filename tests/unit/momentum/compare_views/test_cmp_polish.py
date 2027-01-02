"""Title clear of the legend, large golfers in stack views, one full contact sheet."""

import json

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("pyvista")

from src.shared.python.momentum.compare_views import capture, data, scenes, views
from src.shared.python.momentum.core.compare import compare, synthetic_pair, to_wire
from src.shared.python.momentum.render import layout
from src.shared.python.momentum.render.pose import synthetic_pose

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def pair() -> data.Pair:
    comparison = compare(*synthetic_pair(gain=1.4), samples_per_phase=4)
    wire = json.loads(json.dumps(to_wire(comparison)))
    pose = synthetic_pose(len(comparison.subject.frames))
    return data.Pair.build(wire, pose, pose)


def test_long_title_stops_before_the_legend() -> None:
    width, footer = 1056, 128
    main = Image.new("RGB", (width, 1080 - footer), "#ff0000")
    title = "Angular Momentum Torus: Subject and Reference"
    text = layout.PanelText(title, "M", (("a", "#00ff00"),))
    frame = np.asarray(layout.compose_view(main, None, text, footer_px=footer))
    assert (frame[24:78, width - 8 : width] == (255, 0, 0)).all()
    assert not (frame[24:78, 32 : width - 8] == (255, 0, 0)).all()


@pytest.mark.parametrize("name", ["torus", "tornado", "gears"])
def test_rings_stand_clear_beside_the_golfer(pair, name: str) -> None:
    scene = scenes.SCENES[name]
    row = pair.row(pair.subject, pair.event_sample("impact"))
    stage = scene.build(pair, pair.subject, row, pair.event_sample("impact"))
    camera = pair.camera(pair.subject)
    right = np.cross((0.0, 0.0, 1.0), camera.direction)
    right /= np.linalg.norm(right)
    middle = np.array([*camera.focus[:2], 0.0]) @ right
    rings = [m for m in stage.meshes if m.data.length > 0.15]
    centres = [np.asarray(m.data.center) @ right - middle for m in rings]
    assert stage.limbs and sum(offset > 0.4 for offset in centres) >= 2


def test_ring_views_are_the_three_momentum_ring_views() -> None:
    ringed = {name for name, s in scenes.SCENES.items() if s.rings}
    assert ringed == {"torus", "tornado", "gears"}


def test_contact_sheet_collects_both_capture_runs(pair, tmp_path) -> None:
    capture.capture(pair, tmp_path, ["highlight"], ["side"], events=["top"])
    capture.capture(pair, tmp_path, ["torus"], ["side"], events=["top"])
    names = [p.name for p in capture.stills(tmp_path)]
    assert names == ["torus_side_top.png", "highlight_side_top.png"]
    with Image.open(tmp_path / "contact_sheet.png") as sheet:
        assert sheet.width == 640
        assert sheet.height > 2 * 360
