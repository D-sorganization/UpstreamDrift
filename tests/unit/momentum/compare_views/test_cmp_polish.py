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


@pytest.mark.parametrize("name", ["tornado", "gears"])
def test_side_stack_golfers_are_enlarged(pair, name: str) -> None:
    scene = scenes.SCENES[name]
    column = views.MAIN_PX // 2
    body = 1080 - views.FOOTER_PX
    height = body - views.STACK_PX

    def px_per_m(camera, rows: int) -> float:
        return rows / (2 * camera.half_height_m)

    golfer = scenes.framed(
        pair, pair.subject, scene, (column, height), build=scene.golfer
    )
    crowded = scenes.framed(pair, pair.subject, scene, (column, body))
    assert px_per_m(golfer, height) >= 1.2 * px_per_m(crowded, body)
    stack = scene.stack(pair, pair.subject, pair.subject_rows[0], 0)
    assert stack.meshes and not stack.limbs and not stack.floor


def test_only_stack_views_are_split() -> None:
    split = {name for name, s in scenes.SCENES.items() if s.stack is not None}
    assert split == {"tornado", "gears"}


def test_contact_sheet_collects_both_capture_runs(pair, tmp_path) -> None:
    capture.capture(pair, tmp_path, ["highlight"], ["side"], events=["top"])
    capture.capture(pair, tmp_path, ["torus"], ["side"], events=["top"])
    names = [p.name for p in capture.stills(tmp_path)]
    assert names == ["torus_side_top.png", "highlight_side_top.png"]
    with Image.open(tmp_path / "contact_sheet.png") as sheet:
        assert sheet.width == 640
        assert sheet.height > 2 * 360
