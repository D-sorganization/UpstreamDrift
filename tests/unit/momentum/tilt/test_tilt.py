"""Face-on and down-the-line views with momentum axis tilt (synthetic data only)."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("pyvista")

from src.shared.python.momentum.compare_views import tilt as compare_tilt
from src.shared.python.momentum.compare_views.data import Pair
from src.shared.python.momentum.core.compare import compare, synthetic_pair, to_wire
from src.shared.python.momentum.render import tilt, tilt_capture
from src.shared.python.momentum.render.context import Context
from src.shared.python.momentum.render.pose import synthetic_pose

pytestmark = pytest.mark.unit

RIGHT = np.array([0.0, 1.0, 0.0])


@pytest.fixture(scope="module")
def context() -> Context:
    return Context.build(synthetic_pose(21))


def test_view_directions_are_level_and_square(context: Context) -> None:
    views = tilt.view_directions(context)
    face, line = (np.array(views[k]) for k in ("face_on", "down_the_line"))
    assert face[2] == line[2] == 0.0
    assert face @ line == pytest.approx(0.0, abs=1e-9)
    left = context.joints["left_hips"][0] - context.joints["right_hips"][0]
    assert line @ left < 0  # camera stands away from the target


def test_axis_tilt_is_true_in_plane_angle() -> None:
    lean = np.array([0.0, np.sin(np.pi / 6), np.cos(np.pi / 6)])
    toward_camera = np.array([0.99, 0.0, 0.1]) / np.linalg.norm([0.99, 0.0, 0.1])
    degrees, down = tilt.axis_tilt(np.array([lean, -lean, toward_camera]), RIGHT)
    assert degrees[:2] == pytest.approx([30.0, 30.0])
    assert down.tolist() == [False, True, False]
    assert np.isnan(degrees[2])


def test_axis_tilt_rejects_bad_shape() -> None:
    with pytest.raises(ValueError, match="N, 3"):
        tilt.axis_tilt(np.zeros((2, 2)), RIGHT)


def test_broken_at_the_fold() -> None:
    out = tilt.break_folds(np.array([80.0, 89.0, -89.0, -80.0]))
    assert np.isnan(out[2]) and out[3] == -80.0


def test_small_or_held_momentum_is_blank(context: Context) -> None:
    frames = list(context.payload.frames)
    name = context.groups[0]
    group = frames[0].groups[name]
    angular = dict(group.angular)
    angular["group_com"] = replace(angular["group_com"], vector=(0.0, 0.0, 1e-9))
    groups = {**frames[0].groups, name: replace(group, angular=angular)}
    frames[0] = replace(frames[0], groups=groups)
    changed = replace(context, payload=replace(context.payload, frames=tuple(frames)))
    traces = tilt.group_tilts(changed, RIGHT, "group_com")
    assert np.isnan(traces[name][0][0])


def test_views_share_one_camera_scale(context: Context) -> None:
    views = tilt.two_views([context], (960, 660))
    cameras = [
        view.camera_for(row, (960, 660))
        for view in views[0].values()
        for row in (0, *context.pose.events.values())
    ]
    assert len({round(c.half_height_m, 9) for c in cameras}) == 1


def test_capture_writes_stills_plot_sheet_and_clip(context: Context, tmp_path) -> None:
    written = tilt_capture.capture(context, tmp_path, views=("torus",), frames=3)
    names = {p.name for p in written}
    assert {"torus_face_on_top.png", "torus_down_the_line_impact.png"} <= names
    for name in ("tilt_plot.png", "contact_sheet.png", "two_view.mp4"):
        assert (tmp_path / name).stat().st_size > 0


def test_comparison_writes_stills_plot_and_clip(tmp_path) -> None:
    result = compare(*synthetic_pair())
    pose = synthetic_pose(len(result.subject.frames))
    pair = Pair.build(to_wire(result), pose, pose)
    compare_tilt.capture(pair, tmp_path, views=("torus",), frames=3)
    for name in (
        "torus_face_on_top.png",
        "torus_down_the_line_top.png",
        "tilt_plot.png",
        "contact_sheet.png",
        "two_view.mp4",
    ):
        assert (tmp_path / name).stat().st_size > 0
