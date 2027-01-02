"""Final polish before review: ring clutter, one camera scale, compact footer."""

from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("pyvista")

from src.shared.python.momentum.compare_views import views as compare_views
from src.shared.python.momentum.geometry import style
from src.shared.python.momentum.render import layout, views
from src.shared.python.momentum.render.context import Context
from src.shared.python.momentum.render.pose import synthetic_pose

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def context() -> Context:
    return Context.build(synthetic_pose(41))


def test_body_rings_in_stack_views_are_small_and_clear_of_the_floor(context) -> None:
    frame = context.payload.frames[context.pose.events["impact"]]
    low = {n: replace(g, com=(0.0, 0.0, 0.05)) for n, g in frame.groups.items()}
    scale = context.ring_ref("system_com")
    items = views.body_rings(low, scale, "system_com", 0.0)
    rings = [item for item in items if item.role == items[0].role]
    assert rings
    assert min(item.vertices[:, 2].min() for item in items) >= 0.0
    limit = style.MAX_RADIUS_M * views.BODY_RING_SHRINK * 1.25
    for ring in rings:
        spread = ring.vertices - ring.vertices.mean(axis=0)
        assert np.linalg.norm(spread, axis=1).max() <= limit


@pytest.mark.parametrize("size", [(1248, 1080), (624, 1080)])
def test_event_stills_share_one_camera_scale(context, size) -> None:
    scales = {
        context.camera_for(context.pose.events[name], size).half_height_m
        for name in ("top", "delivery", "impact")
    }
    assert len(scales) == 1


def test_footer_keeps_notes_off_the_scene() -> None:
    footer = 128
    main = Image.new("RGB", (1056, 1080 - footer), "#ff0000")
    text = layout.PanelText("T", "M", (("a", "#00ff00"),), ("long note " * 8,) * 6)
    frame = layout.compose_view(main, None, text, footer_px=footer)
    assert frame.size == (1920, 1080)
    scene = np.asarray(frame)[200 : 1080 - footer, :1056]
    assert (scene == (255, 0, 0)).all()
    assert np.asarray(frame)[1080 - footer :].std() > 1.0


def test_footer_rejects_notes_that_do_not_fit() -> None:
    main = Image.new("RGB", (1056, 1080 - 40), "#ff0000")
    text = layout.PanelText("T", "M", (("a", "#00ff00"),), ("long note " * 30,) * 6)
    with pytest.raises(ValueError, match="footer"):
        layout.compose_view(main, None, text, footer_px=40)


def test_comparison_plots_are_enlarged_and_end_above_the_footer() -> None:
    assert compare_views.SIDE_PX >= 800
    assert layout.VIEW_SIZE[0] == compare_views.MAIN_PX + compare_views.SIDE_PX
    for entries in (2, 5):
        height = compare_views.plot_height(entries)
        assert height >= 700
        line = compare_views.LABEL_PX + 12
        assert (
            compare_views.LEGEND_TOP + entries * line + height
            <= 1080 - compare_views.FOOTER_PX
        )
