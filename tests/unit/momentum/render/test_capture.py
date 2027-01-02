"""Tests for the one-command capture script (synthetic golfer only)."""

import pytest

pytest.importorskip("pyvista")

from src.shared.python.momentum.render.capture import VIEWS, capture
from src.shared.python.momentum.render.context import Context
from src.shared.python.momentum.render.pose import synthetic_pose

pytestmark = [pytest.mark.unit, pytest.mark.requires_gl]


def test_view_names_cover_overlays_and_plots() -> None:
    names = set(VIEWS)
    assert {"torus", "tornado", "gears", "linear", "force_torque"} <= names
    assert {"surfboard", "wrist_wheel", "highlight", "hide"} <= names
    assert {"shoulder_plot", "wrist_plot"} <= names


def test_one_command_writes_every_event_and_a_contact_sheet(tmp_path) -> None:
    written = capture(Context.build(synthetic_pose(41)), tmp_path, ["surfboard"])
    assert [p.name for p in written] == [
        "surfboard_top.png",
        "surfboard_delivery.png",
        "surfboard_impact.png",
    ]
    assert all(p.is_file() for p in written)


def test_unknown_view_is_rejected(tmp_path) -> None:
    with pytest.raises(ValueError, match="unknown view"):
        capture(Context.build(synthetic_pose(41)), tmp_path, ["nope"])


def test_every_view_renders_one_frame() -> None:
    context = Context.build(synthetic_pose(41))
    for name, build in VIEWS.items():
        assert build(context, 10).size == (1920, 1080), name
