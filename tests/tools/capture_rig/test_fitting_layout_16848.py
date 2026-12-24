"""The live view starts on a layout that shows every camera (#16848)."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtWidgets import QComboBox  # noqa: E402
from pytestqt.qtbot import QtBot  # noqa: E402

from src.tools.capture_rig.layout_model import preset  # noqa: E402
from src.tools.capture_rig.layout_presets import LayoutStore  # noqa: E402
from src.tools.capture_rig.multiview import (  # noqa: E402
    ChooserOptions,
    LayoutChooser,
    fitting_preset,
    live_sources,
)
from src.tools.capture_rig.preview import PreviewPanel  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.ui, pytest.mark.headless_safe]

VIEWS = tuple(f"cam_{c}" for c in "abcdefghijklmnop")


def _pick(combo: QComboBox, name: str) -> None:
    """Choose ``name`` the way a click does."""
    index = combo.findText(name)
    combo.setCurrentIndex(index)
    combo.activated.emit(index)


def _shown(chooser: LayoutChooser) -> set[str]:
    return {t.source.view for t in chooser.spec().tiles if t.source.kind == "live"}


@pytest.fixture
def chooser(qtbot: QtBot, tmp_path: Path) -> LayoutChooser:
    store = LayoutStore(tmp_path)
    widget = LayoutChooser(options=ChooserOptions(store=store, fit=True))
    qtbot.addWidget(widget)
    return widget


@pytest.mark.parametrize("count", range(1, 17))
def test_the_fitting_preset_holds_every_source(count: int) -> None:
    spec = preset(fitting_preset(count))
    assert spec.rows * spec.cols >= count


@pytest.mark.parametrize(
    ("count", "name"),
    [(1, "single"), (2, "side_by_side"), (3, "three_across"), (4, "two_by_two")],
)
def test_the_fitting_preset_is_the_smallest(count: int, name: str) -> None:
    assert fitting_preset(count) == name


def test_every_camera_is_shown_as_the_plan_changes(chooser: LayoutChooser) -> None:
    for count in (3, 1, 4, 2):
        chooser.set_sources(live_sources(VIEWS[:count]))
        assert _shown(chooser) == set(VIEWS[:count])
        assert chooser.combo.currentText() == fitting_preset(count)


def test_the_operators_choice_is_kept(chooser: LayoutChooser) -> None:
    chooser.set_sources(live_sources(VIEWS[:3]))
    _pick(chooser.combo, "single")
    chooser.set_sources(live_sources(VIEWS[:4]))
    assert chooser.layout_name() == "single"
    assert _shown(chooser) == {"cam_a"}


def test_an_edit_is_kept(chooser: LayoutChooser) -> None:
    chooser.set_sources(live_sources(VIEWS[:3]))
    mine = preset("side_by_side", live_sources(VIEWS[1:3])).renamed("mine")
    chooser.set_spec(mine)
    chooser.set_sources(live_sources(VIEWS[:4]))
    assert _shown(chooser) == {"cam_b", "cam_c"}


def test_a_choice_survives_a_restart_and_no_choice_stays_automatic(
    chooser: LayoutChooser,
) -> None:
    """Every earlier version saved ``side_by_side`` without being asked to."""
    chooser.set_sources(live_sources(VIEWS[:3]))
    assert chooser.set_layout_name(chooser.layout_name())
    assert _shown(chooser) == set(VIEWS[:3])
    assert chooser.set_layout_name("side_by_side")
    assert _shown(chooser) == set(VIEWS[:3])
    assert chooser.set_layout_name("single")
    chooser.set_sources(live_sources(VIEWS[:4]))
    assert _shown(chooser) == {"cam_a"}


def test_other_panes_keep_their_fixed_default(qtbot: QtBot, tmp_path: Path) -> None:
    fixed = LayoutChooser(options=ChooserOptions(store=LayoutStore(tmp_path)))
    qtbot.addWidget(fixed)
    fixed.set_sources(live_sources(VIEWS[:3]))
    assert fixed.layout_name() == "side_by_side"


def test_the_live_view_shows_all_three_cameras(qtbot: QtBot) -> None:
    panel = PreviewPanel()
    qtbot.addWidget(panel)
    panel._set_views(VIEWS[:3])
    assert {t.source.view for t in panel.layout_spec().tiles} == set(VIEWS[:3])
