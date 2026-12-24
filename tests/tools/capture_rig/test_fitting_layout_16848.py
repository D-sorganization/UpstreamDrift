"""The live view starts on a layout that shows every camera (#16848)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtCore import QSettings  # noqa: E402
from PyQt6.QtWidgets import QComboBox  # noqa: E402
from pytestqt.qtbot import QtBot  # noqa: E402

from src.tools.capture_rig import preview  # noqa: E402
from src.tools.capture_rig.gui import CaptureRigWidget  # noqa: E402
from src.tools.capture_rig.layout_model import preset  # noqa: E402
from src.tools.capture_rig.layout_presets import LayoutStore  # noqa: E402
from src.tools.capture_rig.multiview import (  # noqa: E402
    ChooserOptions,
    LayoutChooser,
    fitting_preset,
    live_sources,
    theme_palette,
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


def test_a_picker_made_with_its_cameras_draws_what_it_names(
    qtbot: QtBot, tmp_path: Path
) -> None:
    sources = live_sources(VIEWS[:3])
    options = ChooserOptions(store=LayoutStore(tmp_path), fit=True)
    widget = LayoutChooser(options=options, sources=sources)
    qtbot.addWidget(widget)
    for _ in range(2):  # as built, then after being given the same cameras again
        assert widget.spec().name == widget.combo.currentText() == "three_across"
        assert _shown(widget) == set(VIEWS[:3])
        widget.set_sources(sources)


def test_export_uses_the_layout_on_screen(qtbot: QtBot, tmp_path: Path) -> None:
    ini = QSettings(str(tmp_path / "rig.ini"), QSettings.Format.IniFormat)
    rig = CaptureRigWidget(settings=ini)
    qtbot.addWidget(rig)
    rig.preview._set_views(VIEWS[:3])
    assert rig.export_layout_name() == "three_across"
    assert rig.preview.layout_name() == "side_by_side"  # saved: nothing was picked
    rig.preview.set_layout_name("single")
    assert rig.export_layout_name() == "single"
    rig.shutdown()


@pytest.fixture
def live(qtbot: QtBot) -> PreviewPanel:
    """Two cameras, each having delivered one bright frame."""
    panel = PreviewPanel()
    qtbot.addWidget(panel)
    panel.resize(600, 400)
    panel.show()
    panel._set_views(VIEWS[:2])
    for view in VIEWS[:2]:
        panel._on_frame(view, np.full((24, 32, 3), 255, dtype=np.uint8))
    return panel


def _brightness(panel: PreviewPanel) -> tuple[int, int]:
    """The middle of the left tile and of the right tile."""
    canvas = panel.canvas_frame()
    assert canvas is not None
    height, width = canvas.shape[:2]
    row = canvas[height // 2]
    return int(row[width // 4].min()), int(row[3 * width // 4].min())


def test_a_failed_camera_leaves_no_frozen_picture(live: PreviewPanel) -> None:
    placeholder = theme_palette().placeholder
    live._on_failed("cam_b", "unplugged")
    left, right = _brightness(live)
    assert left == 255
    assert right == min(placeholder)
    assert live.frame_for(live_sources(["cam_b"])[0]) is None


def test_a_stalled_camera_leaves_no_frozen_picture(
    live: PreviewPanel, monkeypatch: pytest.MonkeyPatch
) -> None:
    quiet, busy = SimpleNamespace(last_frame_ns=0), SimpleNamespace(last_frame_ns=0)
    for worker in (quiet, busy):
        worker.stop = lambda: None
    busy.last_frame_ns = time.monotonic_ns() + 10**12
    monkeypatch.setattr(live, "_workers", {"cam_a": busy, "cam_b": quiet})
    monkeypatch.setattr(live, "_disconnect_worker", lambda _worker: None)
    monkeypatch.setattr(preview, "_retire_thread", lambda *_args: None)
    live._check_stalls()
    assert _brightness(live) == (255, min(theme_palette().placeholder))
    live._workers.clear()


def test_the_last_camera_to_fail_leaves_its_reason(live: PreviewPanel) -> None:
    live._on_failed("cam_a", "unplugged")
    live._on_failed("cam_b", "driver error")
    assert "cam_a: unplugged" in live.canvas.text()
    assert "cam_b: driver error" in live.canvas.text()
    assert live.canvas_frame() is None
