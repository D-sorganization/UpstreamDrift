"""Native offscreen QTest launch and interaction smoke for the Necromatcher library GUI.

Part of the #15522 GUI end-to-end epic. The real widget, real ``NecromatcherLibrary``
(on a temporary directory) and the real threaded worker run; only the modal
``QInputDialog`` prompt is replaced so the test needs no display server or human.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytestmark = pytest.mark.unit

WAIT_SECONDS = 10.0


@pytest.fixture
def necromatcher(tmp_path: Path):
    try:
        from PyQt6 import QtCore, QtTest, QtWidgets
    except (ImportError, OSError) as exc:
        pytest.skip(f"PyQt6 not loadable: {exc}")
    from src.shared.python.workspace import NecromatcherLibrary
    from src.tools.necromatcher.gui import NecromatcherWidget

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    widget = NecromatcherWidget(
        library=NecromatcherLibrary.create(tmp_path / "library")
    )
    widget.resize(1100, 700)
    widget.show()
    app.processEvents()
    assert widget.isVisible()
    yield widget, app, QtCore, QtTest.QTest, QtWidgets
    widget.cleanup()
    widget.close()


def _button(widgets, widget, label: str):
    return next(
        b for b in widget.findChildren(widgets.QPushButton) if b.text() == label
    )


def _click(env, label: str) -> None:
    widget, _app, core, qtest, widgets = env
    qtest.mouseClick(_button(widgets, widget, label), core.Qt.MouseButton.LeftButton)


def _settle(env) -> None:
    """Pump the event loop until the worker thread and its QTimer poll finish."""
    widget, app, _core, _qtest, _widgets = env
    deadline = time.monotonic() + WAIT_SECONDS
    while time.monotonic() < deadline:
        app.processEvents()
        if widget._worker is None:
            return
        time.sleep(0.01)
    pytest.fail("library worker did not finish")


def _answer_prompt(monkeypatch, widgets, *answers: tuple[str, bool]) -> None:
    """Replace only the modal ID prompt; each call returns the next canned answer."""
    queue = list(answers)
    monkeypatch.setattr(widgets.QInputDialog, "getText", lambda *a, **k: queue.pop(0))


def test_launch_shows_empty_library_with_all_actions(necromatcher) -> None:
    widget, _app, _core, _qtest, widgets = necromatcher
    labels = {b.text() for b in widget.findChildren(widgets.QPushButton)}
    assert {
        "Add Player",
        "Add Swing",
        "Import Version",
        "Export Swing",
        "Refit Selected Version",
    } <= labels
    assert widget.player_list.count() == 0
    assert widget.swing_list.count() == 0
    assert widget.asset_list.count() == 0
    assert not widget.slider.isEnabled()


def test_add_player_then_swing_and_selection_flow(necromatcher, monkeypatch) -> None:
    widget, _app, _core, _qtest, widgets = necromatcher
    _answer_prompt(monkeypatch, widgets, ("player-a", True), ("Player A", True))
    # `_identity` asks for the permanent ID, then the display name.
    _click(necromatcher, "Add Player")
    _settle(necromatcher)
    assert widget.player_list.count() == 1
    assert widget.player_list.item(0).text() == "Player A"

    widget.player_list.setCurrentRow(0)
    _answer_prompt(monkeypatch, widgets, ("swing-1", True), ("Driver Swing", True))
    _click(necromatcher, "Add Swing")
    _settle(necromatcher)
    assert widget.swing_list.count() == 1
    assert widget.swing_list.item(0).text() == "Driver Swing"

    widget.swing_list.setCurrentRow(0)
    assert widget.asset_list.count() == 0
    assert not widget.slider.isEnabled()


def test_actions_without_selection_report_instead_of_crashing(
    necromatcher, monkeypatch
) -> None:
    widget, _app, _core, _qtest, widgets = necromatcher
    _click(necromatcher, "Add Swing")
    assert "Select a player first" in widget.status.text()
    _click(necromatcher, "Export Swing")
    assert "Select a swing first" in widget.status.text()
    _click(necromatcher, "Import Version")
    assert "Select a swing first" in widget.status.text()
    assert widget._worker is None


def test_cancelled_prompt_adds_nothing(necromatcher, monkeypatch) -> None:
    widget, _app, _core, _qtest, widgets = necromatcher
    _answer_prompt(monkeypatch, widgets, ("", False))
    _click(necromatcher, "Add Player")
    assert widget._worker is None
    assert widget.player_list.count() == 0


def test_cleanup_is_idempotent_and_stops_the_poll_timer(necromatcher) -> None:
    widget, *_ = necromatcher
    widget.cleanup()
    widget.cleanup()
    assert widget._closed
    assert not widget._timer.isActive()
