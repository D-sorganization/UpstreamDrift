"""Native headless QTest E2E for the Golf Simulator console (Refs #15522).

Run explicitly with ``QT_QPA_PLATFORM=offscreen PYTEST_QT_API=pyqt6
python3 -m pytest tests/tools/golf_simulator/test_golf_simulator_gui_e2e_15522.py -m e2e``.
Qt, widgets, signals and visible-state gating are real; only the platform
plugin is offscreen. This is not a claim about physical shot delivery.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PYTEST_QT_API", "pyqt6")
pytest.importorskip("pytestqt")
qtcore = pytest.importorskip("PyQt6.QtCore")
if not isinstance(qtcore.PYQT_VERSION_STR, str):
    pytest.skip("Real PyQt6 is required, not test stubs", allow_module_level=True)

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QPushButton  # noqa: E402
from pytestqt.qtbot import QtBot  # noqa: E402

from src.tools.golf_simulator.gui import MainWidget, get_dockable_ui  # noqa: E402

pytestmark = [pytest.mark.e2e, pytest.mark.headless_safe]


@pytest.fixture
def widget(qtbot: QtBot) -> Iterator[MainWidget]:
    console = MainWidget()
    qtbot.addWidget(console)
    console.show()
    qtbot.waitUntil(console.isVisible)
    try:
        yield console
    finally:
        console.cleanup()
        console.close()
    assert not console.isVisible()


def _click(button: QPushButton) -> None:
    assert button.isVisible() and button.isEnabled(), button.text()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)


def test_console_starts_disconnected_before_any_connection(
    widget: MainWidget,
) -> None:
    assert widget._current_state == "DISCONNECTED"
    assert widget._status_badge.text() == "DISCONNECTED"
    assert not widget.is_dirty()


def test_connect_then_shot_lifecycle_via_real_clicks(widget: MainWidget) -> None:
    _click(widget._btn_connect)
    assert widget._current_state == "CONNECTED"
    assert widget._status_badge.text() == "CONNECTED"

    _click(widget._btn_prepare)
    assert widget._current_state == "PREPARED"
    assert widget.is_dirty()
    assert widget._btn_arm.isEnabled()
    assert not widget._btn_submit.isEnabled()

    _click(widget._btn_arm)
    assert widget._current_state == "ARMED"
    assert widget.is_dirty()
    assert widget._btn_submit.isEnabled()
    assert not widget._btn_arm.isEnabled()
    assert not widget._destination_combo.isEnabled()

    _click(widget._btn_submit)
    assert widget._current_state == "ACCEPTED"
    assert widget._status_badge.text() == "ACCEPTED"
    assert not widget.is_dirty()
    assert not widget._btn_submit.isEnabled()


def test_prepare_cannot_silently_drop_an_armed_shot(widget: MainWidget) -> None:
    _click(widget._btn_connect)
    _click(widget._btn_prepare)
    _click(widget._btn_arm)
    assert widget._current_state == "ARMED"
    assert not widget._btn_prepare.isEnabled()


def test_cancel_from_prepared_returns_to_connected_idle(
    widget: MainWidget,
) -> None:
    _click(widget._btn_connect)
    _click(widget._btn_prepare)
    _click(widget._btn_cancel)
    assert widget._current_state == "CONNECTED"
    assert widget._status_badge.text() == "CONNECTED"
    assert not widget.is_dirty()
    assert not widget._btn_arm.isEnabled()


def test_destination_capability_labels_follow_selection(
    widget: MainWidget,
) -> None:
    assert "Trajectory Return: Supported" in widget._lbl_cap_traj.text()

    widget._destination_combo.setCurrentIndex(1)
    assert widget._destination_id == "gspro"
    assert "Trajectory Return: Unsupported" in widget._lbl_cap_traj.text()

    widget._destination_combo.setCurrentIndex(0)
    assert widget._destination_id == "local"
    assert "Trajectory Return: Supported" in widget._lbl_cap_traj.text()


def test_get_dockable_ui_returns_the_real_console(qtbot: QtBot) -> None:
    console = get_dockable_ui()
    assert isinstance(console, MainWidget)
    qtbot.addWidget(console)
    console.cleanup()
