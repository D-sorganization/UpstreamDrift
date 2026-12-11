"""End-to-end PyQt6 interaction tests for the Motion Matching tile (#15522).

``test_motion_matching_gui.py`` binds widgets programmatically
(``setChecked``/``setCurrentText``) on a hidden widget. These tests instead
show the real window and drive it the way a user does: ``QTest`` mouse clicks
on the stage checkboxes and tab bar, keyboard edits to the spin boxes and
capture combo, then assert on the ``MatchRequest`` the GUI would submit and
on the club the capture selection defaults to.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication, QCheckBox, QDoubleSpinBox  # noqa: E402

from src.tools.motion_matching.gui import (  # noqa: E402
    MotionMatchingWidget,
    get_dockable_ui,
)
from src.tools.motion_matching.pipeline import CLUB_FOR_CAPTURE  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_APP: QApplication | None = None


def _ensure_qapp() -> QApplication:
    global _APP
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    _APP = app  # keep a module-level reference alive
    return app


@pytest.fixture
def widget() -> Iterator[MotionMatchingWidget]:
    _ensure_qapp()
    w = MotionMatchingWidget()
    w.resize(1100, 800)
    w.show()
    yield w
    w.cleanup()
    w.close()


def _click_checkbox(checkbox: QCheckBox) -> None:
    # Focus + Space is the keyboard path a user takes to toggle a checkbox;
    # a centre mouse click can land outside the (wide) label rect offscreen.
    checkbox.setFocus()
    QTest.keyClick(checkbox, Qt.Key.Key_Space)


def _edit_spin(spin: QDoubleSpinBox, text: str) -> None:
    spin.setFocus()
    QTest.keyClick(spin, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    QTest.keyClicks(spin, text)
    QTest.keyClick(spin, Qt.Key.Key_Tab)
    assert spin.value() == pytest.approx(float(text))


def test_capture_keyboard_selection_defaults_club(
    widget: MotionMatchingWidget,
) -> None:
    assert widget.capture.currentText() == "driver"
    assert widget.club.currentText() == CLUB_FOR_CAPTURE["driver"]

    widget.capture.setFocus()
    QTest.keyClick(widget.capture, Qt.Key.Key_Down)
    assert widget.capture.currentText() == "iron"
    assert widget.club.currentText() == CLUB_FOR_CAPTURE["iron"]

    QTest.keyClick(widget.capture, Qt.Key.Key_Down)
    assert widget.capture.currentText() == "owner"
    assert widget.club.currentText() == CLUB_FOR_CAPTURE["owner"]


def test_stage_checkbox_clicks_are_mutually_exclusive(
    widget: MotionMatchingWidget,
) -> None:
    _click_checkbox(widget.free_wrists)
    assert widget.free_wrists.isChecked()
    assert not widget.bound_wrists.isChecked()

    _click_checkbox(widget.bound_wrists)
    assert widget.bound_wrists.isChecked()
    assert not widget.free_wrists.isChecked()

    _click_checkbox(widget.fit_closure)
    _click_checkbox(widget.zmp_filter)

    req = widget.request()
    assert req.bound_wrists is True
    assert req.free_wrists is False
    assert req.fit_closure is True
    assert req.zmp_filter is True


def test_typed_anthropometrics_flow_into_match_request(
    widget: MotionMatchingWidget,
) -> None:
    _edit_spin(widget.stature, "1.85")
    _edit_spin(widget.mass, "92.5")
    _click_checkbox(widget.free_wrists)

    req = widget.request()
    assert req.stature_m == pytest.approx(1.85)
    assert req.mass_kg == pytest.approx(92.5)
    assert req.free_wrists is True
    assert req.capture == widget.capture.currentText()
    assert req.club == widget.club.currentText()
    assert req.backend == "mujoco"


def test_tab_bar_clicks_switch_pages_and_stop_starts_disabled(
    widget: MotionMatchingWidget,
) -> None:
    assert widget.stop_button.isEnabled() is False
    assert widget.run_button.isEnabled() is True

    bar = widget.tabs.tabBar()
    assert bar is not None
    index = next(
        i for i in range(widget.tabs.count()) if widget.tabs.tabText(i) == "MJX"
    )
    QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=bar.tabRect(index).center())
    assert widget.tabs.currentIndex() == index
    assert widget.tabs.currentWidget() is widget.tabs.widget(index)


def test_dockable_window_launches_shows_and_closes() -> None:
    _ensure_qapp()
    window = get_dockable_ui()
    window.show()
    try:
        assert window.isVisible()
        assert isinstance(window.centralWidget(), MotionMatchingWidget)
        assert window.centralWidget().tabs.count() == 5
    finally:
        window.close()
    assert not window.isVisible()
