"""Offscreen rendering tests for the quick-start help panel (#17988)."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytestmark = pytest.mark.unit

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication, QComboBox, QLabel  # noqa: E402

from src.shared.python.gui_capabilities.core import (  # noqa: E402
    GuiSelectionState,
    TracerStyle,
    get_default_registry,
)
from src.shared.python.gui_capabilities.gui import QuickStartPanel  # noqa: E402


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance() or QApplication([])
    yield instance


def test_panel_renders_walkthrough_and_tracer_controls(app: QApplication) -> None:
    panel = QuickStartPanel(get_default_registry(), GuiSelectionState())
    texts = [label.text() for label in panel.findChildren(QLabel)]
    assert any("Quick Start" in text for text in texts)
    combos = panel.findChildren(QComboBox)
    assert combos, "expected at least the tracer-style combo box"
    tracer = combos[0]
    assert [tracer.itemData(i) for i in range(tracer.count())] == [
        "broadcast_solid",
        "translucent_ribbon",
        "dashed_telemetry",
        "off",
    ]
    assert panel.selection.tracer_style is TracerStyle.BROADCAST_SOLID


def test_panel_tracer_selection_updates_state(app: QApplication) -> None:
    panel = QuickStartPanel(get_default_registry(), GuiSelectionState())
    panel.tracer_combo.setCurrentIndex(1)
    assert panel.selection.tracer_style is TracerStyle.TRANSLUCENT_RIBBON


def test_panel_fits_phone_and_desktop_widths(app: QApplication) -> None:
    for width in (1280, 390):
        panel = QuickStartPanel(get_default_registry(), GuiSelectionState())
        panel.resize(width, 844)
        panel.show()
        app.processEvents()
        assert panel.width() == width
        assert panel.tracer_combo.width() <= width
        panel.close()


def test_panel_initializes_from_non_default_selection(app: QApplication) -> None:
    initial = GuiSelectionState(tracer_style=TracerStyle.DASHED_TELEMETRY)
    panel = QuickStartPanel(get_default_registry(), initial)
    assert panel.selection.tracer_style is TracerStyle.DASHED_TELEMETRY
    assert panel.tracer_combo.currentData() == "dashed_telemetry"
    assert panel.tracer_combo.currentText() == "Dashed Telemetry"
    assert QuickStartPanel.selection.fget is not None
    assert QuickStartPanel.selection.fget.__doc__
