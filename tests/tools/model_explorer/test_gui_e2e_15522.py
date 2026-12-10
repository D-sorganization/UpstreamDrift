"""Native Qt input drives the Model Explorer (URDFGeneratorWindow) (Refs #15522).

Real ``QTest`` clicks and key presses operate the real ``URDFGeneratorWindow``,
its ``SegmentPanel``, and its ``URDFBuilder``. Only the Qt platform is offscreen.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from pytestqt.qtbot import QtBot  # noqa: E402

from src.tools.model_explorer.main_window import URDFGeneratorWindow  # noqa: E402

pytestmark = [pytest.mark.e2e, pytest.mark.ui, pytest.mark.headless_safe]

_MINIMAL_URDF = """<?xml version="1.0"?>
<robot name="e2e_smoke_robot">
  <link name="base_link">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="1.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
  </link>
</robot>
"""


@pytest.fixture
def window(qtbot: QtBot) -> Iterator[URDFGeneratorWindow]:
    """Launch the production Model Explorer window and clean up on teardown."""
    launched = URDFGeneratorWindow()
    qtbot.addWidget(launched)
    try:
        launched.resize(1280, 900)
        launched.show()
        qtbot.waitUntil(launched.isVisible)
        yield launched
    finally:
        launched._main_widget.cleanup()
        launched.close()


def test_launch_load_urdf_and_edit_segments(
    window: URDFGeneratorWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    """Launch Model Explorer, load a URDF, switch tabs, and add/remove a segment."""
    assert "Model Explorer" in window.windowTitle()
    assert window.segment_dock is not None
    assert window.visualization_dock is not None
    assert window.properties_dock is not None

    urdf_path = tmp_path / "e2e_smoke.urdf"
    urdf_path.write_text(_MINIMAL_URDF, encoding="utf-8")
    assert window.load_model(urdf_path) is True
    assert window.current_file_path == urdf_path

    panel = window.segment_panel
    initial_count = panel.segment_list.count()

    # Switch through editor tabs to verify tab widgets are live and interactive.
    assert panel.editor_tabs.count() >= 4
    for idx in range(panel.editor_tabs.count()):
        panel.editor_tabs.setCurrentIndex(idx)
        assert panel.editor_tabs.currentIndex() == idx
    panel.editor_tabs.setCurrentIndex(0)

    # Type a new segment name via QTest and click Add Segment.
    panel.name_edit.setFocus()
    panel.name_edit.clear()
    QTest.keyClicks(panel.name_edit, "e2e_arm_link")
    assert panel.name_edit.text() == "e2e_arm_link"

    with qtbot.waitSignal(window.segment_added, timeout=5000):
        QTest.mouseClick(panel.add_button, Qt.MouseButton.LeftButton)

    assert panel.segment_list.count() == initial_count + 1
    names = [
        panel.segment_list.item(i).text() for i in range(panel.segment_list.count())
    ]
    assert "e2e_arm_link" in names

    # Select the added segment and remove it via QTest.
    row = names.index("e2e_arm_link")
    panel.segment_list.setCurrentRow(row)
    assert panel.remove_button.isEnabled()
    assert panel.update_button.isEnabled()

    with qtbot.waitSignal(window.segment_removed, timeout=5000):
        QTest.mouseClick(panel.remove_button, Qt.MouseButton.LeftButton)

    assert panel.segment_list.count() == initial_count
