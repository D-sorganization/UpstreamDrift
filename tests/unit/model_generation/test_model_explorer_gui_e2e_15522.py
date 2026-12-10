"""Offscreen PyQt6 GUI E2E tests for ModelExplorerWindow (Refs #15522)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

if getattr(sys.modules.get("PyQt6"), "__ud_fake__", False):
    pytest.skip("Real PyQt6 required", allow_module_level=True)

try:
    import PyQt6.QtCore as _qtcore
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication, QPushButton
except (ImportError, OSError) as exc:
    pytest.skip(f"PyQt6 not loadable: {exc}", allow_module_level=True)

if not isinstance(getattr(_qtcore, "PYQT_VERSION_STR", None), str):
    pytest.skip("Real PyQt6 required", allow_module_level=True)

from src.shared.python.model_generation.explorer.model_explorer import (  # noqa: E402
    DisplayPreviewPanel,
    ModelExplorerWindow,
)

pytestmark = [pytest.mark.unit, pytest.mark.ui]

_SIMPLE_URDF = """<?xml version="1.0"?>
<robot name="e2e_pendulum">
  <link name="base_link">
    <inertial>
      <mass value="1.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
  </link>
  <link name="arm_link">
    <inertial>
      <mass value="2.5"/>
      <inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/>
    </inertial>
  </link>
  <joint name="pivot_joint" type="revolute">
    <parent link="base_link"/>
    <child link="arm_link"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.14" upper="3.14" effort="10" velocity="10"/>
  </joint>
</robot>
"""


_APP: QApplication | None = None


def _ensure_qapp() -> QApplication:
    global _APP
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    _APP = app
    return app


@pytest.fixture
def isolated_explorer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> ModelExplorerWindow:
    """Create a ModelExplorerWindow with HOME isolated to tmp_path."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    _ensure_qapp()
    win = ModelExplorerWindow()
    win.show()
    QApplication.processEvents()
    yield win
    win.close()
    QApplication.processEvents()


def test_window_launches_and_loads_default_model(
    isolated_explorer: ModelExplorerWindow,
) -> None:
    """Window launches offscreen, populates tabs/library, and loads the default model."""
    win = isolated_explorer
    assert win.windowTitle() == "Model Explorer"
    assert win.tab_widget.count() == 4
    assert [win.tab_widget.tabText(i) for i in range(4)] == [
        "Model Info",
        "Links",
        "Joints",
        "Source XML",
    ]
    assert win.model_list.count() > 0
    assert win.default_combo.count() > 0
    assert win.info_labels["name"].text() != "-"
    assert win.links_table.rowCount() > 0
    assert win.xml_view.toPlainText().strip() != ""
    assert win._status_label.text().startswith("Loaded:")


def test_filter_library_by_category_and_select_model(
    isolated_explorer: ModelExplorerWindow,
) -> None:
    """Category filter narrows the library and selecting an item loads that model."""
    win = isolated_explorer
    all_count = win.model_list.count()
    assert all_count > 0

    humanoid_idx = win.category_combo.findData("humanoid")
    assert humanoid_idx >= 0
    win.category_combo.setCurrentIndex(humanoid_idx)
    QApplication.processEvents()
    humanoid_count = win.model_list.count()
    assert 0 < humanoid_count <= all_count

    all_idx = win.category_combo.findData("")
    win.category_combo.setCurrentIndex(all_idx)
    QApplication.processEvents()
    assert win.model_list.count() == all_count

    target_item = win.model_list.item(win.model_list.count() - 1)
    assert target_item is not None
    win.model_list.itemClicked.emit(target_item)
    QApplication.processEvents()
    assert win._current_result is not None
    assert win._current_result.success is True
    assert win._status_label.text().startswith("Loaded:")


def test_display_preview_panel_checkboxes_toggle(
    isolated_explorer: ModelExplorerWindow,
) -> None:
    """DisplayPreviewPanel exposes default flags and updates preferences on toggle."""
    win = isolated_explorer
    panel: DisplayPreviewPanel = win.display_panel
    initial = panel.get_display_state()
    assert initial == {
        "segments": True,
        "joints": True,
        "collisions": True,
        "inertias": True,
        "frames": False,
    }

    frames_cb = panel._checkboxes["frames"]
    frames_cb.setChecked(True)
    QApplication.processEvents()
    assert panel.get_display_state()["frames"] is True
    assert win._status_label.text() == "Display: frames enabled"


def test_set_default_model_updates_preference_and_bolds_item(
    isolated_explorer: ModelExplorerWindow,
) -> None:
    """Clicking Set as Default persists the selected combo item and bolds it in the list."""
    win = isolated_explorer
    if win.default_combo.count() > 1:
        next_idx = (win.default_combo.currentIndex() + 1) % win.default_combo.count()
        win.default_combo.setCurrentIndex(next_idx)
    expected_id = win.default_combo.currentData()
    assert expected_id

    set_default_btn = win.findChild(QPushButton, "setDefaultBtn")
    assert set_default_btn is not None
    QTest.mouseClick(set_default_btn, Qt.MouseButton.LeftButton)
    QApplication.processEvents()

    assert win._loader.preferences.default_model_id == expected_id
    assert win._status_label.text() == f"Default model set to: {expected_id}"

    bold_ids = [
        win.model_list.item(i).data(Qt.ItemDataRole.UserRole)
        for i in range(win.model_list.count())
        if win.model_list.item(i).font().bold()
    ]
    assert expected_id in bold_ids


def test_load_from_file_missing_selector_and_valid_urdf(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Load File handles missing selector gracefully and loads a valid URDF file."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    _ensure_qapp()

    win_no_sel = ModelExplorerWindow()
    load_btn = win_no_sel.findChild(QPushButton, "loadBtn")
    assert load_btn is not None
    QTest.mouseClick(load_btn, Qt.MouseButton.LeftButton)
    QApplication.processEvents()
    assert "caller must provide a file selector" in win_no_sel._status_label.text()
    win_no_sel.close()

    urdf_path = tmp_path / "e2e_pendulum.urdf"
    urdf_path.write_text(_SIMPLE_URDF, encoding="utf-8")

    win = ModelExplorerWindow(file_selector=lambda: urdf_path)
    load_btn_2 = win.findChild(QPushButton, "loadBtn")
    assert load_btn_2 is not None
    QTest.mouseClick(load_btn_2, Qt.MouseButton.LeftButton)
    QApplication.processEvents()

    assert win.info_labels["name"].text() == "e2e_pendulum"
    assert win.info_labels["links"].text() == "2"
    assert win.info_labels["joints"].text() == "1"
    assert win.links_table.rowCount() == 2
    assert win.joints_table.rowCount() == 1
    assert '<robot name="e2e_pendulum">' in win.xml_view.toPlainText()
    win.close()
    QApplication.processEvents()
