"""Offscreen QTest end-to-end flows for the Swing Report Package window (#15522).

The real ``SwingReportWindow`` is launched and driven with QTest mouse clicks
and key input.  Only the OS file/folder pickers (``QFileDialog``) are patched
at the boundary so browse interactions remain deterministic in headless runs.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import cast

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("pytestqt")
try:
    import PyQt6.QtCore as qtcore
    import PyQt6.QtTest  # noqa: F401
    import PyQt6.QtWidgets  # noqa: F401
except (ImportError, OSError) as exc:
    pytest.skip(f"PyQt6 not loadable: {exc}", allow_module_level=True)
if not isinstance(qtcore.PYQT_VERSION_STR, str):
    pytest.skip("Real PyQt6 required", allow_module_level=True)

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QFileDialog, QPushButton, QWidget  # noqa: E402
from pytestqt.qtbot import QtBot  # noqa: E402

from src.tools.swing_report_package.catalog import load_catalog  # noqa: E402
from src.tools.swing_report_package.gui import SwingReportWindow  # noqa: E402

pytestmark = [pytest.mark.e2e, pytest.mark.ui, pytest.mark.headless_safe]

CATALOG = load_catalog()


@pytest.fixture
def window(qtbot: QtBot) -> Iterator[SwingReportWindow]:
    """Launch the production Swing Report Package window and close cleanly."""
    launched = SwingReportWindow()
    qtbot.addWidget(launched)
    try:
        launched.show()
        qtbot.waitUntil(launched.isVisible)
        yield launched
    finally:
        if launched.process is not None:
            launched.process.kill()
            launched.process.waitForFinished(2000)
        launched.close()


def _click(widget: QWidget) -> None:
    """Static Qt call, cast around incomplete PyQt6 stub signatures."""
    click = cast(Callable[..., None], QTest.mouseClick)
    click(widget, Qt.MouseButton.LeftButton)


def _browse_buttons(window: SwingReportWindow) -> list[QPushButton]:
    """Return the two Browse buttons (bundle first, output folder second)."""
    label = window.labels["browse"]
    return [btn for btn in window.findChildren(QPushButton) if btn.text() == label]


def test_launch_shows_controls_and_default_package(
    window: SwingReportWindow,
) -> None:
    """The window opens with default package ticked and Stop disabled."""
    assert window.windowTitle() == "Swing Report Package"
    assert window.buttons["preview"].isEnabled()
    assert window.buttons["run"].isEnabled()
    assert not window.buttons["stop"].isEnabled()
    assert window.log.isReadOnly()
    assert window.log.toPlainText() == ""
    assert window.items.count() == len(CATALOG.items)
    assert set(window.choice().checked) == set(CATALOG.default_package)


def test_package_switch_item_toggle_and_preview_click(
    window: SwingReportWindow,
) -> None:
    """Switching package, unticking an item, and clicking Preview updates log."""
    window.package.setCurrentText("midhands")
    expected = set(CATALOG.packages["midhands"])
    assert set(window.choice().checked) == expected

    leaf = next(
        window.items.item(i)
        for i in range(window.items.count())
        if window.items.item(i) is not None
        and str(window.items.item(i).data(Qt.ItemDataRole.UserRole))
        == "midhands_phase_sheet"
    )
    leaf.setCheckState(Qt.CheckState.Unchecked)

    _click(window.buttons["preview"])
    log_text = window.log.toPlainText()
    assert "midhands_grid@face_on" in log_text
    assert "midhands_phase_sheet" not in log_text
    assert window.process is None


def test_browse_buttons_populate_bundle_and_output_folder(
    window: SwingReportWindow,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Clicking both Browse buttons populates bundle and out via QFileDialog."""
    bundle_file = tmp_path / "swing.npz"
    bundle_file.write_bytes(b"")
    out_dir = tmp_path / "report_out"
    out_dir.mkdir()

    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *args, **kwargs: (str(bundle_file), "")),
    )
    monkeypatch.setattr(
        QFileDialog,
        "getExistingDirectory",
        staticmethod(lambda *args, **kwargs: str(out_dir)),
    )

    browse_bundle, browse_out = _browse_buttons(window)
    _click(browse_bundle)
    _click(browse_out)

    assert window.bundle.text() == str(bundle_file)
    assert window.out.text() == str(out_dir)


def test_run_without_bundle_surfaces_validation_error(
    window: SwingReportWindow,
) -> None:
    """Clicking Run with empty paths logs the validation error and stays idle."""
    _click(window.buttons["run"])
    assert window.process is None
    assert window.buttons["run"].isEnabled()
    assert not window.buttons["stop"].isEnabled()
    assert "bundle" in window.log.toPlainText().lower()


def test_run_missing_bundle_streams_qprocess_and_recovers(
    window: SwingReportWindow,
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    """Typing paths via QTest and clicking Run streams child output and recovers."""
    missing = str(tmp_path / "missing.npz")
    out_dir = str(tmp_path / "out")
    QTest.keyClicks(window.bundle, missing)
    QTest.keyClicks(window.out, out_dir)

    _click(window.buttons["run"])
    qtbot.waitUntil(
        lambda: "Finished with exit status" in window.log.toPlainText(),
        timeout=30_000,
    )

    text = window.log.toPlainText()
    assert "no bundle file" in text
    assert "exit status 2" in text
    assert window.process is None
    assert window.buttons["run"].isEnabled()
    assert window.buttons["preview"].isEnabled()
    assert not window.buttons["stop"].isEnabled()
