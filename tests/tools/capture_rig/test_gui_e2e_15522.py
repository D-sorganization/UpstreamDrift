"""Native Qt input drives the Capture Rig widget (Refs #15522).

Real ``QTest`` clicks and key presses operate the real ``CaptureRigWidget``,
its ``CapturePanel`` and ``ProcessPanel``, and the log drawer toggle. Only the
Qt platform is offscreen.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt6.QtWidgets")
pytest.importorskip("cv2")

from PyQt6.QtCore import QPoint, Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from pytestqt.qtbot import QtBot  # noqa: E402

from src.tools.capture_rig.gui import (  # noqa: E402
    CaptureRigWidget,
    CaptureRigWindow,
    get_dockable_ui,
)

pytestmark = [pytest.mark.e2e, pytest.mark.ui, pytest.mark.headless_safe]


@pytest.fixture
def window(qtbot: QtBot) -> Iterator[CaptureRigWindow]:
    """Launch the production Capture Rig window and close cleanly on teardown."""
    launched = get_dockable_ui()
    qtbot.addWidget(launched)
    try:
        launched.resize(1280, 900)
        launched.show()
        qtbot.waitUntil(launched.isVisible)
        yield launched
    finally:
        launched.close()


def test_launch_configure_capture_and_toggle_log(
    window: CaptureRigWindow, tmp_path: Path
) -> None:
    """Launch CaptureRigWindow, edit capture inputs via QTest, and toggle log."""
    widget = window.centralWidget()
    assert isinstance(widget, CaptureRigWidget)
    assert widget.header is not None
    assert widget.capture is not None
    assert widget.process is not None
    assert not widget.log.isVisible()

    # Toggle the log drawer open and closed via QTest click.
    QTest.mouseClick(widget.log_toggle, Qt.MouseButton.LeftButton)
    assert widget.log.isVisible()
    QTest.mouseClick(widget.log_toggle, Qt.MouseButton.LeftButton)
    assert not widget.log.isVisible()

    # Enter plan, session, and views via QTest keystrokes.
    plan_path = tmp_path / "plan.json"
    session_dir = tmp_path / "take_01"

    widget.capture.plan_edit.setFocus()
    widget.capture.plan_edit.clear()
    QTest.keyClicks(widget.capture.plan_edit, str(plan_path))

    widget.capture.session_edit.setFocus()
    widget.capture.session_edit.clear()
    QTest.keyClicks(widget.capture.session_edit, str(session_dir))

    widget.capture.views_edit.setFocus()
    widget.capture.views_edit.clear()
    QTest.keyClicks(widget.capture.views_edit, "cam_a, cam_b")

    # Toggle dry-run checkbox using indicator spot.
    if not widget.capture.dry_run_check.isChecked():
        spot = QPoint(6, widget.capture.dry_run_check.height() // 2)
        QTest.mouseClick(
            widget.capture.dry_run_check, Qt.MouseButton.LeftButton, pos=spot
        )
    assert widget.capture.dry_run_check.isChecked()

    record_cmd = widget.command_for("record")
    assert "record" in record_cmd
    assert "--dry-run" in record_cmd
    assert record_cmd[record_cmd.index("--views") + 1] == "cam_a,cam_b"

    ingest_cmd = widget.command_for("ingest")
    assert "ingest" in ingest_cmd
    assert "--estimator" in ingest_cmd
