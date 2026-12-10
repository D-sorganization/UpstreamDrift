"""Native Qt input drives the Anatomical Event Table panel (Refs #15522).

Real ``QTest`` clicks operate the ``AnatomicalEventTablePanel`` open button and
table widget under ``QT_QPA_PLATFORM=offscreen``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QFileDialog, QPushButton  # noqa: E402
from pytestqt.qtbot import QtBot  # noqa: E402

from src.tools.anatomical_event_table.gui import AnatomicalEventTablePanel  # noqa: E402

pytestmark = [pytest.mark.e2e, pytest.mark.ui, pytest.mark.headless_safe]

_FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "ui/src/components/analysis/anatomicalEventTable/fixtures/eventTableView.json"
)


@pytest.fixture
def panel(qtbot: QtBot) -> Iterator[AnatomicalEventTablePanel]:
    """Launch the AnatomicalEventTablePanel offscreen and close on teardown."""
    launched = AnatomicalEventTablePanel()
    qtbot.addWidget(launched)
    try:
        launched.resize(960, 600)
        launched.show()
        qtbot.waitUntil(launched.isVisible)
        yield launched
    finally:
        launched.close()


def test_open_golden_event_table_and_preserve_on_invalid_file(
    panel: AnatomicalEventTablePanel,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Click Open button to load golden JSON, select row, and keep rows on error."""
    golden = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    valid_path = tmp_path / "events.json"
    valid_path.write_text(json.dumps(golden["document"]), encoding="utf-8")

    open_btn = panel.findChild(QPushButton)
    assert open_btn is not None
    assert panel.table_widget.table.rowCount() == 0

    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *_args, **_kwargs: (str(valid_path), "JSON (*.json)"),
    )
    QTest.mouseClick(open_btn, Qt.MouseButton.LeftButton)

    expected_rows = golden["view"]["rows"]
    table = panel.table_widget.table
    assert table.rowCount() == len(expected_rows)
    assert panel.source_label.text() == str(valid_path)
    assert panel.error_label.text() == ""

    # Select the first row in the rendered table.
    table.selectRow(0)
    assert table.currentRow() == 0

    # Selecting an invalid JSON file reports an error and preserves existing rows.
    bad_path = tmp_path / "broken.json"
    bad_path.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *_args, **_kwargs: (str(bad_path), "JSON (*.json)"),
    )
    QTest.mouseClick(open_btn, Qt.MouseButton.LeftButton)

    assert "Could not open" in panel.error_label.text()
    assert table.rowCount() == len(expected_rows)
    assert panel.source_label.text() == str(valid_path)
