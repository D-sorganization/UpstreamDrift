"""Exercise the local recording filter alongside the existing ledger controls."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")

from PyQt6.QtWidgets import QFileDialog, QLabel, QPushButton

from src.tools.matched_swing_browser.gui import MatchedSwingBrowserWidget
from src.tools.matched_swing_browser.model import MatchedSwingBrowserModel

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


@pytest.fixture
def browser(tmp_path: Path, qtbot: Any) -> MatchedSwingBrowserWidget:
    original = MatchedSwingBrowserModel().load_ledger()[0]
    model = MatchedSwingBrowserModel(tmp_path)
    rows = []
    for i, data in enumerate((b"one", b"two", b"two", None)):
        raw = json.dumps(
            {"capture_sha256": sha256(data).hexdigest()} if data else {}
        ).encode()
        path = tmp_path / f"run{i}.json"
        path.write_bytes(raw)
        rows.append(
            original.model_copy(
                update={"sha256": sha256(raw).hexdigest(), "receipt_path": path.name}
            )
        )
    with patch.object(model, "load_ledger", return_value=rows):
        widget = MatchedSwingBrowserWidget(model=model)
        qtbot.addWidget(widget)
        return widget


def choose(widget: MatchedSwingBrowserWidget, path: Path) -> None:
    button = widget.findChild(QPushButton, "findCapture")
    assert button is not None
    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
        button.click()


def test_intersection_and_clear(
    browser: MatchedSwingBrowserWidget, tmp_path: Path, qtbot: Any
) -> None:
    path = tmp_path / "private.c3d"
    path.write_bytes(b"two")
    browser.search_input.setText("run2")
    choose(browser, path)
    label = browser.findChild(QLabel, "captureSummary")
    assert label is not None
    qtbot.waitUntil(lambda: "2 exact" in label.text())
    assert "1 different" in label.text() and "1 missing" in label.text()
    assert "3 of 4" in label.text()
    assert path.name not in label.text()
    assert sha256(b"two").hexdigest()[:10] in label.text()
    assert browser.table.rowCount() == 1
    browser.search_input.clear()
    assert browser.table.rowCount() == 2
    assert {
        item.text() for i in range(2) if (item := browser.table.item(i, 6)) is not None
    } == {
        "run1.json",
        "run2.json",
    }
    browser.reset_button.click()
    assert browser.table.rowCount() == 4
    assert label.isHidden()


def test_no_match_and_failed_replacement(
    browser: MatchedSwingBrowserWidget, tmp_path: Path, qtbot: Any
) -> None:
    path = tmp_path / "other.c3d"
    path.write_bytes(b"three")
    choose(browser, path)
    label = browser.findChild(QLabel, "captureSummary")
    assert label is not None
    qtbot.waitUntil(lambda: "0 exact" in label.text())
    assert browser.table.rowCount() == 0
    choose(browser, tmp_path / "absent.c3d")
    qtbot.waitUntil(lambda: "Could not" in label.text())
    assert browser.table.rowCount() == 4
    assert "absent" not in label.text()


def test_clear_or_reload_discards_late_completion(
    browser: MatchedSwingBrowserWidget, tmp_path: Path, qtbot: Any
) -> None:
    path = tmp_path / "one.c3d"
    path.write_bytes(b"one")
    button = browser.findChild(QPushButton, "clearCapture")
    assert button is not None
    with patch(
        "src.tools.matched_swing_browser.capture_filter.QThreadPool.globalInstance"
    ) as pool:
        choose(browser, path)
        first = pool.return_value.start.call_args.args[0]
        button.click()
        first()
        assert browser.table.rowCount() == 4
        choose(browser, path)
        second = pool.return_value.start.call_args.args[0]
        second()
        browser.reload_ledger()
        qtbot.wait(80)
        assert browser.table.rowCount() == 0
        assert button.isHidden()


def test_worker_unavailable(
    browser: MatchedSwingBrowserWidget, tmp_path: Path, qtbot: Any
) -> None:
    with patch(
        "src.tools.matched_swing_browser.capture_filter.QThreadPool.globalInstance",
        return_value=None,
    ):
        choose(browser, tmp_path / "missing.c3d")
        label = browser.findChild(QLabel, "captureSummary")
        assert label is not None
        qtbot.waitUntil(lambda: "Could not" in label.text())
        assert browser.table.rowCount() == 4
