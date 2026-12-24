"""Recorded outputs of the Swing Report Package window (#17268, epic #17252 B2).

The real ``SwingReportWindow`` is driven offscreen and everything it shows is
compared with ``fixtures/recorded_window_outputs.json``, so extracting its
logic is held to what the window showed before the extraction.

The tests never write the fixture. After an intended change, regenerate it
from the repository root and review the diff::

    python3 -m tests.tools.swing_report_package.test_recorded_outputs --regenerate
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

try:
    from PyQt6.QtCore import PYQT_VERSION_STR, Qt
    from PyQt6.QtWidgets import QApplication
except (ImportError, OSError) as exc:
    pytest.skip(f"PyQt6 not loadable: {exc}", allow_module_level=True)
if not isinstance(PYQT_VERSION_STR, str):
    pytest.skip("Real PyQt6 required", allow_module_level=True)

from src.tools.swing_report_package.gui import SwingReportWindow  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.ui, pytest.mark.headless_safe]

FIXTURE = Path(__file__).with_name("fixtures") / "recorded_window_outputs.json"
SECTIONS = ("items", "packages", "log", "buttons")
#: Relative and absent, so the real child process exits on "no bundle file".
BUNDLE, OUT = "recorded/swing.npz", "recorded/out"
PYTHON = "<python>"
PROCESS_TIMEOUT_MS = 45_000


def _package_outputs(window: SwingReportWindow, package: str) -> dict[str, Any]:
    """The ticked item labels and the preview text of ``package``."""
    window.package.setCurrentText(package)
    window.preview()
    rows = (window.items.item(i) for i in range(window.items.count()))
    ticked = [
        row.text()
        for row in rows
        if row is not None and row.checkState() == Qt.CheckState.Checked
    ]
    return {"ticked": ticked, "preview": window.log.toPlainText().splitlines()}


def _run_log(window: SwingReportWindow) -> str:
    """Press Run on an emptied log and return what the window logged."""
    window.log.clear()
    window.run()
    return window.log.toPlainText()


def _button_states(window: SwingReportWindow) -> dict[str, bool]:
    return {key: button.isEnabled() for key, button in window.buttons.items()}


def _choose_recorded_run(window: SwingReportWindow) -> None:
    """Tick one item outside the package and untick one in it (add and drop)."""
    window.package.setCurrentText("midhands")
    for name, state in (
        ("case_ztcf", Qt.CheckState.Checked),
        ("midhands_phase_sheet", Qt.CheckState.Unchecked),
    ):
        (row,) = window.items.findItems(f": {name}]", Qt.MatchFlag.MatchEndsWith)
        assert row.checkState() != state, f"{name} already is {state}"
        row.setCheckState(state)


def record_window() -> dict[str, Any]:
    """Drive a fresh window and return its outputs, free of host details."""
    app = QApplication.instance() or QApplication(["recorded-outputs"])
    window = SwingReportWindow()
    try:
        idle = _button_states(window)
        items = [window.items.item(i) for i in range(window.items.count())]
        names = [window.package.itemText(i) for i in range(window.package.count())]
        packages = {name: _package_outputs(window, name) for name in names}

        _choose_recorded_run(window)
        no_bundle = _run_log(window)
        window.bundle.setText(BUNDLE)
        no_out = _run_log(window)
        window.out.setText(OUT)
        started = _run_log(window).replace(sys.executable, PYTHON)
        running = _button_states(window)
        assert window.process is not None, "the window did not start a process"
        assert window.process.waitForFinished(PROCESS_TIMEOUT_MS), "run timed out"
        return {
            "items": [item.text() for item in items if item is not None],
            "packages": packages,
            "log": {
                "error_without_bundle": no_bundle,
                "error_without_out": no_out,
                "started": started,
                "finished": window.log.toPlainText().splitlines()[-1],
            },
            "buttons": {
                "idle": idle,
                "running": running,
                "after_run": _button_states(window),
            },
        }
    finally:
        window.stop()
        window.close()
        window.deleteLater()
        app.processEvents()


def serialise(recording: dict[str, Any]) -> str:
    """The fixture text of ``recording``."""
    return json.dumps(recording, indent=2, ensure_ascii=False) + "\n"


@pytest.fixture(scope="module")
def live() -> dict[str, Any]:
    """One recording of the live window, shared by the comparisons."""
    return record_window()


@pytest.mark.parametrize("section", SECTIONS)
def test_live_window_matches_recording(live: dict[str, Any], section: str) -> None:
    """Each part of the live window equals its recorded value."""
    recorded = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert live[section] == recorded[section]


def test_fixture_is_exactly_the_serialised_recording(live: dict[str, Any]) -> None:
    """A second recording gives the committed text: stable and complete."""
    text = FIXTURE.read_text(encoding="utf-8")
    assert serialise(live) == text
    assert serialise(record_window()) == text


def test_fixture_holds_no_host_detail() -> None:
    """No absolute path, home folder or timestamp is in the fixture."""
    text = FIXTURE.read_text(encoding="utf-8")
    assert sys.executable not in text
    assert str(Path.home()) not in text
    assert not re.search(r"(?<![\w>.])/\w+/|[A-Za-z]:\\", text), "absolute path"
    assert not re.search(r"\d{4}-\d{2}-\d{2}|\d{2}:\d{2}:\d{2}", text), "timestamp"


def main() -> None:
    """Rewrite the fixture; the flag is required so it is always deliberate."""
    parser = argparse.ArgumentParser(description="Rewrite the recorded outputs.")
    parser.add_argument("--regenerate", action="store_true", required=True)
    parser.parse_args()
    FIXTURE.parent.mkdir(exist_ok=True)
    FIXTURE.write_text(serialise(record_window()), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
