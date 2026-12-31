"""Offscreen widget tests for the Motion Capture Converter panel (#17901).

Skipped cleanly when PyQt6/pytest-qt cannot load.  Injected fakes stand in
for the WP-5 converter API, pinning only thin-shell behaviour: fidelity
badge, blocked-to-lossy toggle flow, batch table, and receipt export.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

try:
    import PyQt6.QtCore  # noqa: F401
    import pytestqt  # noqa: F401
except (ImportError, OSError) as exc:  # pragma: no cover - environment
    pytest.skip(f"PyQt6/pytest-qt not loadable: {exc}", allow_module_level=True)

from PyQt6.QtWidgets import QFileDialog  # noqa: E402

from src.tools.motion_capture_converter import core  # noqa: E402
from src.tools.motion_capture_converter.gui import (  # noqa: E402
    MotionCaptureConverterWidget,
)

pytestmark = pytest.mark.unit


def _preview(source: str, destination: str, *, allow_lossy: bool) -> core.PreviewResult:
    if not allow_lossy:
        return core.PreviewResult(None, (), True, "requires --allow-lossy")
    return core.PreviewResult("lossy", ("extra",), False, None)


def _batch(source: str, destination: str, **kwargs: Any) -> core.BatchResult:
    rows = (
        core.PanelRow("a.trc", "out/a.csv", "ok", "lossy", None),
        core.PanelRow("b.trc", "out/b.csv", "blocked", None, "nope"),
        core.PanelRow("c.trc", "out/c.csv", "failed", None, "boom"),
    )
    summary = {"ok": 1, "blocked": 1, "failed": 1}
    return core.BatchResult(rows, summary, {"files": [], "summary": summary})


@pytest.fixture
def panel(qtbot: Any) -> MotionCaptureConverterWidget:
    widget = MotionCaptureConverterWidget(preview_fn=_preview, batch_fn=_batch)
    qtbot.addWidget(widget)
    widget.source_edit.setText("in.trc")
    widget.destination_edit.setText("out.csv")
    return widget


def _wait_until(qtbot: Any, predicate: Any) -> None:
    qtbot.waitUntil(predicate, timeout=5000)


def test_preview_badge_blocked_then_lossy_after_toggle(
    qtbot: Any, panel: MotionCaptureConverterWidget
) -> None:
    panel.preview_button.click()
    _wait_until(
        qtbot,
        lambda: (
            panel.badge_label.text() == "blocked" and not panel.action_bar.is_running
        ),
    )
    assert panel.badge_label.text() == "blocked"
    panel.allow_lossy_check.setChecked(True)
    panel.preview_button.click()
    _wait_until(
        qtbot,
        lambda: panel.badge_label.text() == "lossy" and not panel.action_bar.is_running,
    )
    assert panel.badge_label.text() == "lossy"
    assert "extra" in panel.dropped_label.text()


def test_batch_run_renders_table_and_receipt_export(
    qtbot: Any,
    panel: MotionCaptureConverterWidget,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert panel.receipt_button.isEnabled() is False
    panel.run_button.click()
    _wait_until(
        qtbot,
        lambda: panel.results_table.rowCount() == 3 and not panel.action_bar.is_running,
    )
    assert panel.results_table.rowCount() == 3
    statuses = [panel.results_table.item(r, 2).text() for r in range(3)]  # type: ignore[union-attr]
    assert statuses == ["ok", "blocked", "failed"]
    assert "ok: 1" in panel.summary_label.text()
    assert panel.receipt_button.isEnabled() is True
    target = tmp_path / "receipt.json"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", staticmethod(lambda *a: (str(target), ""))
    )
    panel.receipt_button.click()
    assert json.loads(target.read_text(encoding="utf-8"))["summary"] == {
        "ok": 1,
        "blocked": 1,
        "failed": 1,
    }
