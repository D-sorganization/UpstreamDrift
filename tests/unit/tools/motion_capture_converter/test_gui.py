"""Offscreen converter tests with synthetic inputs."""

import json
from pathlib import Path
from threading import Event
from typing import Any

import pytest

from src.shared.python.motion_pipeline import converter, sinks
from tests.unit.motion_pipeline.sources.test_trc_adapter import _TRC

try:
    import pytestqt  # noqa: F401
    from PyQt6.QtWidgets import QFileDialog
except (ImportError, OSError) as exc:
    pytest.skip(str(exc), allow_module_level=True)

from src.tools.motion_capture_converter.gui import MotionCaptureConverterWidget

pytestmark = pytest.mark.unit


@pytest.fixture
def widget(qtbot: Any) -> MotionCaptureConverterWidget:
    panel = MotionCaptureConverterWidget()
    qtbot.addWidget(panel)
    panel.source_edit.setText("in.trc")
    panel.destination_edit.setText("out.csv")
    return panel


def test_preview_badge_blocked_then_lossy_after_toggle(
    qtbot: Any, widget: MotionCaptureConverterWidget, monkeypatch: pytest.MonkeyPatch
) -> None:
    def preview(*args: Any, **kw: Any) -> Any:
        assert kw["dry_run"] and kw["to"] is None
        result = {"source": "a", "destination": "b", "status": "blocked"}
        if kw["allow_lossy"]:
            result.update(status="ok", fidelity="lossy")
            return {"files": [{**result, "dropped_fields": ["extra"]}], "summary": {}}
        return {"files": [result], "summary": {}}

    monkeypatch.setattr(converter, "convert_batch", preview)
    assert not widget.target_combo.isEnabled()
    widget.preview_button.click()
    qtbot.waitUntil(lambda: not widget.action_bar.is_running)
    assert widget.badge_label.text() == "blocked"
    widget.allow_lossy_check.setChecked(True)
    assert not widget.badge_label.text()
    widget.preview_button.click()
    qtbot.waitUntil(lambda: not widget.action_bar.is_running)
    assert widget.badge_label.text() == "lossy"
    assert "extra" in widget.dropped_label.text()
    widget.preview_button.click()
    widget.source_edit.setText("changed.trc")
    qtbot.waitUntil(lambda: not widget.action_bar.is_running)
    assert not widget.dropped_label.text() and not widget.badge_label.text()


def test_batch_run_renders_table_and_enables_export(
    qtbot: Any, widget: MotionCaptureConverterWidget, monkeypatch: pytest.MonkeyPatch
) -> None:
    counts = {"ok": 1, "blocked": 1, "failed": 1}
    rows = [{"source": "a", "destination": "b", "status": s} for s in counts]
    monkeypatch.setattr(
        converter, "convert_batch", lambda *a, **k: {"files": rows, "summary": counts}
    )
    assert not widget.export_button.isEnabled()
    widget.run_button.click()
    qtbot.waitUntil(lambda: not widget.action_bar.is_running)
    table = widget.results_table
    assert table.rowCount() == 3
    for i, status in enumerate(counts):
        cell = table.item(i, 2)
        assert cell and cell.text() == status
    assert "ok: 1" in widget.summary_label.text()
    assert widget.export_button.isEnabled()


def test_batch_preview_and_write(
    qtbot: Any,
    widget: MotionCaptureConverterWidget,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    dst.mkdir()
    for name in ("a.trc", "b.trc"):
        (src / name).write_text(_TRC)
    widget.source_edit.setText(str(src / "a.trc"))
    widget.destination_edit.setText(str(tmp_path / "old.trc"))
    widget.run_button.click()
    qtbot.waitUntil(lambda: not widget.action_bar.is_running)
    assert widget.export_button.isEnabled()
    widget.batch_check.setChecked(True)
    widget.target_combo.setCurrentText("trc")
    widget.source_edit.setText(str(src))
    widget.destination_edit.setText(str(dst))
    widget.preview_button.click()
    qtbot.waitUntil(lambda: not widget.action_bar.is_running)
    assert widget.results_table.rowCount() == 2 and not list(dst.iterdir())
    assert widget.badge_label.text() == "exact"
    assert not widget.export_button.isEnabled()
    entered, resume = Event(), Event()
    write = sinks.write_any

    def pause(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        assert resume.wait(5)
        return write(*args, **kwargs)

    monkeypatch.setattr(sinks, "write_any", pause)
    widget.run_button.click()
    try:
        qtbot.waitUntil(entered.is_set)
        assert not widget.export_button.isEnabled()
        assert not widget.action_bar.cancel_button.isEnabled()
        widget.action_bar.cancel_button.click()
    finally:
        resume.set()
        qtbot.waitUntil(lambda: not widget.action_bar.is_running)
    target = tmp_path / "batch.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(target), ""))
    widget.export_button.click()
    files = json.loads(target.read_text())["files"]
    assert {Path(f["destination"]) for f in files} == set(dst.glob("*.trc"))
    assert len(files) == len(list(dst.glob("*.trc.receipt.json"))) == 2


def test_retry_export(
    qtbot: Any,
    widget: MotionCaptureConverterWidget,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src, dst = tmp_path / "input.trc", tmp_path / "out.trc"
    src.write_text(_TRC)
    widget.source_edit.setText(str(src))
    widget.destination_edit.setText(str(dst))
    widget.run_button.click()
    qtbot.waitUntil(lambda: not widget.action_bar.is_running)
    target = tmp_path / "out.trc.receipt.json"
    receipt = target.read_bytes()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(target), ""))
    widget.export_button.click()
    assert target.read_bytes() == receipt
    assert "Choose a new report" in widget.summary_label.text()
    assert (
        converter.convert(dst, tmp_path / "next.trc", dry_run=True).fidelity == "exact"
    )
    target = tmp_path / "missing" / "report.json"
    widget.export_button.click()
    assert widget.export_button.isEnabled()
    assert "Choose a new report" in widget.summary_label.text()
    target = tmp_path / "report.json"
    widget.export_button.click()
    assert json.loads(target.read_text())["summary"]["ok"] == 1
