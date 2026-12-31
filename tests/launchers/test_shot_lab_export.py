"""Offscreen export from a committed preview, including cancellation and failure."""

from pathlib import Path

import pytest

pytest.importorskip("PyQt6")
from PyQt6.QtTest import QSignalSpy
from PyQt6.QtWidgets import QFileDialog

from src.tools.shot_pattern_analysis import shot_lab_video
from src.tools.shot_pattern_analysis.shot_lab_preview import LabRequest, preview

pytestmark = pytest.mark.unit


def test_desktop_exports_snapshot_and_preserves_existing_file(
    tracer_widget, tmp_path: Path, monkeypatch
) -> None:
    lab = tracer_widget.shot_lab
    assert not lab.export.isEnabled()
    result = preview(LabRequest(preset="low", seed=18, count=5))
    lab._show_result(result, "")
    assert lab.export.isEnabled()
    target = tmp_path / "low.mp4"
    target.write_bytes(b"original")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: ("", ""))
    lab.export.click()
    assert lab.export.isEnabled()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(target), ""))
    seen = []

    def fail(snapshot):
        seen.append(snapshot)
        raise OSError("encoder unavailable")

    monkeypatch.setattr(shot_lab_video, "encode", fail)
    spy = QSignalSpy(lab.finished)
    lab.export.click()
    assert not lab.export.isEnabled()
    assert spy.wait(5000)
    assert seen == [result]
    assert target.read_bytes() == b"original"
    assert "encoder unavailable" in lab.status.text()
    assert lab.export.isEnabled()
    monkeypatch.setattr(shot_lab_video, "encode", lambda snapshot: b"encoded movie")
    lab.export.click()
    assert spy.wait(5000)
    assert target.read_bytes() == b"encoded movie"
    lab.seed.setValue(11)
    assert not lab.export.isEnabled()
