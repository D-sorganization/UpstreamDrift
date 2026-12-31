"""A released camera's reader thread must end, whatever released it (#17064).

One reader thread left running took down unrelated tests on the same xdist
worker in two ways: it held the interpreter lock, so slow tests ran past their
time limit, and it read a clock another test had patched, which raised inside
``QThread.run`` and made PyQt abort the process.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication

from src.motion_capture.rig.plan import CaptureMode
from src.motion_capture.rig.sources import SyntheticFrameSource
from src.tools.capture_rig.layout_presets import LayoutStore
from src.tools.capture_rig.preview import CameraWorker, PreviewPanel

pytestmark = [pytest.mark.unit, pytest.mark.ui]

_APP = QApplication.instance() or QApplication(sys.argv[:1])


def _started(view: str) -> CameraWorker:
    """A worker that has delivered at least one frame."""
    worker = CameraWorker(view, SyntheticFrameSource(view), CaptureMode())
    worker.start()
    deadline = time.perf_counter() + 5.0
    while not worker.frames and time.perf_counter() < deadline:
        time.sleep(0.005)
    assert worker.frames, "the synthetic camera never delivered a frame"
    return worker


def test_a_failed_view_ends_its_reader_thread(tmp_path: Path) -> None:
    panel = PreviewPanel(layout_store=LayoutStore(user_root=tmp_path / "layouts"))
    worker = _started("cam_a")
    panel._workers["cam_a"] = worker
    try:
        panel._on_failed("cam_a", "unplugged")
        assert worker.isFinished(), "the released camera is still being read"
    finally:
        worker.stop()
        worker.wait(3000)


def test_a_patched_process_clock_does_not_reach_a_running_reader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _started("cam_a")
    try:
        monkeypatch.setattr(time, "monotonic", lambda: 0.0)
        seen = worker.frames
        time.sleep(0.2)
        assert worker.isRunning()
        assert worker.frames > seen
        stamp = worker.counters.last_timestamp_s
        assert stamp is not None and stamp > 0.0
    finally:
        worker.stop()
        worker.wait(3000)
