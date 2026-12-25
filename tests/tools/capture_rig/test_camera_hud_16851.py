"""The live camera HUD row and its wiring into the preview (#16851, capture_rig P1)."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication, QWidget

from src.motion_capture.rig.plan import CaptureMode, RigPlan
from src.motion_capture.rig.sources import Frame, SyntheticFrameSource
from src.tools.capture_rig import styling
from src.tools.capture_rig.camera_health import (
    UNAVAILABLE,
    CameraReading,
    HealthReading,
    Verdict,
    load_health_settings,
    read_health,
)
from src.tools.capture_rig.camera_hud import NO_FRAMES, CameraHud, camera_text
from src.tools.capture_rig.commands import PlanSelection
from src.tools.capture_rig.layout_presets import LayoutStore
from src.tools.capture_rig.preview import CameraWorker, PreviewPanel
from src.tools.capture_rig.simple_panel import CameraChips

pytestmark = [pytest.mark.unit, pytest.mark.ui]

SETTINGS = load_health_settings()
_APP: QApplication | None = None


def _app() -> QApplication:
    global _APP
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    _APP = app  # type: ignore[assignment]
    return _APP  # type: ignore[return-value]


def _camera(fps: float | None, verdict: Verdict) -> CameraReading:
    return CameraReading(fps, 12.0, verdict)


def _reading(
    cameras: dict[str, CameraReading], verdict: Verdict = Verdict.READY
) -> HealthReading:
    return HealthReading(cameras, verdict)


class LossySource:
    """Delivers a frame on every second read, like a camera with nothing ready."""

    def __init__(self, identity: str, fps: int = 12) -> None:
        self._inner = SyntheticFrameSource(identity)
        self._fps = fps
        self._reads = 0

    @property
    def identity(self) -> str:
        return self._inner.identity

    def open(self, mode: CaptureMode, controls: object = None) -> CaptureMode:
        self._inner.open(mode)
        return CaptureMode(width=32, height=24, fps=self._fps, fourcc="BGR3")

    def read(self) -> Frame | None:
        self._reads += 1
        return self._inner.read() if self._reads % 2 else None

    def close(self) -> None:
        self._inner.close()


def _plan(tmp_path: Path) -> Path:
    path = tmp_path / "plan.json"
    cameras = [{"view": "cam_a", "serial": "1"}, {"view": "cam_b", "serial": "2"}]
    plan = {"schema_version": "rig-plan/1.0.0", "name": "two", "cameras": cameras}
    path.write_text(json.dumps(plan), encoding="utf-8")
    return path


def _synthetic(plan: RigPlan) -> dict[str, SyntheticFrameSource]:
    return {c.view: SyntheticFrameSource(c.identity) for c in plan.cameras}


def _panel(tmp_path: Path) -> PreviewPanel:
    store = LayoutStore(user_root=tmp_path / "layouts")
    return PreviewPanel(source_factory=_synthetic, layout_store=store)


def _pump(app: QApplication, until, timeout_s: float = 20.0) -> None:  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and not until():
        app.processEvents()
        time.sleep(0.01)
    assert until(), "condition not reached before the timeout"


# -- chip text ----------------------------------------------------------------


def test_camera_text_shows_the_rate_with_its_unit() -> None:
    text = camera_text("cam_a", _camera(11.96, Verdict.READY))
    assert text == "cam_a  \N{MIDDLE DOT}  12.0 fps"


def test_an_unknown_reading_says_unavailable_never_zero() -> None:
    text = camera_text("cam_a", _camera(None, Verdict.UNKNOWN))
    assert UNAVAILABLE in text
    assert "0" not in text.replace("cam_a", "")


def test_a_released_camera_says_no_frames() -> None:
    assert NO_FRAMES in camera_text("cam_b", _camera(None, Verdict.NOT_READY))


def test_the_chip_never_claims_a_drop_or_sync_reading() -> None:
    """Neither can be observed from the live view, so neither is drawn."""
    _app()
    cameras = {
        "cam_a": _camera(12.0, Verdict.READY),
        "cam_b": _camera(12.0, Verdict.READY),
    }
    hud = CameraHud(lambda: _reading(cameras), SETTINGS)
    hud.refresh()
    shown = " ".join([hud.verdict.text(), *(hud.camera_text(v) for v in hud.views())])
    assert "drop" not in shown.lower()
    assert "sync" not in shown.lower()
    assert "%" not in shown


# -- the row ------------------------------------------------------------------


def test_the_hud_repaints_inside_the_two_to_four_hertz_contract() -> None:
    _app()
    hud = CameraHud(lambda: None, SETTINGS)
    hz = 1000 / hud.repaint_interval_ms()
    assert SETTINGS.hud_min_hz <= hz <= SETTINGS.hud_max_hz


def test_the_hud_is_hidden_until_there_is_a_reading() -> None:
    _app()
    hud = CameraHud(lambda: None, SETTINGS)
    hud.set_running(True)
    assert hud.running
    assert hud.isHidden()


def test_the_hud_shows_the_verdict_and_every_camera() -> None:
    _app()
    cameras = {
        "cam_a": _camera(12.0, Verdict.READY),
        "cam_b": _camera(7.0, Verdict.NOT_READY),
    }
    hud = CameraHud(lambda: _reading(cameras, Verdict.NOT_READY), SETTINGS)
    hud.refresh()
    assert not hud.isHidden()
    assert hud.verdict.text() == Verdict.NOT_READY.value
    assert hud.views() == ("cam_a", "cam_b")
    assert "7.0 of 12 fps" in hud.camera_text("cam_b")
    assert hud.verdict.styleSheet() == styling.chip_style("record")
    assert hud.camera_style("cam_a") == styling.chip_style("ok")


def test_stopping_hides_the_row_and_drops_a_camera_that_left() -> None:
    _app()
    both = {
        "cam_a": _camera(12.0, Verdict.READY),
        "cam_b": _camera(12.0, Verdict.READY),
    }
    state: dict[str, HealthReading | None] = {"reading": _reading(both)}
    hud = CameraHud(lambda: state["reading"], SETTINGS)
    hud.set_running(True)
    assert hud.views() == ("cam_a", "cam_b")
    state["reading"] = _reading({"cam_a": _camera(12.0, Verdict.READY)})
    hud.refresh()
    assert hud.views() == ("cam_a",)
    state["reading"] = None
    hud.set_running(False)
    assert not hud.running
    assert hud.isHidden()


def test_every_chip_explains_what_it_does_and_does_not_measure() -> None:
    _app()
    hud = CameraHud(lambda: _reading({"cam_a": _camera(12.0, Verdict.READY)}), SETTINGS)
    hud.refresh()
    assert "does not measure dropped frames" in hud.verdict.toolTip()
    tip = hud.camera_tooltip("cam_a")
    assert "12.0 fps" in tip
    assert "not the recording frame rate" in tip


def test_stopping_hides_the_row_even_while_a_reading_is_still_offered() -> None:
    _app()
    hud = CameraHud(lambda: _reading({"cam_a": _camera(12.0, Verdict.READY)}), SETTINGS)
    hud.set_running(True)
    assert not hud.isHidden()
    hud.set_running(False)
    assert not hud.running
    assert hud.isHidden()


def test_a_row_on_a_hidden_page_gathers_no_reading() -> None:
    _app()
    calls: list[int] = []

    def provider() -> HealthReading:
        calls.append(1)
        return _reading({"cam_a": _camera(12.0, Verdict.READY)})

    page = QWidget()
    hud = CameraHud(provider, SETTINGS, page)
    hud._tick()
    assert calls == []  # the page is not shown, so the timer costs nothing
    page.show()
    hud._tick()
    assert calls == [1]
    page.close()


# -- the camera thread feeds the counters -------------------------------------


def test_a_worker_is_judged_against_the_rate_its_stream_promised() -> None:
    """A 12 fps live view of a 120 fps plan is healthy at 12, not failing at 120."""
    _app()
    worker = CameraWorker(
        "cam_a", LossySource("x"), CaptureMode(fps=120), health=SETTINGS
    )
    assert worker.target_fps is None
    worker.start()
    try:
        deadline = time.monotonic() + 10
        while worker.frames < 5 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert worker.target_fps == 12.0
    finally:
        worker.stop()
        worker.wait(3000)


def test_reads_that_return_nothing_are_never_reported_as_drops() -> None:
    """Half of this source's reads return ``None``; no drop figure is invented."""
    _app()
    worker = CameraWorker("cam_a", LossySource("x"), CaptureMode(), health=SETTINGS)
    worker.start()
    try:
        deadline = time.monotonic() + 10
        while worker.frames < 20 and time.monotonic() < deadline:
            time.sleep(0.01)
        reading = read_health(
            {"cam_a": worker.counters},
            {"cam_a": worker.target_fps},
            time.monotonic(),
            SETTINGS,
        )
    finally:
        worker.stop()
        worker.wait(3000)
    assert worker.frames >= 20
    assert reading.cameras["cam_a"].fps is not None
    assert not hasattr(reading.cameras["cam_a"], "drop_fraction")
    assert "drop" not in camera_text("cam_a", reading.cameras["cam_a"]).lower()


def test_preview_health_is_none_until_the_cameras_stream(tmp_path: Path) -> None:
    app = _app()
    panel = _panel(tmp_path)
    assert panel.health() is None
    assert panel.hud.isHidden()
    panel.start(PlanSelection(plan=_plan(tmp_path)))
    try:
        _pump(app, lambda: panel.frames_seen("cam_a") and panel.frames_seen("cam_b"))
        _pump(
            app,
            lambda: (
                (reading := panel.health()) is not None
                and all(c.fps is not None for c in reading.cameras.values())
            ),
        )
        reading = panel.health()
        assert reading is not None
        assert set(reading.cameras) == {"cam_a", "cam_b"}
        assert all(c.target_fps is not None for c in reading.cameras.values())
        assert panel.hud.running
        panel.hud.refresh()
        assert panel.hud.views() == ("cam_a", "cam_b")
    finally:
        panel.stop()
    assert panel.health() is None
    assert not panel.hud.running
    assert panel.hud.isHidden()


def test_a_released_view_keeps_the_verdict_from_reading_ready(tmp_path: Path) -> None:
    app = _app()
    panel = _panel(tmp_path)
    panel.start(PlanSelection(plan=_plan(tmp_path)))
    try:
        _pump(app, lambda: panel.frames_seen("cam_a") and panel.frames_seen("cam_b"))
        panel._on_failed("cam_b", "unplugged")
        reading = panel.health()
        assert reading is not None
        assert reading.cameras["cam_b"].verdict is Verdict.NOT_READY
        assert reading.verdict is Verdict.NOT_READY
        panel.hud.refresh()
        assert NO_FRAMES in panel.hud.camera_text("cam_b")
    finally:
        panel.stop()


def test_simple_mode_chips_carry_the_same_hud(tmp_path: Path) -> None:
    app = _app()
    panel = _panel(tmp_path)
    chips = CameraChips(panel)
    assert chips.hud is not panel.hud
    panel.start(PlanSelection(plan=_plan(tmp_path)))
    try:
        _pump(app, lambda: panel.frames_seen("cam_a") and panel.frames_seen("cam_b"))
        assert chips.hud.running
        chips.hud.refresh()
        assert chips.hud.views() == ("cam_a", "cam_b")
    finally:
        panel.stop()
    assert chips.hud.isHidden()
