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

from PyQt6.QtWidgets import QApplication

from src.motion_capture.rig.plan import CaptureMode, RigPlan
from src.motion_capture.rig.sources import Frame, SyntheticFrameSource
from src.tools.capture_rig import styling
from src.tools.capture_rig.camera_health import (
    UNAVAILABLE,
    CameraReading,
    HealthReading,
    Verdict,
    load_health_settings,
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


def _camera(fps: float | None, drop: float | None, verdict: Verdict) -> CameraReading:
    return CameraReading(fps, drop, 60.0, verdict)


def _reading(
    cameras: dict[str, CameraReading],
    skew_ms: float | None = 2.0,
    verdict: Verdict = Verdict.READY,
) -> HealthReading:
    skew = Verdict.UNKNOWN if skew_ms is None else Verdict.READY
    return HealthReading(cameras, skew_ms, skew, verdict)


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


def test_camera_text_shows_rate_and_drops_with_units() -> None:
    text = camera_text("cam_a", _camera(59.94, 0.004, Verdict.READY))
    assert text == "cam_a  \N{MIDDLE DOT}  59.9 fps  \N{MIDDLE DOT}  0.4% dropped"


def test_an_unknown_reading_says_unavailable_never_zero() -> None:
    text = camera_text("cam_a", _camera(None, None, Verdict.UNKNOWN))
    assert UNAVAILABLE in text
    assert "0" not in text.replace("cam_a", "")


def test_a_released_camera_says_no_frames() -> None:
    assert NO_FRAMES in camera_text("cam_b", _camera(None, None, Verdict.NOT_READY))


def test_a_known_rate_with_unknown_drops_keeps_the_rate() -> None:
    text = camera_text("cam_a", _camera(60.0, None, Verdict.UNKNOWN))
    assert "60.0 fps" in text
    assert UNAVAILABLE.lower() in text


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


def test_the_hud_shows_verdict_cameras_and_sync() -> None:
    _app()
    cameras = {
        "cam_a": _camera(60.0, 0.0, Verdict.READY),
        "cam_b": _camera(41.0, 0.0, Verdict.NOT_READY),
    }
    hud = CameraHud(lambda: _reading(cameras, 2.0, Verdict.NOT_READY), SETTINGS)
    hud.refresh()
    assert not hud.isHidden()
    assert hud.verdict.text() == Verdict.NOT_READY.value
    assert hud.views() == ("cam_a", "cam_b")
    assert "41.0 fps" in hud.camera_text("cam_b")
    assert hud.sync.text() == "Sync 2.0 ms"
    assert hud.verdict.styleSheet() == styling.chip_style("record")
    assert hud._cameras["cam_a"].styleSheet() == styling.chip_style("ok")


def test_one_camera_has_no_sync_chip() -> None:
    _app()
    only = {"cam_a": _camera(60.0, 0.0, Verdict.READY)}
    hud = CameraHud(lambda: _reading(only, None), SETTINGS)
    hud.refresh()
    assert hud.sync.isHidden()
    assert hud.verdict.text() == Verdict.READY.value


def test_stopping_hides_the_row_and_drops_a_camera_that_left() -> None:
    _app()
    state: dict[str, HealthReading | None] = {
        "reading": _reading(
            {
                "cam_a": _camera(60.0, 0.0, Verdict.READY),
                "cam_b": _camera(60.0, 0.0, Verdict.READY),
            }
        )
    }
    hud = CameraHud(lambda: state["reading"], SETTINGS)
    hud.set_running(True)
    assert hud.views() == ("cam_a", "cam_b")
    state["reading"] = _reading({"cam_a": _camera(60.0, 0.0, Verdict.READY)}, None)
    hud.refresh()
    assert hud.views() == ("cam_a",)
    state["reading"] = None
    hud.set_running(False)
    assert not hud.running
    assert hud.isHidden()


def test_every_chip_explains_itself() -> None:
    _app()
    hud = CameraHud(
        lambda: _reading({"cam_a": _camera(60.0, 0.0, Verdict.READY)}), SETTINGS
    )
    hud.refresh()
    assert "Not ready" in hud.verdict.toolTip()
    assert f"{SETTINGS.skew_warn_ms:g} ms" in hud.sync.toolTip()
    assert "60 fps" in hud._cameras["cam_a"].toolTip()


# -- the camera thread feeds the counters -------------------------------------


def test_a_sequence_gap_counts_as_dropped_frames() -> None:
    _app()
    worker = CameraWorker(
        "cam_a", SyntheticFrameSource("x"), CaptureMode(), health=SETTINGS
    )
    blank = SyntheticFrameSource("y")
    blank.open(CaptureMode())
    image = blank.read().image  # type: ignore[union-attr]
    for seq in (0, 1, 5, 6):
        worker._count(Frame(image=image, seq=seq, t_ns=0))
    snap = worker.counters.snapshot(time.monotonic(), SETTINGS)
    assert snap.drop_fraction == pytest.approx(3 / 7)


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
        assert reading.skew_ms is not None
        assert all(c.drop_fraction == 0.0 for c in reading.cameras.values())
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
