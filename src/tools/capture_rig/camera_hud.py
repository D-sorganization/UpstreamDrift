"""Live camera HUD: frame rate, drops, sync and a verdict (#16851, capture_rig P1).

A row of chips over the readings :mod:`.camera_health` computes. The widget
owns nothing but the row: it asks a provider for one
:class:`~.camera_health.HealthReading` on a 2-4 Hz timer (the cadence comes from
``camera_health.json``), so the camera threads are never touched from here and
a repaint costs one lock-free read per camera. A reading that cannot be known
says ``Unavailable``; it is never drawn as zero or as healthy.
"""

from __future__ import annotations

from collections.abc import Callable

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import QLabel, QWidget

from src.shared.python.theme.layout_metrics import LayoutMetrics

from . import styling
from .camera_health import (
    UNAVAILABLE,
    CameraReading,
    HealthReading,
    HealthSettings,
    Verdict,
    format_fps,
    format_percent,
    format_skew_ms,
)
from .flow_layout import FlowLayout

__all__ = ["NO_FRAMES", "CameraHud", "HealthProvider", "camera_text"]

HealthProvider = Callable[[], HealthReading | None]
MS_PER_S = 1000
NO_FRAMES = "No frames"
SYNC_LABEL = "Sync"
SEPARATOR = "  \N{MIDDLE DOT}  "
_CHIP_KIND = {
    Verdict.READY: "ok",
    Verdict.WARNING: "warning",
    Verdict.NOT_READY: "record",
    Verdict.UNKNOWN: "neutral",
}
_VERDICT_TIP = (
    "Live check of every camera before you record.\n"
    "Ready: each camera delivers the frame rate it was asked for, drops almost "
    "nothing, and the views line up in time.\n"
    "Warning: usable, but below target.\n"
    "Not ready: a recording made now would be missing frames or mis-paired."
)
_SYNC_TIP = (
    "How far apart in time the best-matched frames of the cameras are.\n"
    "Warning above {warn:g} ms, not ready above {fail:g} ms: beyond that the "
    "views show different instants of the swing."
)
_CAMERA_TIP = (
    "{view}: asked for {requested:g} fps.\n"
    "Frame rate is measured over the last {window:g} s; dropped is the share "
    "of frames the camera skipped since it opened."
)


def camera_text(view: str, reading: CameraReading) -> str:
    """The chip text for one camera.

    A camera with no counters at all (released or never opened) says
    :data:`NO_FRAMES`; one still waiting for its first frames says
    ``Unavailable`` once, not once per reading.
    """
    if reading.fps is None and reading.drop_fraction is None:
        state = NO_FRAMES if reading.verdict is Verdict.NOT_READY else UNAVAILABLE
        return f"{view}{SEPARATOR}{state}"
    dropped = f"{format_percent(reading.drop_fraction)} dropped"
    if reading.drop_fraction is None:
        dropped = f"drops {UNAVAILABLE.lower()}"
    return SEPARATOR.join((view, format_fps(reading.fps), dropped))


class CameraHud(QWidget):
    """Verdict, per-camera and sync chips, repainted on a slow timer.

    Invariant: the row is hidden whenever the provider has no reading, so a
    stale number is never left on screen after the cameras are released.
    """

    def __init__(
        self,
        provider: HealthProvider,
        settings: HealthSettings,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._provider = provider
        self._settings = settings
        self._cameras: dict[str, QLabel] = {}
        self._flow = FlowLayout(self, spacing=LayoutMetrics.SPACING_SM)
        self._flow.setContentsMargins(0, 0, 0, 0)
        self.verdict = self._chip(_VERDICT_TIP)
        self.sync = self._chip(
            _SYNC_TIP.format(warn=settings.skew_warn_ms, fail=settings.skew_fail_ms)
        )
        self._timer = QTimer(self)
        self._timer.setInterval(round(MS_PER_S / settings.hud_repaint_hz))
        self._timer.timeout.connect(self.refresh)
        self.hide()

    def _chip(self, tooltip: str) -> QLabel:
        chip = QLabel()
        chip.setTextFormat(Qt.TextFormat.PlainText)
        chip.setToolTip(tooltip)
        self._flow.addWidget(chip)
        return chip

    @property
    def running(self) -> bool:
        """Whether the repaint timer is ticking."""
        return self._timer.isActive()

    def repaint_interval_ms(self) -> int:
        """Milliseconds between repaints (2-4 Hz by the settings contract)."""
        return self._timer.interval()

    def set_running(self, on: bool) -> None:
        """Start or stop repainting; stopping hides the row at once."""
        if on:
            self._timer.start()
        else:
            self._timer.stop()
        self.refresh()

    def camera_text(self, view: str) -> str:
        """The text on ``view``'s chip (``KeyError`` for a view never shown)."""
        return self._cameras[view].text()

    def views(self) -> tuple[str, ...]:
        """The cameras that currently have a chip, in row order."""
        return tuple(v for v, chip in self._cameras.items() if not chip.isHidden())

    def refresh(self) -> None:
        """Repaint from one provider reading, or hide when there is none."""
        reading = self._provider()
        if reading is None or not reading.cameras:
            self.hide()
            return
        self._set(self.verdict, reading.verdict.value, reading.verdict)
        for view, camera in reading.cameras.items():
            self._set(
                self._camera_chip(view), camera_text(view, camera), camera.verdict
            )
            self._cameras[view].setToolTip(
                _CAMERA_TIP.format(
                    view=view,
                    requested=camera.requested_fps,
                    window=self._settings.fps_window_s,
                )
            )
        for view, chip in self._cameras.items():
            chip.setVisible(view in reading.cameras)
        self._show_sync(reading)
        self.show()

    def _show_sync(self, reading: HealthReading) -> None:
        self.sync.setVisible(len(reading.cameras) > 1)
        text = f"{SYNC_LABEL} {format_skew_ms(reading.skew_ms)}"
        self._set(self.sync, text, reading.skew_verdict)

    def _camera_chip(self, view: str) -> QLabel:
        if view not in self._cameras:
            self._cameras[view] = self._chip("")
            self._flow.removeWidget(self.sync)  # the sync chip stays last
            self._flow.addWidget(self.sync)
        return self._cameras[view]

    @staticmethod
    def _set(chip: QLabel, text: str, verdict: Verdict) -> None:
        """Touch the label only when something changed, so idle repaints are free."""
        style = styling.chip_style(_CHIP_KIND[verdict])
        if chip.text() != text:
            chip.setText(text)
        if chip.styleSheet() != style:
            chip.setStyleSheet(style)
