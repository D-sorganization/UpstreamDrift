"""Live camera HUD: per-camera frame rate and a verdict (#16851, capture_rig P1).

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
)
from .control_tips import describe
from .flow_layout import FlowLayout

__all__ = ["NO_FRAMES", "CameraHud", "HealthProvider", "camera_text"]

HealthProvider = Callable[[], HealthReading | None]
MS_PER_S = 1000
NO_FRAMES = "No frames"
SEPARATOR = "  \N{MIDDLE DOT}  "
_CHIP_KIND = {
    Verdict.READY: "ok",
    Verdict.WARNING: "warning",
    Verdict.NOT_READY: "record",
    Verdict.UNKNOWN: "neutral",
}
_VERDICT_TIP = (
    "Live check of every camera in the plan.\n"
    "Ready: each camera's live view arrives at the rate it should.\n"
    "Warning: a live view is arriving slower than it should.\n"
    "Not ready: a camera is delivering too few frames, or none.\n"
    "This checks the live view only; it does not measure dropped frames or "
    "how well the cameras line up in a recording."
)
_CAMERA_TIP = (
    "{view}: live view, measured over the last {window:g} s; it should arrive "
    "at {target}.\n"
    "The live view is a lighter stream than the recording, so this shows the "
    "camera is delivering, not the recording frame rate."
)


def camera_text(view: str, reading: CameraReading) -> str:
    """The chip text for one camera.

    A camera with no counters at all (released or never opened) says
    :data:`NO_FRAMES`; one still waiting for its first frames says
    ``Unavailable``, never a zero. A camera that is not ready also says the rate
    it should reach, so its colour explains itself.
    """
    if reading.fps is None:
        state = NO_FRAMES if reading.verdict is Verdict.NOT_READY else UNAVAILABLE
        return f"{view}{SEPARATOR}{state}"
    if reading.verdict is Verdict.READY or reading.target_fps is None:
        return f"{view}{SEPARATOR}{format_fps(reading.fps)}"
    return f"{view}{SEPARATOR}{reading.fps:.1f} of {reading.target_fps:g} fps"


class CameraHud(QWidget):
    """A verdict chip and one chip per camera, repainted on a slow timer.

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
        self.verdict = self._chip()
        describe(self.verdict, _VERDICT_TIP)
        self._timer = QTimer(self)
        self._timer.setInterval(round(MS_PER_S / settings.hud_repaint_hz))
        self._timer.timeout.connect(self._tick)
        self.hide()

    def _chip(self) -> QLabel:
        chip = QLabel()
        chip.setTextFormat(Qt.TextFormat.PlainText)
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
        """Start or stop repainting; stopping hides the row at once.

        Postcondition: stopped means hidden, whatever the provider still holds.
        """
        if on:
            self._timer.start()
            self.refresh()
        else:
            self._timer.stop()
            self.hide()

    def _tick(self) -> None:
        """A timer repaint, skipped while the page holding the row is not shown.

        Simple and Advanced mode each hold a row over the same cameras; only
        the one on the visible page gathers a reading.
        """
        holder = self.parentWidget()
        if holder is None or holder.isVisible():
            self.refresh()

    def camera_text(self, view: str) -> str:
        """The text on ``view``'s chip (``KeyError`` for a view never shown)."""
        return self._cameras[view].text()

    def camera_style(self, view: str) -> str:
        """The stylesheet on ``view``'s chip, which carries its verdict colour."""
        return self._cameras[view].styleSheet()

    def camera_tooltip(self, view: str) -> str:
        """What ``view``'s chip says it measures."""
        return self._cameras[view].toolTip()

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
            describe(
                self._cameras[view],
                _CAMERA_TIP.format(
                    view=view,
                    target=format_fps(camera.target_fps).lower(),
                    window=self._settings.fps_window_s,
                ),
            )
        for view, chip in self._cameras.items():
            chip.setVisible(view in reading.cameras)
        self.show()

    def _camera_chip(self, view: str) -> QLabel:
        if view not in self._cameras:
            self._cameras[view] = self._chip()
        return self._cameras[view]

    @staticmethod
    def _set(chip: QLabel, text: str, verdict: Verdict) -> None:
        """Touch the label only when something changed, so idle repaints are free."""
        style = styling.chip_style(_CHIP_KIND[verdict])
        if chip.text() != text:
            chip.setText(text)
        if chip.styleSheet() != style:
            chip.setStyleSheet(style)
