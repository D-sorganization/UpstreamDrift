"""Best-match model feature row of the Results Playback panel (#16382).

The thin Qt layer over :mod:`best_match_features`: GRF/CoP, flexible shaft and
advanced graphics switches, a jump to the Shot card's impact and one status
line. The panel's scene hook calls :meth:`decorate`; the Shot card calls
:meth:`show_impact`.
"""

from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import Any

import numpy as np
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton

from src.tools.model_explorer import best_match_features as bmf

logger = logging.getLogger(__name__)


class BestMatchFeatureRow(QHBoxLayout):
    """Switches for the best-match model features of one played run."""

    def __init__(self, panel: Any, playback: Any, pose: Any) -> None:
        super().__init__()
        self._panel, self._playback, self._pose = panel, playback, pose
        self._settings = bmf.FeatureSettings()
        self._grf = bmf.GroundReactionOverlay(pose, self._settings)
        self._shaft_future: Future[bmf.FlexibleShaftOverlay | None] | None = None
        self._shaft_executor = ThreadPoolExecutor(1, thread_name_prefix="flex-shaft")
        self._shaft_missing = False
        self._shaft_failure: str | None = None
        self._closed = False
        self._impact_index: int | None = None
        self._poll = QTimer(panel)
        self._poll.setInterval(100)
        self._poll.timeout.connect(self._poll_grf)
        self.addWidget(QLabel("Best-match model:"))
        self.impact_button = QPushButton("Jump to impact")
        self.impact_button.setObjectName("BestMatchImpact")
        self.impact_button.setEnabled(False)
        self.impact_button.setToolTip("Scrub to the Shot card's impact or closest pass")
        self.impact_button.clicked.connect(self.jump_to_impact)
        self.addWidget(self.impact_button)
        self.grf_check = self._check("GRF/CoP", "BestMatchGrfCop", False)
        self.shaft_check = self._check("Flexible shaft", "BestMatchFlexShaft", False)
        self.graphics_check = self._check(
            "Advanced graphics", "BestMatchGraphics", True
        )
        self.impact_label = QLabel("Impact: waiting for the Shot card")
        self.addWidget(self.impact_label)
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.addWidget(self.status_label, 1)

    def _check(self, text: str, name: str, checked: bool) -> QCheckBox:
        box = QCheckBox(text)
        box.setObjectName(name)
        box.setChecked(checked)
        box.toggled.connect(self._changed)
        self.addWidget(box)
        return box

    def _redraw(self) -> None:
        if not self._closed:
            self._panel.show_frame(self._panel.current_frame)

    def _changed(self) -> None:
        if self.grf_check.isChecked() and not self._grf.request().done():
            self._poll.start()
        if self.shaft_check.isChecked():
            self._shaft_overlay()
            if self._shaft_pending():
                self._poll.start()
        self._redraw()

    def _shaft_pending(self) -> bool:
        future = self._shaft_future
        return future is not None and not future.done()

    def _poll_grf(self) -> None:
        grf_waiting = self.grf_check.isChecked() and not self._grf.request().done()
        if not grf_waiting and not self._shaft_pending():
            self._poll.stop()
            self._redraw()

    def wait_until_ready(self, timeout_s: float) -> None:
        """Block until the enabled overlays are built, then redraw (audits)."""
        if self.grf_check.isChecked():
            self._grf.request().result(timeout=timeout_s)
        if self.shaft_check.isChecked():
            self._shaft_overlay()
            if self._shaft_future is not None:
                wait([self._shaft_future], timeout=timeout_s)
        self._poll_grf()

    def _build_shaft_overlay(self) -> bmf.FlexibleShaftOverlay | None:
        """Worker: track the club geoms and build the cantilever overlay."""
        track = bmf.shaft_track(self._playback.geom_tracks(bmf.CLUB_GEOMS))
        if track is None:
            return None
        return bmf.FlexibleShaftOverlay(track, self._pose, self._settings)

    def _shaft_overlay(self) -> bmf.FlexibleShaftOverlay | None:
        """The bent-shaft overlay once built; it is built off the GUI thread."""
        if self._closed:
            return None
        if self._shaft_future is None and not self._shaft_missing:
            self._shaft_future = self._shaft_executor.submit(self._build_shaft_overlay)
        future = self._shaft_future
        if future is None or not future.done() or future.cancelled():
            return None
        error = future.exception()
        if error is not None:
            if self._shaft_failure is None:
                logger.error("flexible shaft failed: %s", error, exc_info=error)
            self._shaft_failure = f"{type(error).__name__}: {error}"
            return None
        overlay = future.result()
        if overlay is None:
            self._shaft_missing = True
        return overlay

    def decorate(self, scene: Any, index: int) -> None:
        """Scene hook: render flags, then the GRF/CoP and bent-shaft geoms."""
        bmf.apply_graphics(scene, self.graphics_check.isChecked())
        lines = []
        if self.grf_check.isChecked():
            self._grf.decorate(scene, index)
            lines.append(self._grf.readout(index))
        shaft = self._shaft_overlay() if self.shaft_check.isChecked() else None
        if shaft is not None:
            shaft.decorate(scene, index)
            lines.append(shaft.readout(index))
        elif self.shaft_check.isChecked():
            lines.append(self._shaft_status())
        self.status_label.setText("; ".join(lines))

    def _shaft_status(self) -> str:
        if self._shaft_failure is not None:
            return f"Flexible shaft unavailable ({self._shaft_failure})"
        if self._shaft_missing:
            return "Flexible shaft unavailable: no club shaft in this scene"
        return "Computing flexible shaft..."

    def show_impact(self, summary: Any) -> None:
        """The exporter's impact verdict; the jump needs its time (the contact,
        or a miss's closest approach)."""
        self.impact_label.setText(bmf.impact_text(summary))
        when = summary.impact_time_s
        times = np.asarray(self._pose.time_s, dtype=float)
        self._impact_index = None
        if when is not None:
            self._impact_index = int(np.argmin(np.abs(times - when)))
        self.impact_button.setEnabled(when is not None)

    def jump_to_impact(self) -> None:
        """Seek the playback panel to the detected impact frame, if any."""
        if self._impact_index is not None:
            self._panel.show_frame(self._impact_index)

    def close(self) -> None:
        """Stop the GRF poll timer and release the GRF and shaft workers."""
        self._closed = True
        self._poll.stop()
        self._grf.close()
        self._shaft_executor.shutdown(wait=False, cancel_futures=True)
