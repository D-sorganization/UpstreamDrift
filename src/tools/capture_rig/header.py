"""The tile's header: session line, status strip and layout bar (#9816).

:class:`TileStatus` is the Qt-free model of what the strip shows (cameras
live, recorder phase, last take outcome); :class:`StatusStrip` renders it
as themed chips and :class:`HeaderBar` frames session line, strip and the
pane :class:`~.layout.LayoutBar` as one toolbar. Styles come from
:mod:`.styling`; :meth:`HeaderBar.restyle` re-reads them on a theme change.

The bar wraps (#9846): its parts are laid out by :class:`~.flow_layout.
FlowLayout` and the session line elides, so a long session path can never
set a floor under the width of the whole tile.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFrame, QLabel, QSizePolicy, QWidget

from .flow_layout import FlowLayout
from .labels import ElidedLabel

from src.shared.python.core.contracts import require
from src.shared.python.theme.layout_metrics import LayoutMetrics
from src.shared.python.theme.typography import Sizes, Weights, get_qfont

from . import styling
from .record_bar import Phase

IDLE_TEXT = "recorder idle"


def cameras_text(live: int) -> str:
    """How many cameras are sending pictures. Precondition: ``live >= 0``."""
    require(live >= 0, "camera count must be non-negative", live)
    return "cameras: none live" if live == 0 else f"cameras: {live} live"


def recording_kind(phase: Phase) -> str:
    """Chip kind for the recorder phase (see :data:`styling.CHIP_KINDS`)."""
    if phase is Phase.RECORDING:
        return "record"
    return "warning" if phase is Phase.COUNTDOWN else "neutral"


@dataclass(frozen=True)
class TileStatus:
    """What the status strip shows. Invariant: ``cameras_live >= 0``."""

    cameras_live: int = 0
    phase: Phase = Phase.IDLE
    readout: str = ""
    last_take_code: int | None = None

    def __post_init__(self) -> None:
        require(self.cameras_live >= 0, "camera count must be non-negative")

    def with_last_take(self, exit_code: int) -> TileStatus:
        """This status after a take ended with ``exit_code``."""
        return replace(self, last_take_code=exit_code)

    def last_take_text(self) -> str:
        """What became of the last take."""
        if self.last_take_code is None:
            return "last take: none yet"
        if self.last_take_code == 0:
            return "last take: written"
        return f"last take: failed (exit {self.last_take_code})"

    def last_take_kind(self) -> str:
        """Chip kind for the last take."""
        if self.last_take_code is None:
            return "neutral"
        return "ok" if self.last_take_code == 0 else "warning"

    def recording_text(self) -> str:
        """The recorder's readout, or that it is idle."""
        return self.readout or IDLE_TEXT


class StatusStrip(QWidget):
    """Three chips: cameras live, recorder state, last take outcome."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._status = TileStatus()
        self.cameras = QLabel()
        self.recording = QLabel()
        self.last_take = QLabel()
        row = FlowLayout(self, spacing=LayoutMetrics.SPACING_SM)
        for chip in (self.cameras, self.recording, self.last_take):
            chip.setFont(get_qfont(Sizes.SM, Weights.MEDIUM))
            row.add_widget(chip)
        self.refresh()

    @property
    def status(self) -> TileStatus:
        """What the strip shows now."""
        return self._status

    def set_cameras(self, live: int) -> None:
        """Show how many cameras are live."""
        self._status = replace(self._status, cameras_live=live)
        self.refresh()

    def set_recording(self, phase: Phase, readout: str) -> None:
        """Show the recorder's phase and readout."""
        self._status = replace(self._status, phase=phase, readout=readout)
        self.refresh()

    def set_last_take(self, exit_code: int) -> None:
        """Show how the last take ended."""
        self._status = self._status.with_last_take(exit_code)
        self.refresh()

    def refresh(self) -> None:
        """Texts and chip styles from the model (also the theme-change hook)."""
        status = self._status
        self.cameras.setText(cameras_text(status.cameras_live))
        self.cameras.setStyleSheet(
            styling.chip_style("ok" if status.cameras_live else "neutral")
        )
        self.recording.setText(status.recording_text())
        self.recording.setStyleSheet(styling.chip_style(recording_kind(status.phase)))
        self.last_take.setText(status.last_take_text())
        self.last_take.setStyleSheet(styling.chip_style(status.last_take_kind()))

    restyle = refresh


class HeaderBar(QFrame):
    """Session line on the left, status chips, drawer toggles and layout bar.

    ``toggles`` are the small buttons that open the tile's drawers (the log,
    #9846); they sit between the status chips and the layout bar so that
    opening one is always one click from the top of the tile.
    """

    def __init__(
        self,
        layout_bar: QWidget,
        parent: QWidget | None = None,
        *,
        toggles: Sequence[QWidget] = (),
    ) -> None:
        super().__init__(parent)
        require(layout_bar is not None, "a layout bar is required")
        self.setObjectName(styling.HEADER_OBJECT_NAME)
        self.session = ElidedLabel("no session loaded")
        self.session.setFont(get_qfont(Sizes.MD, Weights.MEDIUM))
        self.session.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        # The label's own policy ignores its text; here it should ask for the room.
        self.session.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred
        )
        self.status = StatusStrip()
        self.layout_bar = layout_bar
        row = FlowLayout(self, spacing=LayoutMetrics.SPACING_LG)
        row.setContentsMargins(
            LayoutMetrics.SPACING_MD,
            LayoutMetrics.SPACING_SM,
            LayoutMetrics.SPACING_MD,
            LayoutMetrics.SPACING_SM,
        )
        row.add_widget(self.session)
        row.add_widget(self.status)
        for toggle in toggles:
            row.add_widget(toggle)
        row.add_widget(layout_bar)
        self.restyle()

    def set_session(self, text: str) -> None:
        """Show ``text``, elided to whatever width the header has."""
        self.session.set_full_text(text)

    def restyle(self) -> None:
        """Re-read the header and chip styles from the theme."""
        self.setStyleSheet(styling.header_style())
        self.status.restyle()
