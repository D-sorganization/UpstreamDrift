"""Live camera pictures for Simple mode's steps (#16848).

:class:`LivePicture` draws one camera, fitted to whatever room it is given;
:class:`LiveGrid` holds one per planned camera. Both only read the shared
:class:`~.preview.PreviewPanel`: nothing here opens, binds or stops a camera.

A picture is drawn only while its camera is live, or while the recorder that
holds the cameras is handing over snapshots. Anything else says so in words,
because a frozen picture that looks live is worse than none.
"""

from __future__ import annotations

from typing import Any, Protocol

from PyQt6.QtCore import QSize, Qt, QTimer
from PyQt6.QtGui import QHideEvent, QResizeEvent, QShowEvent
from PyQt6.QtWidgets import QGridLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from src.shared.python.core.contracts import require
from src.shared.python.theme.layout_metrics import LayoutMetrics

from . import styling
from .layout_model import SourceRef
from .multiview import bgr_to_pixmap
from .preview import CameraState

__all__ = ["NO_PICTURE", "LiveGrid", "LivePicture", "PictureSource"]

NO_PICTURE = "No live picture"
REFRESH_MS = 100  # the lab rig's live view runs at 12 fps
MAX_COLUMNS = 3
MIN_PICTURE = QSize(160, 90)


class PictureSource(Protocol):
    """What a picture reads from the preview."""

    @property
    def watching(self) -> bool:
        """Whether the frames are the recorder's snapshots."""

    def camera_states(self) -> dict[str, CameraState]:
        """The state of every planned camera."""

    def frame_for(self, source: SourceRef) -> Any:
        """The latest BGR frame of ``source``, or ``None``."""


class LivePicture(QLabel):
    """One camera's live picture, fitted inside the label without stretching.

    Invariant: the refresh timer runs only while the label is on screen, so a
    step the operator is not looking at costs nothing.
    """

    def __init__(self, preview: PictureSource, view: str) -> None:
        super().__init__(NO_PICTURE)
        require(bool(view), "a picture needs a camera view")
        self.view = view
        self._preview = preview
        self._source = SourceRef(kind="live", view=view)
        # The frame itself, not its id: a freed frame's id can be reused.
        self._drawn: tuple[Any, QSize] | None = None
        self.setAccessibleName(f"Live picture of {view}")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(MIN_PICTURE)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setStyleSheet(styling.tile_style())
        styling.connect_theme_changed(self.restyle)
        self._timer = QTimer(self)
        self._timer.setInterval(REFRESH_MS)
        self._timer.timeout.connect(self.refresh)

    @property
    def running(self) -> bool:
        """Whether the picture is refreshing itself."""
        return self._timer.isActive()

    def refresh(self) -> None:
        """Draw the newest frame, or say there is none to trust."""
        state = self._preview.camera_states().get(self.view)
        usable = self._preview.watching or state is CameraState.LIVE
        frame = self._preview.frame_for(self._source) if usable else None
        if frame is None:
            self._drawn = None
            self.setText(NO_PICTURE)
            return
        room = self.contentsRect().size()
        if self._drawn and self._drawn[0] is frame and self._drawn[1] == room:
            return
        self._drawn = (frame, room)
        self.setPixmap(
            bgr_to_pixmap(frame).scaled(
                room,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def pin(self, size: QSize) -> None:
        """Hold the picture at ``size``, for a row that has other controls.

        The policy changes too: a layout reads an ignored size as no room at
        all, and would lay the row's other controls over the picture.
        """
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setFixedSize(size)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt override
        """The size the picture is held to, never the size of its pixmap."""
        return self.minimumSize()

    def restyle(self, *_theme: object) -> None:
        """Re-apply the tile style after a theme change."""
        self.setStyleSheet(styling.tile_style())

    def showEvent(self, a0: QShowEvent | None) -> None:  # noqa: N802 - Qt override
        """Start refreshing."""
        super().showEvent(a0)
        self.refresh()
        self._timer.start()

    def hideEvent(self, a0: QHideEvent | None) -> None:  # noqa: N802 - Qt override
        """Stop refreshing."""
        self._timer.stop()
        super().hideEvent(a0)

    def resizeEvent(self, a0: QResizeEvent | None) -> None:  # noqa: N802 - Qt override
        """Refit the picture to the new size."""
        super().resizeEvent(a0)
        self.refresh()


class LiveGrid(QWidget):
    """One picture per planned camera, each over its caption, sharing the room.

    :meth:`sync` rebuilds the cells only when the set of cameras changed.
    """

    def __init__(self, preview: PictureSource) -> None:
        super().__init__()
        self._preview = preview
        self._captions: dict[str, QLabel] = {}
        self._cells: list[QWidget] = []
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(LayoutMetrics.SPACING_SM)

    def views(self) -> tuple[str, ...]:
        """The cameras shown, in plan order."""
        return tuple(self._captions)

    def caption(self, view: str) -> QLabel:
        """The label under ``view``'s picture (``KeyError`` for another view)."""
        return self._captions[view]

    def sync(self) -> None:
        """Show exactly the cameras the preview plans now."""
        views = tuple(self._preview.camera_states())
        if views == self.views():
            return
        for cell in self._cells:
            self._grid.removeWidget(cell)
            cell.hide()
            cell.deleteLater()
        self._cells, self._captions = [], {}
        for index, view in enumerate(views):
            cell = QWidget()
            column = QVBoxLayout(cell)
            column.setContentsMargins(0, 0, 0, 0)
            caption = QLabel(view)
            caption.setTextFormat(Qt.TextFormat.PlainText)
            column.addWidget(LivePicture(self._preview, view), 1)
            column.addWidget(caption, 0, Qt.AlignmentFlag.AlignLeft)
            self._captions[view] = caption
            self._cells.append(cell)
            self._grid.addWidget(cell, index // MAX_COLUMNS, index % MAX_COLUMNS)
        for column_index in range(MAX_COLUMNS):
            used = column_index < len(views)
            self._grid.setColumnStretch(column_index, 1 if used else 0)
