"""Optional local C3D filter for the desktop run browser."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event

from PyQt6.QtCore import QThreadPool, QTimer, pyqtSignal
from PyQt6.QtWidgets import QFileDialog, QGridLayout, QLabel, QPushButton, QWidget

from src.shared.python.motion_matching.ledger_schema import LedgerRow
from src.tools.matched_swing_browser.capture_lookup import (
    CaptureLookup,
    LookupCancelled,
    find_capture,
)


def _scan(
    root: Path,
    path: Path,
    rows: tuple[LedgerRow, ...],
    stop: Event,
    replies: SimpleQueue[CaptureLookup | None],
) -> None:
    """Do file I/O away from Qt. A discarded queue cannot update a later search."""
    try:
        replies.put(find_capture(root, path, rows, stop))
    except LookupCancelled:
        return
    except (OSError, ValueError, RuntimeError):
        replies.put(None)


class CaptureFilter(QWidget):
    """Restrict the original ledger snapshot to runs declaring one recording."""

    changed = pyqtSignal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._root = Path()
        self._rows: tuple[LedgerRow, ...] = ()
        self._stop = Event()
        self._replies: SimpleQueue[CaptureLookup | None] = SimpleQueue()
        self._result: CaptureLookup | None = None
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._poll)
        self._find = QPushButton("Find Runs by C3D…", self)
        self._find.setObjectName("findCapture")
        self._find.setToolTip("Check local receipts for this recording. No upload.")
        self._find.clicked.connect(self._choose)
        self._clear = QPushButton("Clear C3D", self)
        self._clear.setObjectName("clearCapture")
        self._clear.clicked.connect(self.reset)
        self._label = QLabel(self)
        self._label.setObjectName("captureSummary")
        self._label.setWordWrap(True)
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._find, 0, 0)
        layout.addWidget(self._clear, 0, 1)
        layout.addWidget(self._label, 1, 0, 1, 2)
        self.reset()

    def set_ledger(self, root: Path, rows: list[LedgerRow]) -> None:
        """Bind a new snapshot and drop any in-flight lookup."""
        self._root = root
        self._rows = tuple(rows)
        self.reset(notify=False)

    def reset(self, *, notify: bool = True) -> None:
        """Forget the search while retaining the other filters."""
        self._stop.set()
        self._timer.stop()
        self._result = None
        self._find.setEnabled(bool(self._rows))
        self._clear.hide()
        self._label.clear()
        self._label.hide()
        if notify:
            self.changed.emit()

    def candidates(self) -> list[LedgerRow]:
        """Return no candidates during a lookup, never the previous matches."""
        if self._timer.isActive():
            return []
        return list(self._rows if self._result is None else self._result.matches)

    def _choose(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self, "Check a Local Recording", "", "C3D (*.c3d *.C3D)"
        )
        if not selected:
            return
        self._stop = Event()
        self._replies = SimpleQueue()
        self._result = None
        self._find.setEnabled(False)
        self._clear.setText("Cancel")
        self._clear.show()
        self._label.setText("Checking the recording and local receipts…")
        self._label.show()
        self._timer.start(40)
        pool = QThreadPool.globalInstance()
        if pool is None:
            self._replies.put(None)
        else:
            pool.start(
                partial(
                    _scan,
                    self._root,
                    Path(selected),
                    self._rows,
                    self._stop,
                    self._replies,
                )
            )
        self.changed.emit()

    def _poll(self) -> None:
        try:
            result = self._replies.get_nowait()
        except Empty:
            return
        self._timer.stop()
        self._result = result
        self._find.setEnabled(True)
        if result is None:
            self._clear.setText("Dismiss")
            self._label.setText("Could not check this recording. C3D filter off.")
        else:
            self._clear.setText("Clear C3D")
            checked = len(result.matches) + result.different
            self._label.setText(
                f"<b>C3D {result.reference}</b> · {checked} of {result.total} comparable<br>"
                f"<b>{len(result.matches)} exact</b> · {result.different} different<br>"
                f"{result.unspecified} missing capture ID · {result.unverified} unverified<br>"
                "Other filters still apply."
            )
        self.changed.emit()
