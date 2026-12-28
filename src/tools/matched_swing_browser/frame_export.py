"""Save one full-resolution source image for a lesson without capturing desktop UI."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

from PyQt6.QtGui import QMovie
from PyQt6.QtWidgets import QFileDialog, QMessageBox, QPushButton, QWidget


def _identity(path: Path) -> bytes:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").digest()


@dataclass(frozen=True)
class _Recording:
    movie: QMovie
    path: Path
    identity: bytes

    def render(self, index: int) -> bytes:
        """Verify the file before and after the existing disposal-aware reader."""
        from src.tools.matched_swing_browser.gif_frames import gif_frame_png

        if _identity(self.path) != self.identity:
            raise ValueError("Recording changed.")
        data = gif_frame_png(self.path, index)
        if _identity(self.path) != self.identity:
            raise ValueError("Recording changed.")
        return data


def _save_new(target: Path, data: bytes) -> None:
    """Publish a complete PNG through an exclusive link in the same directory."""
    if not target.suffix:
        target = target.with_suffix(".png")
    if target.suffix.lower() != ".png":
        raise ValueError("Expected a PNG name.")
    staging: Path | None = None
    try:
        with NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as temp:
            staging = Path(temp.name)
            temp.write(data)
        target.hardlink_to(staging)
    finally:
        if staging is not None:
            staging.unlink(missing_ok=True)


class FrameExport(QPushButton):
    """Keep the image index and file identity together across the native picker."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Save Image…", parent)
        self._recording: _Recording | None = None
        self.setEnabled(False)
        self.setToolTip(
            "Pause and save the source GIF image as a new PNG. Picture labels remain visible."
        )
        self.clicked.connect(self._save)

    def bind(self, movie: QMovie | None) -> None:
        """Only enable export for a visible image with a readable source."""
        self._recording = None
        self.setEnabled(False)
        if movie is None or not movie.fileName() or movie.currentFrameNumber() < 0:
            return
        size = movie.frameRect().size()
        if size.isEmpty() or size.width() * size.height() == 1:
            return
        path = Path(movie.fileName())
        try:
            self._recording = _Recording(movie, path, _identity(path))
        except OSError:
            return
        self.setEnabled(True)

    def _save(self) -> None:
        recording = self._recording
        if recording is None:
            return
        movie = recording.movie
        movie.setPaused(True)
        index = movie.currentFrameNumber()
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "Save a New Swing Image",
            f"swing-image-{index + 1}.png",
            "PNG image (*.png)",
        )
        if not selected:
            return
        if (
            self._recording is not recording
            or movie.currentFrameNumber() != index
            or index < 0
        ):
            QMessageBox.warning(
                self, "Image changed", "Select the intended image again."
            )
            return
        try:
            data = recording.render(index)
            _save_new(Path(selected), data)
        except FileExistsError:
            QMessageBox.warning(
                self, "File exists", "Choose a new name to keep the existing file."
            )
        except (OSError, ValueError, IndexError, ImportError):
            QMessageBox.warning(
                self,
                "Image not saved",
                "Check the source GIF, Pillow installation and destination. Choose a new PNG name on a local drive.",
            )
