"""Selection-scoped GIF transport. No Qt runtime import or second playback clock."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PyQt6.QtGui import QMovie


class AnimationPlayback:
    """Control one cached movie on its owner thread. Image indices are zero-based."""

    def __init__(
        self, movie: QMovie | None = None, *, refresh: Callable[[], None] | None = None
    ) -> None:
        self._movie = movie
        self._refresh = refresh

    def release(self) -> None:
        """Invalidate retained handles before the view switches to another movie."""
        self._movie = None
        self._refresh = None

    @property
    def description(self) -> str:
        """Describe the displayed GIF image and speed, independent of chart labels."""
        movie = self._movie
        if movie is None or movie.currentFrameNumber() < 0:
            return "No animation image available"
        count = movie.frameCount()
        if count == 1:
            return "Still image"
        number = movie.currentFrameNumber() + 1
        total = f" of {count}" if count > 0 else ""
        return f"Animation image {number}{total} · Rate {movie.speed()}%"

    def seek(self, index: int) -> bool:
        """Pause on an existing image. Return False on unavailable or failed decode."""
        if type(index) is not int or index < 0:
            raise ValueError("image index must be a nonnegative integer")
        movie = self._movie
        if movie is None or index >= movie.frameCount():
            return False
        # A queued finite-loop restart must not advance a manually selected image.
        if movie.state() == movie.MovieState.NotRunning:
            movie.start()
        if self._movie is not movie:
            return False
        movie.setPaused(True)
        ok = movie.jumpToFrame(index)
        return ok and self._movie is movie and movie.currentFrameNumber() == index

    def _step(self, offset: int) -> bool:
        movie = self._movie
        if movie is None or movie.frameCount() < 2:
            return False
        current = movie.currentFrameNumber()
        target = current + offset
        if not 0 <= target < movie.frameCount():
            movie.setPaused(True)
            return False
        return self.seek(target)

    def previous_image(self) -> bool:
        """Pause and step one image back, without wrapping."""
        return self._step(-1)

    def next_image(self) -> bool:
        """Pause and step one image forward, without wrapping."""
        return self._step(1)

    def seek_key(self, key: str) -> bool:
        """Apply a navigation key name. No application-wide shortcuts are installed."""
        if key == "Left":
            return self.previous_image()
        if key == "Right":
            return self.next_image()
        if key == "Home":
            return self.seek(0)
        if key == "End" and self._movie and self._movie.frameCount() > 0:
            return self.seek(self._movie.frameCount() - 1)
        return False

    def set_rate(self, percent: int) -> bool:
        """Scale the decoder's own delays, preserving its image and pause state."""
        if type(percent) is not int or not 1 <= percent <= 100:
            raise ValueError("rate must be an integer percentage from 1 to 100")
        movie = self._movie
        if movie is None or movie.frameCount() < 2:
            return False
        movie.setSpeed(percent)
        if self._refresh is not None:
            self._refresh()
        return self._movie is movie and movie.speed() == percent
