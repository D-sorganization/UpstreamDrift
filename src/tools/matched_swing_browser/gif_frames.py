"""Engine-free GIF frame extraction for the Matched Swing Browser (#11987).

Provides frame-exact access to a GIF animation (frame count, per-frame
durations, and a single decoded frame as PNG bytes) so the web client can
implement a browser-accurate Play/Pause/Restart control, mirroring the
desktop ``QMovie``-based playback in ``gui.py``. A browser cannot pause an
``<img>`` GIF, so the API streams individual decoded frames instead.
"""

from __future__ import annotations

import io
from collections import OrderedDict
from pathlib import Path
from threading import Lock

from PIL import Image, ImageSequence

__all__ = [
    "DEFAULT_FRAME_DURATION_MS",
    "GifReplay",
    "gif_frame_info",
    "gif_frame_png",
]

# GIF frames may omit a duration, or record a zero/negative one. Browsers
# play such frames at 100 ms, so the web player uses the same fallback.
DEFAULT_FRAME_DURATION_MS = 100


def _validate_path(path: Path) -> None:
    """Raise the documented contract errors for a GIF path argument.

    Messages name the file only, never its absolute path, because the API
    returns them to clients.
    """
    if not isinstance(path, Path):
        raise TypeError(f"path must be a Path, got {type(path).__name__}")
    if not path.is_file():
        raise FileNotFoundError(f"GIF file not found: {path.name}")


def gif_frame_info(path: Path) -> dict[str, object]:
    """Return frame count, per-frame durations, and size for a GIF.

    Preconditions:
        ``path`` is a ``Path`` to an existing, readable GIF file.

    Postconditions:
        ``frame_count >= 1``; ``len(durations_ms) == frame_count``; every
        entry in ``durations_ms`` is a positive integer (missing or
        non-positive source durations are replaced with
        :data:`DEFAULT_FRAME_DURATION_MS`).

    Raises:
        TypeError: ``path`` is not a ``Path``.
        FileNotFoundError: ``path`` does not exist.
        ValueError: ``path`` is not a readable GIF image.

    Returns:
        A dict with keys ``frame_count``, ``durations_ms``, ``width``, and
        ``height``.
    """
    _validate_path(path)
    try:
        with Image.open(path) as img:
            if img.format != "GIF":
                raise ValueError(f"Not a GIF image: {path.name} (format={img.format})")
            width, height = img.size
            durations_ms: list[int] = []
            for frame in ImageSequence.Iterator(img):
                duration = frame.info.get("duration")
                if not isinstance(duration, (int, float)) or duration <= 0:
                    duration = DEFAULT_FRAME_DURATION_MS
                durations_ms.append(int(duration))
    except OSError as exc:
        raise ValueError(f"Not a readable GIF image: {path.name}") from exc

    if not durations_ms:
        raise ValueError(f"GIF has no frames: {path.name}")

    return {
        "frame_count": len(durations_ms),
        "durations_ms": durations_ms,
        "width": width,
        "height": height,
    }


def gif_frame_png(path: Path, index: int) -> bytes:
    """Return a single GIF frame, converted to RGBA and encoded as PNG.

    Preconditions:
        ``path`` is a ``Path`` to an existing, readable GIF file; ``index``
        is a non-negative integer less than the GIF's frame count.

    Postconditions:
        The returned bytes begin with the PNG signature.

    Raises:
        TypeError: ``path`` is not a ``Path``.
        FileNotFoundError: ``path`` does not exist.
        ValueError: ``path`` is not a readable GIF image.
        IndexError: ``index`` is negative or out of range.

    Returns:
        PNG-encoded bytes of the requested frame.
    """
    _validate_path(path)
    try:
        with Image.open(path) as img:
            return _render_png(img, path, index)
    except OSError as exc:
        raise ValueError(f"Not a readable GIF image: {path.name}") from exc


def _render_png(img: Image.Image, path: Path, index: int) -> bytes:
    """Decode with Pillow disposal handling and the same range checks for all readers."""
    if img.format != "GIF":
        raise ValueError(f"Not a GIF image: {path.name} (format={img.format})")
    frame_count = getattr(img, "n_frames", 1)
    if index < 0 or index >= frame_count:
        raise IndexError(f"Frame index {index} out of range (0..{frame_count - 1})")
    img.seek(index)
    with img.convert("RGBA") as rgba, io.BytesIO() as buffer:
        rgba.save(buffer, format="PNG")
        return buffer.getvalue()


class GifReplay:
    """Reuse one in-memory GIF decoder and a bounded set of its rendered PNGs.

    Each read checks the current source bytes, including on a cache hit. This
    detects even same-size replacements with preserved timestamps. Larger
    sources use the original one-shot reader. No open file is retained.
    """

    def __init__(
        self,
        *,
        max_source_bytes: int = 8 * 1024 * 1024,
        max_pixels: int = 1920 * 1080,
        max_frames: int = 96,
        max_png_bytes: int = 12 * 1024 * 1024,
    ) -> None:
        """Limit retained source size, canvas area, PNG count and total PNG bytes."""
        limits = (max_source_bytes, max_pixels, max_frames, max_png_bytes)
        if any(type(n) is not int or n <= 0 for n in limits):
            raise ValueError("GIF replay limits must be positive integers")
        self._max_source_bytes = max_source_bytes
        self._max_pixels = max_pixels
        self._max_frames = max_frames
        self._max_png_bytes = max_png_bytes
        self._decoder: Image.Image | None = None
        self._source: bytes | None = None
        self._frames: OrderedDict[int, bytes] = OrderedDict()
        self._used = 0
        self._lock = Lock()

    def _reset(self) -> None:
        """Release all state for the previously selected animation under lock."""
        if self._decoder is not None:
            self._decoder.close()
        self._decoder = None
        self._source = None
        self._frames.clear()
        self._used = 0

    def _remember(self, index: int, png: bytes) -> None:
        """Evict least recently used encodings until both budgets are satisfied."""
        if len(png) > self._max_png_bytes:
            return
        while self._frames and (
            len(self._frames) >= self._max_frames
            or self._used + len(png) > self._max_png_bytes
        ):
            _, old = self._frames.popitem(last=False)
            self._used -= len(old)
        self._frames[index] = png
        self._used += len(png)

    def _read(self, path: Path, index: int) -> bytes:
        """Advance only the selected decoder. The caller owns the lock."""
        _validate_path(path)
        if path.stat().st_size > self._max_source_bytes:
            self._reset()
            return gif_frame_png(path, index)
        # Bound the read even if the file grows between stat and open.
        with path.open("rb") as stream:
            source = stream.read(self._max_source_bytes + 1)
        if len(source) > self._max_source_bytes:
            self._reset()
            return gif_frame_png(path, index)
        if source != self._source or self._decoder is None:
            self._reset()
            self._decoder = Image.open(io.BytesIO(source))
            self._source = source
        if index in self._frames:
            self._frames.move_to_end(index)
            return self._frames[index]
        decoder = self._decoder
        png = _render_png(decoder, path, index)
        if decoder.width * decoder.height > self._max_pixels:
            self._reset()
        else:
            self._remember(index, png)
        return png

    def frame_png(self, path: Path, index: int) -> bytes:
        """Return the same PNG as gif_frame_png, safe for concurrent API requests."""
        with self._lock:
            try:
                return self._read(path, index)
            except FileNotFoundError:
                self._reset()
                raise FileNotFoundError(f"GIF file not found: {path.name}") from None
            except OSError as exc:
                self._reset()
                raise ValueError(f"Not a readable GIF image: {path.name}") from exc
            except (ValueError, IndexError, EOFError):
                self._reset()
                raise
