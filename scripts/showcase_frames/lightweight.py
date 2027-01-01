"""The mark every lightweight render carries, on screen and in its name (#18279)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

LABEL = "LIGHTWEIGHT PREVIEW"
SUFFIX = "_LIGHTWEIGHT_PREVIEW"


def lightweight_path(path: Path) -> Path:
    """``path`` with the suffix in its stem, added once."""
    if path.stem.endswith(SUFFIX):
        return path
    return path.with_name(f"{path.stem}{SUFFIX}{path.suffix}")


def stamp_lightweight(frame: np.ndarray) -> np.ndarray:
    """A copy of an ``(H, W, 3)`` uint8 RGB frame with :data:`LABEL` at the top."""
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("frame must be an (H, W, 3) uint8 array")
    from PIL import Image, ImageDraw, ImageFont

    image = Image.fromarray(frame.copy())
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=max(12, image.width // 32))
    box = draw.textbbox((image.width / 2, 8), LABEL, font=font, anchor="ma")
    draw.rectangle((box[0] - 8, box[1] - 4, box[2] + 8, box[3] + 4), fill=(0, 0, 0))
    draw.text((image.width / 2, 8), LABEL, font=font, fill=(255, 190, 50), anchor="ma")
    return np.asarray(image)
