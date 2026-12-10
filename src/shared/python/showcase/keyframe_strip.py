"""Mandatory five-keyframe QC strip emitted alongside every showcase GIF."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from src.shared.python.qc.keyframes import KEYFRAME_ORDER, KeyframeName

SHOWCASE_KEYFRAMES: tuple[KeyframeName, ...] = KEYFRAME_ORDER
_LABELS: dict[KeyframeName, str] = {
    KeyframeName.ADDRESS: "Address",
    KeyframeName.TOP: "Top",
    KeyframeName.MID_DOWNSWING_ISP: "Early Downswing",
    KeyframeName.IMPACT: "Impact",
    KeyframeName.FOLLOW_THROUGH: "Follow-Through",
}
_PAD_PX: int = 4
_LABEL_BAND_PX: int = 18


class KeyframeStripError(RuntimeError):
    """A required keyframe is missing, so no QC strip can be emitted."""


def build_keyframe_strip(frames: Mapping[KeyframeName, Path], out_path: Path) -> Path:
    """Compose the labelled 5-keyframe strip; hard-fail if any keyframe missing."""
    missing = [kf.value for kf in SHOWCASE_KEYFRAMES if kf not in frames]
    extra = [kf.value for kf in frames if kf not in SHOWCASE_KEYFRAMES]
    if missing or extra:
        raise KeyframeStripError(
            f"QC strip needs exactly the five keyframes; missing={missing} extra={extra}"
        )
    for name, path in frames.items():
        if not path.is_file():
            raise KeyframeStripError(f"keyframe {name.value} frame missing: {path}")
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise KeyframeStripError(f"Pillow is required for the QC strip: {exc}") from exc
    images = []
    for name in SHOWCASE_KEYFRAMES:
        with Image.open(frames[name]) as img:
            images.append(img.convert("RGB").copy())
    width = sum(i.width for i in images) + _PAD_PX * (len(images) - 1)
    height = max(i.height for i in images) + _LABEL_BAND_PX
    strip = Image.new("RGB", (width, height), (18, 18, 20))
    draw = ImageDraw.Draw(strip)
    x = 0
    for name, img in zip(SHOWCASE_KEYFRAMES, images, strict=True):
        strip.paste(img, (x, 0))
        draw.text((x + 2, img.height + 3), _LABELS[name], fill=(230, 230, 230))
        x += img.width + _PAD_PX
    out_path.parent.mkdir(parents=True, exist_ok=True)
    strip.save(out_path)
    return out_path
