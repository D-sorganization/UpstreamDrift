"""1080p view composition (golfer 65 %, side panel 35 %) and contact sheet."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

VIEW_SIZE = (1920, 1080)
MAIN_WIDTH = 1248
SIDE_WIDTH = VIEW_SIZE[0] - MAIN_WIDTH
MIN_LABEL_PX = 24
BACKGROUND = "#15181d"
FOREGROUND = "#f2f2f2"
_TITLE_PX = 44
_LINE = MIN_LABEL_PX + 12


@dataclass(frozen=True)
class PanelText:
    """Labels every view must carry: title, reference mode and legend."""

    title: str
    mode: str
    legend: tuple[tuple[str, str], ...]
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("title", "mode", "legend"):
            if not getattr(self, name):
                raise ValueError(f"{name} must not be empty")


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)  # type: ignore[operator]


def compose_view(
    main: Image.Image, side: Image.Image | None, text: PanelText
) -> Image.Image:
    """Return the labelled 1920x1080 frame.

    Args:
        main: golfer render, 1248x1080.
        side: side-panel plot, 672 wide and bottom-aligned; may be ``None``.
        text: title, mode, legend and provenance notes.
    """
    if main.size != (MAIN_WIDTH, VIEW_SIZE[1]):
        raise ValueError(f"main must be {MAIN_WIDTH}x{VIEW_SIZE[1]}, got {main.size}")
    canvas = Image.new("RGB", VIEW_SIZE, BACKGROUND)
    canvas.paste(main, (0, 0))
    if side is not None:
        if side.width != SIDE_WIDTH or side.height > VIEW_SIZE[1]:
            raise ValueError(f"side must be {SIDE_WIDTH} wide, got {side.size}")
        canvas.paste(side, (MAIN_WIDTH, VIEW_SIZE[1] - side.height))
    draw = ImageDraw.Draw(canvas)
    label = _font(MIN_LABEL_PX)
    draw.text((32, 24), text.title, font=_font(_TITLE_PX), fill=FOREGROUND)
    draw.text((32, 82), text.mode, font=label, fill=FOREGROUND)
    left = MAIN_WIDTH + 24
    for row, (name, colour) in enumerate(text.legend):
        top = 24 + row * _LINE
        draw.rectangle((left, top + 2, left + 24, top + 26), fill=colour)
        draw.text((left + 38, top), name, font=label, fill=FOREGROUND)
    for row, note in enumerate(reversed(text.notes)):
        top = VIEW_SIZE[1] - 44 - row * _LINE
        draw.text((32, top), note, font=label, fill="#ffd166")
    return canvas


def contact_sheet(
    paths: Sequence[Path], *, columns: int = 4, thumb_width: int = 640
) -> Image.Image:
    """Return a captioned grid of the view PNGs (caption = file stem)."""
    if not paths:
        raise ValueError("paths must not be empty")
    if columns < 1 or thumb_width < 1:
        raise ValueError("columns and thumb_width must be positive")
    height = round(thumb_width * VIEW_SIZE[1] / VIEW_SIZE[0])
    cell = height + _LINE
    rows = -(-len(paths) // columns)
    sheet = Image.new("RGB", (columns * thumb_width, rows * cell), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate(paths):
        row, column = divmod(index, columns)
        origin = (column * thumb_width, row * cell)
        with Image.open(path) as image:
            thumb = image.convert("RGB").resize((thumb_width, height))
        sheet.paste(thumb, origin)
        draw.text(
            (origin[0] + 8, origin[1] + height + 4),
            Path(path).stem,
            font=_font(MIN_LABEL_PX),
            fill=FOREGROUND,
        )
    return sheet
