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
_FOOTER_PX = 20
_FOOTER_LINE = _FOOTER_PX + 4
_NOTE = "#ffd166"
_STAMP_PX = 32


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


def _title_font(title: str, width: int) -> ImageFont.FreeTypeFont:
    """Largest title font, down to the label size, no wider than ``width``."""
    size = _TITLE_PX
    while size > MIN_LABEL_PX and _font(size).getlength(title) > width:
        size -= 1
    return _font(size)


def _wrap(notes: Sequence[str], font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    """Notes run together, broken at spaces into lines no wider than ``width``."""
    lines: list[str] = []
    for word in "  |  ".join(notes).split(" "):
        longer = f"{lines[-1]} {word}" if lines else word
        if lines and font.getlength(longer) <= width:
            lines[-1] = longer
        else:
            lines.append(word)
    return lines


def _draw_footer(
    draw: ImageDraw.ImageDraw, notes: Sequence[str], height: int, size: int
) -> None:
    font = _font(size)
    lines = _wrap(notes, font, VIEW_SIZE[0] - 48)
    if len(lines) * (size + 4) + 4 > height:
        raise ValueError(f"notes need {len(lines)} lines, footer is {height} px")
    for row, line in enumerate(lines):
        top = VIEW_SIZE[1] - height + 4 + row * (size + 4)
        draw.text((24, top), line, font=font, fill=_NOTE)


def _draw_side_notes(
    draw: ImageDraw.ImageDraw, notes: Sequence[str], left: int, top: int
) -> None:
    font = _font(_FOOTER_PX)
    for row, line in enumerate(_wrap(notes, font, VIEW_SIZE[0] - left - 16)):
        draw.text((left, top + row * _FOOTER_LINE), line, font=font, fill=_NOTE)


def compose_view(
    main: Image.Image,
    side: Image.Image | None,
    text: PanelText,
    *,
    footer_px: int = 0,
    side_notes: bool = False,
    label_px: int = MIN_LABEL_PX,
    note_px: int = _FOOTER_PX,
    legend_top: int = 24,
) -> Image.Image:
    """Return the labelled 1920x1080 frame.

    Args:
        main: golfer render, 1248x1080; with a footer, any width and
            ``1080 - footer_px`` high.
        side: side-panel plot, filling the width beside ``main`` and
            bottom-aligned above the footer; may be ``None``.
        text: title, mode, legend and provenance notes.
        footer_px: height of a full-width notes band; 0 writes the notes
            over the bottom-left of ``main``.
        side_notes: write the notes under the legend, leaving ``main`` clear.
    """
    body = VIEW_SIZE[1] - footer_px
    width = main.width if footer_px else MAIN_WIDTH
    if main.size != (width, body):
        raise ValueError(f"main must be {width}x{body}, got {main.size}")
    canvas = Image.new("RGB", VIEW_SIZE, BACKGROUND)
    canvas.paste(main, (0, 0))
    if side is not None:
        if side.width != VIEW_SIZE[0] - width or side.height > body:
            raise ValueError(
                f"side must be {VIEW_SIZE[0] - width} wide, got {side.size}"
            )
        canvas.paste(side, (width, body - side.height))
    draw = ImageDraw.Draw(canvas)
    label = _font(label_px)
    line = label_px + 12
    draw.text(
        (32, 24), text.title, font=_title_font(text.title, width - 48), fill=FOREGROUND
    )
    draw.text((32, 82), text.mode, font=label, fill=FOREGROUND)
    left = width + 24
    first = legend_top + (_STAMP_PX if side_notes else 0)
    for row, (name, colour) in enumerate(text.legend):
        top = first + row * line
        draw.rectangle((left, top + 2, left + 24, top + label_px + 2), fill=colour)
        draw.text((left + 38, top), name, font=label, fill=FOREGROUND)
    if footer_px:
        _draw_footer(draw, text.notes, footer_px, note_px)
        return canvas
    if side_notes:
        _draw_side_notes(draw, text.notes, left, first + len(text.legend) * _LINE + 8)
        return canvas
    for row, note in enumerate(reversed(text.notes)):
        top = VIEW_SIZE[1] - 44 - row * _LINE
        draw.text((32, top), note, font=label, fill=_NOTE)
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
    head = max(40, (rows * cell) // 30)  # blank band: stamps land here
    sheet = Image.new("RGB", (columns * thumb_width, head + rows * cell), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate(paths):
        row, column = divmod(index, columns)
        origin = (column * thumb_width, head + row * cell)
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
