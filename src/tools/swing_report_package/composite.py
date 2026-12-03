"""Case comparison grid video and phase freeze-frame sheets (#15722, SRP-3).

The ZTCF (drift), ZVCF (control) and total renders of one swing and view are
laid out side by side under banners in their case colours, so a player sees
what each component does at every instant; the freeze-frame sheets put each
case at each key phase, on one combined sheet and one sheet per phase.
Layout, gutters and the font are ``composite_settings.json``; case colours
come from :class:`TipToTailStyle`, the one source the arrows also use.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageFont

from src.shared.python.force_overlay.palette import hex_to_rgba
from src.shared.python.force_overlay.tip_to_tail import TipToTailStyle
from src.tools.native_viewer_export.compositor import _font, draw_label
from src.tools.native_viewer_export.frame_times import frame_at_time, load_frame_times

__all__ = [
    "CASES",
    "COMPOSITE_SETTINGS_PATH",
    "CompositeSettings",
    "case_banner",
    "compose_grid_video",
    "composite_font",
    "load_composite_settings",
    "phase_sheet",
    "write_phase_sheets",
]

COMPOSITE_SETTINGS_PATH = Path(__file__).with_name("composite_settings.json")
CASES = ("ztcf", "zvcf", "total")
_CASE_FIELD = {"ztcf": "drift_hex", "zvcf": "control_hex", "total": "total_hex"}
_INT_KEYS = (
    "banner_height_px",
    "title_px",
    "subtitle_px",
    "grid_columns",
    "tile_width_px",
    "cell_width_px",
    "row_label_width_px",
    "row_label_px",
    "info_text_px",
    "crf",
)
_WHITE = (255, 255, 255)
Image8 = NDArray[np.uint8]


@lru_cache(maxsize=64)
def composite_font(size: int, font_path: str | None = None) -> Any:
    """The typeface at ``size`` px: the TrueType/OpenType file ``font_path``,
    or the default HUD font when it is ``None``."""
    if font_path is None:
        return _font(size)
    return ImageFont.truetype(font_path, size)


@dataclass(frozen=True)
class CompositeSettings:
    """Layout of the grid video and the phase sheets (see the settings file)."""

    case_order: tuple[str, ...]
    cases: Mapping[str, Mapping[str, str]]
    banner_height_px: int
    title_px: int
    subtitle_px: int
    grid_columns: int
    tile_width_px: int
    cell_width_px: int
    row_label_width_px: int
    row_label_px: int
    info_text_px: int
    guide: tuple[str, ...]
    info_background_hex: str
    crf: int
    gutter_px: int = 0
    font_path: str | None = None

    def scaled(self, **sizes: int) -> CompositeSettings:
        """These settings with other sizes (e.g. a preview)."""
        return replace(self, **dict[str, Any](sizes))

    def rgb(self, case: str) -> tuple[int, int, int]:
        """The case colour; ``ValueError`` for an unknown case."""
        if case not in CASES:
            raise ValueError(f"case must be one of {CASES}, got {case!r}")
        return _hex_rgb(getattr(TipToTailStyle(), _CASE_FIELD[case]))

    def background(self) -> tuple[int, int, int]:
        """The info-tile and gutter colour."""
        return _hex_rgb(self.info_background_hex)

    def font(self, size: int) -> Any:
        """The settings typeface at ``size`` px."""
        return composite_font(size, self.font_path)


def _hex_rgb(hex_code: str) -> tuple[int, int, int]:
    r, g, b = (round(255 * c) for c in hex_to_rgba(hex_code)[:3])
    return (r, g, b)


def _checked_font_path(value: Any, settings_path: Path) -> str | None:
    """``value`` resolved against the settings file's folder, and loadable."""
    if value is None:
        return None
    path = Path(str(value))
    if not path.is_absolute():
        path = settings_path.parent / path
    try:
        ImageFont.truetype(str(path), 12)
    except OSError as exc:
        msg = f"composite font_path {value!r} is not a loadable font"
        raise ValueError(msg) from exc
    return str(path)


def load_composite_settings(path: Path | None = None) -> CompositeSettings:
    """The composite settings, checked.

    Raises:
        ValueError: an unknown or untitled case, a size that is not a
            positive integer, a negative ``gutter_px`` or a ``font_path``
            that is not a loadable font.
    """
    path = path or COMPOSITE_SETTINGS_PATH
    doc = json.loads(path.read_text(encoding="utf-8"))
    order = tuple(doc["case_order"])
    for case in order:
        if case not in CASES or not doc["cases"].get(case, {}).get("title"):
            raise ValueError(f"composite case {case!r} is unknown or has no title")
    for key in _INT_KEYS:
        if type(doc.get(key)) is not int or doc[key] <= 0:
            raise ValueError(f"composite {key} must be a positive integer")
    gutter = doc.get("gutter_px", 0)
    if type(gutter) is not int or gutter < 0:
        raise ValueError("composite gutter_px must be a non-negative integer")
    return CompositeSettings(
        order,
        doc["cases"],
        **{k: doc[k] for k in _INT_KEYS},
        guide=tuple(doc.get("guide", ())),
        info_background_hex=doc["info_background_hex"],
        gutter_px=gutter,
        font_path=_checked_font_path(doc.get("font_path"), path),
    )


def _text_rgb(rgb: Sequence[int]) -> tuple[int, int, int]:
    """Black on a light background, white on a dark one."""
    luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    return (0, 0, 0) if luma > 150 else _WHITE


def _text(
    img: Image8,
    text: str,
    xy: tuple[int, int],
    size: int,
    s: CompositeSettings,
    fill: tuple[int, int, int] = _WHITE,
) -> Image8:
    """``draw_label`` in the settings font."""
    return draw_label(img, text, xy, size=size, fill=fill, font=s.font(size))


def case_banner(width: int, case: str, settings: CompositeSettings) -> Image8:
    """A banner ``width`` wide in the case colour with its title and subtitle."""
    rgb = settings.rgb(case)
    img: Image8 = np.full((settings.banner_height_px, width, 3), rgb, np.uint8)
    text = settings.cases[case]
    ink = _text_rgb(rgb)
    pad = max(2, settings.banner_height_px // 12)
    img = _text(img, text["title"], (2 * pad, pad), settings.title_px, settings, ink)
    return _text(
        img,
        text.get("subtitle", ""),
        (2 * pad, pad + int(settings.title_px * 1.2)),
        settings.subtitle_px,
        settings,
        ink,
    )


def _join(tiles: Sequence[Image8], axis: int, s: CompositeSettings) -> Image8:
    """``tiles`` stacked down (``axis`` 0) or across (1), ``gutter_px`` apart
    in the background colour."""
    parts: list[Image8] = []
    for tile in tiles:
        if parts and s.gutter_px:
            shape = list(tile.shape)
            shape[axis] = s.gutter_px
            gap: Image8 = np.empty(tuple(shape), np.uint8)
            gap[:] = s.background()
            parts.append(gap)
        parts.append(tile)
    return np.concatenate(parts, axis=axis)


def _resized(frame: Image8, width: int) -> Image8:
    height = max(1, round(frame.shape[0] * width / frame.shape[1]))
    if frame.shape[:2] == (height, width):
        return frame
    img = Image.fromarray(frame).resize((width, height), Image.Resampling.LANCZOS)
    return np.asarray(img)


def _info_tile(
    shape: tuple[int, int], lines: Sequence[str], s: CompositeSettings
) -> Image8:
    tile: Image8 = np.empty((*shape, 3), np.uint8)
    tile[:] = s.background()
    size, x, y = s.info_text_px, s.banner_height_px // 3, s.banner_height_px // 2
    for line in lines:
        parts = label_lines(line, shape[1] - x, size, s.font_path) if line else ("",)
        for part in parts:
            tile = _text(tile, part, (x, y), size, s)
            y += int(size * 1.3)
        y += size // 2
    return tile


def grid_info_lines(
    time_s: float,
    phases: Sequence[Any],
    base: Sequence[str],
    s: CompositeSettings,
) -> tuple[str, ...]:
    """Info tile text at swing time ``time_s``: ``base``, the swing time and
    the latest phase reached (when phases are known), then the guide."""
    reached = [p for p in phases if p.time_s <= time_s + 1e-9]
    now: tuple[str, ...] = ()
    if phases:
        label = reached[-1].label if reached else phases[0].label
        now = (f"Swing time {time_s:.3f} s", f"Phase: {label}")
    return (*base, *now, *s.guide)


def _grid(
    frames: Mapping[str, Image8], lines: Sequence[str], s: CompositeSettings
) -> Image8:
    tiles = [
        np.vstack(
            [case_banner(s.tile_width_px, c, s), _resized(frames[c], s.tile_width_px)]
        )
        for c in s.case_order
    ]
    while len(tiles) % s.grid_columns:
        tiles.append(_info_tile((tiles[0].shape[0], tiles[0].shape[1]), lines, s))
    rows = [
        _join(tiles[i : i + s.grid_columns], 1, s)
        for i in range(0, len(tiles), s.grid_columns)
    ]
    return _join(rows, 0, s)


def _checked_clips(clips: Mapping[str, Path], s: CompositeSettings) -> list:
    missing = [c for c in s.case_order if c not in clips]
    if missing:
        raise ValueError(f"composite needs a clip per case; missing {missing}")
    times = [load_frame_times(clips[c]) for c in s.case_order]
    if any(t != times[0] for t in times):
        raise ValueError("the case clips have different frame times")
    return times


def compose_grid_video(
    clips: Mapping[str, Path],
    out: Path,
    settings: CompositeSettings | None = None,
    info_lines: Sequence[str] = (),
    writer_factory: Callable[[Path, float], Any] | None = None,
    phases: Sequence[Any] = (),
) -> Path:
    """Write the case grid video of ``clips`` (one per case) to ``out``.

    With ``phases`` the info tile shows each frame's swing time and phase.

    Raises:
        ValueError: a case clip is missing or the clips' frame times differ.
    """
    import imageio.v2 as imageio

    s = settings or load_composite_settings()
    times = _checked_clips(clips, s)[0]
    readers = [imageio.get_reader(str(clips[c])) for c in s.case_order]
    fps = float(readers[0].get_meta_data()["fps"])
    if writer_factory is None:
        from src.tools.native_viewer_export.core import imageio_writer

        def writer_factory(path: Path, rate: float) -> Any:
            return imageio_writer(path, rate, crf=s.crf)

    writer = writer_factory(out, fps)
    try:
        frames: list[Image8]
        for t, *frames in zip(times, *readers, strict=True):
            lines = grid_info_lines(t, phases, info_lines, s)
            writer.append_data(
                _grid(dict(zip(s.case_order, frames, strict=True)), lines, s)
            )
    finally:
        writer.close()
        for reader in readers:
            reader.close()
    return out


def text_width(text: str, size: int, font_path: str | None = None) -> float:
    """Drawn width (px) of ``text`` at font ``size`` (default or ``font_path``)."""
    return float(composite_font(size, font_path).getlength(text))


def label_lines(
    text: str, width_px: int, size: int, font_path: str | None = None
) -> tuple[str, ...]:
    """``text`` wrapped at spaces to fit ``width_px`` less a ``size`` margin.

    A single word wider than the column stays on its own line.
    """
    room = width_px - size
    lines: list[str] = []
    for word in text.split():
        joined = f"{lines[-1]} {word}" if lines else word
        if lines and text_width(joined, size, font_path) <= room:
            lines[-1] = joined
        else:
            lines.append(word)
    return tuple(lines)


def _row_label(height: int, text: str, s: CompositeSettings) -> Image8:
    tile = _info_tile((height, s.row_label_width_px), (), s)
    lines = label_lines(text, s.row_label_width_px, s.row_label_px, s.font_path)
    step = round(1.25 * s.row_label_px)
    top = height // 2 - (len(lines) * step) // 2
    for i, line in enumerate(lines):
        xy = (s.row_label_px // 2, top + i * step)
        tile = _text(tile, line, xy, s.row_label_px, s)
    return tile


def _phase_page(label: str, cells: Sequence[Image8], s: CompositeSettings) -> Image8:
    """One phase's sheet: a title strip over every case under its banner."""
    tiles = [
        np.vstack([case_banner(s.cell_width_px, case, s), cell])
        for case, cell in zip(s.case_order, cells, strict=True)
    ]
    body = _join(tiles, 1, s)
    title = _info_tile((s.banner_height_px, body.shape[1]), (), s)
    top = max(0, (s.banner_height_px - s.title_px) // 2)
    title = _text(title, label, (s.banner_height_px // 3, top), s.title_px, s)
    return np.vstack([title, body])


def _frame_at(clip: Path, index: int) -> Image8:
    """Frame ``index`` of ``clip``."""
    import imageio.v2 as imageio

    with imageio.get_reader(str(clip)) as reader:
        return np.asarray(cast(Any, reader).get_data(index))


def write_phase_sheets(
    phase_frames: Sequence[tuple[Any, Mapping[str, Image8]]],
    out: Path,
    settings: CompositeSettings | None = None,
) -> list[Path]:
    """Lay out ``(phase, {case: frame})`` pairs as the freeze-frame sheets.

    Writes the combined sheet (phases by cases) to ``out``; beside it each
    case's still at each phase as ``<case>_<phase id>.png`` and one sheet per
    phase as ``<out stem>_<phase id><out suffix>`` (the phase title, then
    every case at that instant under its banner). Returns the stills, then
    the per-phase sheets.

    Raises:
        ValueError: a phase lacks a frame for a case in ``case_order``.
    """
    s = settings or load_composite_settings()
    stills: list[Path] = []
    pages: list[Path] = []
    rows = []
    for phase, frames in phase_frames:
        missing = [c for c in s.case_order if c not in frames]
        if missing:
            raise ValueError(f"phase {phase.id!r} has no frame for {missing}")
        cells = []
        for case in s.case_order:
            path = out.with_name(f"{case}_{phase.id}.png")
            Image.fromarray(frames[case]).save(path)
            stills.append(path)
            cells.append(_resized(frames[case], s.cell_width_px))
        label = _row_label(cells[0].shape[0], phase.label, s)
        rows.append(_join([label, *cells], 1, s))
        page = out.with_name(f"{out.stem}_{phase.id}{out.suffix}")
        Image.fromarray(_phase_page(phase.label, cells, s)).save(page)
        pages.append(page)
    corner = _info_tile((s.banner_height_px, s.row_label_width_px), (), s)
    banners = [case_banner(s.cell_width_px, c, s) for c in s.case_order]
    header = _join([corner, *banners], 1, s)
    Image.fromarray(_join([header, *rows], 0, s)).save(out)
    return [*stills, *pages]


def phase_sheet(
    clips: Mapping[str, Path],
    phases: Sequence[Any],
    out: Path,
    settings: CompositeSettings | None = None,
) -> list[Path]:
    """Write the freeze-frame sheets of ``clips`` at ``phases``
    (see :func:`write_phase_sheets` for the outputs and their order).

    Raises:
        ValueError: a case clip is missing, the clips' frame times differ, or
            a phase lies outside the clips.
    """
    s = settings or load_composite_settings()
    times = _checked_clips(clips, s)[0]
    phase_frames = []
    for phase in phases:
        k = frame_at_time(times, phase.time_s)
        phase_frames.append((phase, {c: _frame_at(clips[c], k) for c in s.case_order}))
    return write_phase_sheets(phase_frames, out, s)
