"""Contracts for the side-by-side force/couple showcase command (#17978).

Render a fitted swing or validate a request without a companion fit.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
import logging
import math
import os
from pathlib import Path
import sys
from zipfile import BadZipFile
from types import MappingProxyType
from typing import Final, NoReturn, TextIO

logger = logging.getLogger(__name__)

EXIT_OK: Final = 0
EXIT_USAGE: Final = 2
EXIT_PATH_ERROR: Final = 3
EXIT_CONTRACT_ERROR: Final = 4

SUPPORTED_INPUT_EXTS: Final = frozenset({".c3d", ".rw3"})
MAX_OUTPUT_FRAMES: Final = 100_000
FPS_BOUNDS: Final = (24, 60)
SWING_SPEED_BOUNDS: Final = (0.4, 0.6)
FLIGHT_SPEED_BOUNDS: Final = (1.25, 2.5)
MIN_CANVAS: Final = (1280, 720)
CODEC: Final = "libx264"
PIX_FMT: Final = "yuv420p"

_HUD_HEIGHT: Final = 64
_GAP: Final = 8
_PLOT_KEYS: Final = (
    "plot_1_grip_force",
    "plot_2_grip_couple",
    "plot_3_grf",
    "plot_4_free_moment",
)
PANEL_KEYS: Final = ("hud_bar", "face_on_3d", "dtl_3d", *_PLOT_KEYS)


class ShowcaseCliError(ValueError):
    """Base class for showcase contract failures; ``code`` tags diagnostics."""

    code: str = "showcase"


class InputPathError(ShowcaseCliError):
    """An input or output path is unusable."""

    code = "path"


class LayoutContractError(ShowcaseCliError):
    """The frame layout breaks containment, parity or overlap rules."""

    code = "layout"


class PacingContractError(ShowcaseCliError):
    """A pacing argument is of the wrong type or out of bounds."""

    code = "pacing"


class FreezeFrameError(ShowcaseCliError):
    """The playback schedule would repeat or rewind a source frame."""

    code = "freeze-frame"


class HudContractError(ShowcaseCliError):
    """A HUD series cannot give a truthful readout."""

    code = "hud"


@dataclass(frozen=True, slots=True)
class Rect:
    """Pixel rectangle with a top-left origin."""

    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class ShowcaseLayout:
    """Canvas, encoder settings and named panels of one showcase frame."""

    width: int
    height: int
    fps: int
    codec: str
    pix_fmt: str
    dark_theme: bool
    callout_banners: tuple[str, ...]
    panels: dict[str, Rect]


@dataclass(frozen=True, slots=True)
class PacingFrame:
    """One output frame mapped to a source time."""

    index: int
    source_time_s: float
    phase: str


@dataclass(frozen=True, slots=True)
class HudFrameState:
    """HUD readouts of one source frame; ``None`` means no live sample."""

    frame: int
    values: Mapping[str, float | None]
    status_label: str


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    return math.isfinite(value)


def _bounded(name: str, value: float, bounds: tuple[float, float]) -> float:
    low, high = bounds
    if not _is_finite(value) or not low <= value <= high:
        raise PacingContractError(f"{name} must be in [{low}, {high}], got {value!r}")
    return value


def _check_fps(fps: int) -> None:
    if not _is_int(fps):
        raise PacingContractError(f"fps must be an int, got {fps!r}")
    _bounded("fps", fps, FPS_BOUNDS)


def validate_cli_paths(input_path: Path, output_path: Path) -> None:
    """Require a readable non-empty swing file and a writable ``.mp4`` target.

    Raises:
        InputPathError: on any unusable path; nothing is created or coerced.
    """
    source, target = Path(input_path), Path(output_path)
    if source.suffix.lower() not in SUPPORTED_INPUT_EXTS:
        raise InputPathError(f"input must be .c3d or .rw3: {source}")
    if target.suffix.lower() != ".mp4":
        raise InputPathError(f"output must be .mp4: {target}")
    if not source.is_file() or not os.access(source, os.R_OK):
        raise InputPathError(f"input is not a readable file: {source}")
    if source.stat().st_size == 0:
        raise InputPathError(f"input is empty: {source}")
    if not target.parent.is_dir() or not os.access(target.parent, os.W_OK):
        raise InputPathError(f"output directory is not writable: {target.parent}")
    if target.is_dir():
        raise InputPathError(f"output path is a directory: {target}")


def build_showcase_layout(
    width: int = 1920, height: int = 1080, fps: int = 30
) -> ShowcaseLayout:
    """Build the HUD bar, two 3D viewports and four stacked plots.

    Postcondition: the result satisfies :func:`validate_layout`.
    """
    for name, value, low in zip(
        ("width", "height"), (width, height), MIN_CANVAS, strict=True
    ):
        if not _is_int(value) or value < low or value % 2:
            raise LayoutContractError(f"{name} must be an even int >= {low}: {value!r}")
    plot_w = width * 608 // 3840 * 2
    view_w = (width - plot_w - 4 * _GAP) // 4 * 2
    top = _HUD_HEIGHT + _GAP
    body_h = height - top - _GAP
    plot_h = (body_h - 3 * _GAP) // 8 * 2
    dtl_x = 2 * _GAP + view_w
    plot_x = dtl_x + view_w + _GAP
    panels = {
        "hud_bar": Rect(0, 0, width, _HUD_HEIGHT),
        "face_on_3d": Rect(_GAP, top, view_w, body_h),
        "dtl_3d": Rect(dtl_x, top, view_w, body_h),
    }
    for row, key in enumerate(_PLOT_KEYS):
        panels[key] = Rect(plot_x, top + row * (plot_h + _GAP), plot_w, plot_h)
    layout = ShowcaseLayout(width, height, fps, CODEC, PIX_FMT, True, (), panels)
    validate_layout(layout)
    return layout


def _overlaps(a: Rect, b: Rect) -> bool:
    ix = min(a.x + a.width, b.x + b.width) - max(a.x, b.x)
    iy = min(a.y + a.height, b.y + b.height) - max(a.y, b.y)
    return ix > 0 and iy > 0


def _check_rect(name: str, rect: Rect, canvas: tuple[int, int]) -> None:
    values = (rect.x, rect.y, rect.width, rect.height)
    if not all(_is_int(v) for v in values):
        raise LayoutContractError(f"{name} has non-int geometry: {rect}")
    if rect.x < 0 or rect.y < 0 or rect.width <= 0 or rect.height <= 0:
        raise LayoutContractError(f"{name} has non-positive geometry: {rect}")
    if rect.x + rect.width > canvas[0] or rect.y + rect.height > canvas[1]:
        raise LayoutContractError(f"{name} leaves the canvas: {rect}")
    if rect.width % 2 or rect.height % 2:
        raise LayoutContractError(f"{name} has odd dimensions: {rect}")


def validate_layout(layout: ShowcaseLayout) -> None:
    """Recompute every layout invariant from the geometry itself."""
    canvas = (layout.width, layout.height)
    if not all(_is_int(v) and v > 0 and v % 2 == 0 for v in canvas):
        raise LayoutContractError(f"canvas must be positive even ints: {canvas}")
    _check_fps(layout.fps)
    if (layout.codec, layout.pix_fmt) != (CODEC, PIX_FMT):
        raise LayoutContractError(f"encoder must be {CODEC}/{PIX_FMT}")
    if layout.dark_theme is not True or layout.callout_banners:
        raise LayoutContractError("theme must be dark with no callout banners")
    if set(layout.panels) != set(PANEL_KEYS):
        raise LayoutContractError(f"panels must be exactly {PANEL_KEYS}")
    for name, rect in layout.panels.items():
        _check_rect(name, rect, canvas)
    for (name_a, a), (name_b, b) in combinations(layout.panels.items(), 2):
        if _overlaps(a, b):
            raise LayoutContractError(f"panels overlap: {name_a}, {name_b}")


def detect_freeze_frames(
    times: Sequence[float], source_indices: Sequence[int] | None = None
) -> None:
    """Reject schedules that stall or rewind.

    Raises:
        FreezeFrameError: for fewer than two frames, non-finite or
            non-increasing timestamps, or non-increasing source indices.
    """
    if len(times) < 2 or not all(_is_finite(t) for t in times):
        raise FreezeFrameError("need at least two finite timestamps")
    if any(later <= earlier for earlier, later in zip(times, times[1:], strict=False)):
        raise FreezeFrameError("timestamps must be strictly increasing")
    if source_indices is None:
        return
    if len(source_indices) != len(times) or not all(map(_is_int, source_indices)):
        raise FreezeFrameError("need one int source index per timestamp")
    pairs = zip(source_indices, source_indices[1:], strict=False)
    if any(later <= earlier for earlier, later in pairs):
        raise FreezeFrameError("source indices must be strictly increasing")


def build_pacing_schedule(
    source_times: Sequence[float],
    impact_frame: int,
    *,
    fps: int = 30,
    swing_speed: float = 0.5,
    flight_speed: float = 1.75,
) -> tuple[PacingFrame, ...]:
    """Time-warp source time: slow swing, then faster ball flight.

    Postcondition: source times are strictly increasing.
    """
    _check_fps(fps)
    _bounded("swing_speed", swing_speed, SWING_SPEED_BOUNDS)
    _bounded("flight_speed", flight_speed, FLIGHT_SPEED_BOUNDS)
    detect_freeze_frames(source_times)
    n_frames = len(source_times)
    if not _is_int(impact_frame) or not 0 <= impact_frame < n_frames:
        raise PacingContractError(f"bad impact_frame: {impact_frame!r} of {n_frames}")
    start, impact, end = source_times[0], source_times[impact_frame], source_times[-1]
    swing_s = (impact - start) / swing_speed
    total_s = swing_s + (end - impact) / flight_speed
    # Relative tolerance keeps the last frame despite rounding.
    last = total_s * fps * (1.0 + 1e-12)
    if not last < MAX_OUTPUT_FRAMES:
        raise PacingContractError(f"schedule exceeds {MAX_OUTPUT_FRAMES} frames")
    frames = []
    for index in range(math.floor(last) + 1):
        tau = index / fps
        if tau <= swing_s:
            frames.append(PacingFrame(index, start + swing_speed * tau, "swing"))
        else:
            source = impact + flight_speed * (tau - swing_s)
            frames.append(PacingFrame(index, source, "ball_flight"))
    # Ensure the nearest video tick actually depicts contact, even at fractional rates.
    contact = min(len(frames) - 1, max(int(impact > start), round(swing_s * fps)))
    frames[contact] = PacingFrame(contact, impact, "swing")
    detect_freeze_frames([frame.source_time_s for frame in frames])
    return tuple(frames)


def _hud_samples(name: str, samples: Sequence[float | None]) -> list[float | None]:
    """Return samples with missing or non-finite entries replaced by ``None``."""
    if not isinstance(samples, Sequence) or isinstance(samples, str | bytes):
        raise HudContractError(f"{name} must be a sequence of numbers")
    for value in samples:
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int | float)
        ):
            raise HudContractError(f"{name} has a non-numeric sample: {value!r}")
    return [value if _is_finite(value) else None for value in samples]


def evaluate_hud_timeline(
    series: Mapping[str, Sequence[float | None]], impact_frame: int
) -> tuple[HudFrameState, ...]:
    """Show live readouts before impact, then hold them marked ``at impact``.

    A held value is the last finite sample at or before ``impact_frame``;
    later samples are never read into the readout.

    Raises:
        HudContractError: for empty or unequal series, non-numeric samples, a
            bad ``impact_frame`` or a metric with nothing finite to hold.
    """
    if not isinstance(series, Mapping) or not series:
        raise HudContractError("series must be a non-empty mapping")
    clean = {name: _hud_samples(name, data) for name, data in series.items()}
    lengths = {len(data) for data in clean.values()}
    if len(lengths) != 1:
        raise HudContractError(f"series lengths differ: {sorted(lengths)}")
    n_frames = lengths.pop()
    if not _is_int(impact_frame) or not 0 <= impact_frame < n_frames:
        raise HudContractError(f"bad impact_frame: {impact_frame!r} of {n_frames}")
    held: dict[str, float | None] = {}
    for name, data in clean.items():
        finite = [value for value in data[: impact_frame + 1] if value is not None]
        if not finite:
            raise HudContractError(f"{name} has no finite sample up to impact")
        held[name] = finite[-1]
    frozen = MappingProxyType(held)
    live = (
        HudFrameState(
            frame,
            MappingProxyType({name: data[frame] for name, data in clean.items()}),
            "live",
        )
        for frame in range(impact_frame)
    )
    after = (
        HudFrameState(frame, frozen, "at impact")
        for frame in range(impact_frame, n_frames)
    )
    return (*live, *after)


class _UsageError(Exception):
    """Raised instead of letting argparse exit the process."""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        """Raise instead of exiting."""
        raise _UsageError(message)


def _build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="showcase-cli",
        description="Render a fitted swing. Without a companion fit, only validate the request.",
    )
    parser.add_argument("input_path", type=Path, help="fitted .c3d or .rw3 swing")
    parser.add_argument("output_path", type=Path, help="target .mp4")
    parser.add_argument(
        "--fit", type=Path, help="fit archive (default INPUT.showcase.npz)"
    )
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--swing-speed", type=float, default=0.5)
    parser.add_argument("--flight-speed", type=float, default=1.75)
    return parser


def _report(stream: TextIO, code: str, message: object) -> None:
    line = " ".join(str(message).split())
    stream.write(f"[showcase-cli][code={code}] {line}\n")


def main(argv: Sequence[str] | None = None, *, err_stream: TextIO | None = None) -> int:
    """Validate a showcase request and return a deterministic exit code."""
    stream = sys.stderr if err_stream is None else err_stream
    try:
        args = _build_parser().parse_args(argv)
    except _UsageError as exc:
        _report(stream, "usage", exc)
        return EXIT_USAGE
    except SystemExit:  # only --help exits once error() is overridden
        return EXIT_OK
    try:
        validate_cli_paths(args.input_path, args.output_path)
        layout = build_showcase_layout(args.width, args.height, args.fps)
        _bounded("swing_speed", args.swing_speed, SWING_SPEED_BOUNDS)
        _bounded("flight_speed", args.flight_speed, FLIGHT_SPEED_BOUNDS)
        fit = args.fit or Path(f"{args.input_path}.showcase.npz")
        if args.fit or fit.exists():
            try:
                import cv2
                from mujoco import FatalError

                from src.shared.python.showcase.side_by_side_video import (
                    render_showcase,
                )
            except AttributeError as exc:  # PyOpenGL, when libEGL is missing
                raise ImportError(f"No OpenGL; check MUJOCO_GL: {exc}") from exc

            try:
                render_showcase(
                    args.input_path,
                    fit,
                    args.output_path,
                    layout,
                    args.swing_speed,
                    args.flight_speed,
                )
            except (cv2.error, FatalError, TypeError, AttributeError) as exc:
                raise RuntimeError(f"{type(exc).__name__}: {exc}") from exc
        else:
            logger.warning("Validated only. Supply --fit to render a video.")
    except InputPathError as exc:
        _report(stream, exc.code, exc)
        return EXIT_PATH_ERROR
    except ShowcaseCliError as exc:
        _report(stream, exc.code, exc)
        return EXIT_CONTRACT_ERROR
    except (
        ImportError,
        ValueError,
        OSError,
        RuntimeError,
        KeyError,
        BadZipFile,
        EOFError,
    ) as exc:
        _report(stream, "render", exc)
        return EXIT_CONTRACT_ERROR
    return EXIT_OK


if __name__ == "__main__":
    if not __package__:  # run as a file: make the repository root importable
        sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    # Run the imported copy: the compositor imports this module by name, so
    # under ``-m`` its contract errors would miss this copy's handlers.
    from src.shared.python.showcase import side_by_side_cli

    sys.exit(side_by_side_cli.main())
