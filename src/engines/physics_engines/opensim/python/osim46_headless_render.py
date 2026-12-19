"""Headless render contract for OpenSim 4.6 (#16346 AC-06).

OpenSim's simbody-visualizer draws into an X window, so the only safe place to
render it is a virtual X server started by the xvfb launcher. Two checks gate
that path:

- :func:`require_osim46_headless_display` admits a ``DISPLAY`` only when the
  launcher flag is set, the value parses as ``[host]:N[.S]``, it carries no host
  (a host-qualified display reaches a real X server over the network) and its
  number is not a desktop session's display.
- :func:`verify_headless_frame` rejects a captured frame that is malformed or one
  flat colour: a window left at its clear colour is a silent render failure,
  not evidence that anything was drawn.

Every bound is a setting in ``src/config/osim46_headless_render.json``. They
have no cited source yet and are marked ``provisional``; each frame receipt
carries that status. The module never imports ``opensim`` and every check
raises explicitly, so it also holds under ``python -O``.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from src.engines.physics_engines.opensim.python.osim46_plugin_contract import (
    OpenSim46ContractError,
)

__all__ = [
    "HEADLESS_RENDER_CONFIG_PATH",
    "HeadlessDisplayReceipt",
    "HeadlessFrameReceipt",
    "HeadlessRenderSettings",
    "OpenSimHeadlessRenderError",
    "XDisplay",
    "load_headless_render_settings",
    "parse_x_display",
    "require_osim46_headless_display",
    "verify_headless_frame",
]

HEADLESS_RENDER_CONFIG_PATH = (
    Path(__file__).resolve().parents[4] / "config" / "osim46_headless_render.json"
)
_SCHEMA = "osim46-headless-render/1"
BOUNDS_STATUSES = ("provisional",)
_DISPLAY_RE = re.compile(r"^(?P<host>[^:\s]*):(?P<number>\d+)(?:\.(?P<screen>\d+))?\Z")
_RGB_CHANNELS = 3
_UINT8_MAX = int(np.iinfo(np.uint8).max)


class OpenSimHeadlessRenderError(OpenSim46ContractError, RuntimeError):
    """Raised when a render would reach a real display or produced no image.

    It is a ``RuntimeError`` as well, so existing render callers that guard the
    xvfb worker with ``except RuntimeError`` keep working.
    """


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _checked_str(key: str, value: object) -> str:
    if not isinstance(value, str) or not value:
        raise OpenSimHeadlessRenderError(f"{key} must be a non-empty string", value)
    return value


def _checked_int(key: str, value: object, low: int, high: int | None = None) -> int:
    if not _is_int(value):
        raise OpenSimHeadlessRenderError(f"{key} must be an int", value)
    number = int(cast(int, value))
    if number < low or (high is not None and number > high):
        raise OpenSimHeadlessRenderError(f"{key} must be in [{low}, {high}]", value)
    return number


def _checked_fraction(key: str, value: object, *, allow_zero: bool = False) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise OpenSimHeadlessRenderError(f"{key} must be a real number", value)
    try:
        number = float(value)
    except OverflowError as exc:
        raise OpenSimHeadlessRenderError(f"{key} overflows a float", value) from exc
    above_low = number >= 0.0 if allow_zero else number > 0.0
    if not math.isfinite(number) or not above_low or number > 1.0:
        interval = "[0, 1]" if allow_zero else "(0, 1]"
        raise OpenSimHeadlessRenderError(
            f"{key} must be finite and in {interval}", value
        )
    return number


def _checked_status(value: object) -> str:
    if value not in BOUNDS_STATUSES:
        raise OpenSimHeadlessRenderError(
            f"bounds_status must be one of {BOUNDS_STATUSES}", value
        )
    return str(value)


def _checked_display_numbers(value: object) -> tuple[int, ...]:
    if not isinstance(value, tuple) or not value:
        raise OpenSimHeadlessRenderError(
            "real_display_numbers must be a non-empty tuple", value
        )
    return tuple(_checked_int("real_display_numbers", item, 0) for item in value)


@dataclass(frozen=True, slots=True)
class HeadlessRenderSettings:
    """Validated bounds of the headless render contract.

    Postconditions: both launcher strings are non-empty, ``real_display_numbers``
    is a non-empty tuple of non-negative ints, the minimum frame size is at
    least 1 px, ``background_tolerance_levels`` lies in ``[0, 254]``,
    ``min_foreground_fraction`` is finite and in ``(0, 1]`` and
    ``bounds_status`` is a known status. A violation raises
    :class:`OpenSimHeadlessRenderError`, whoever builds the instance.
    """

    launcher_flag_env: str
    launcher_flag_value: str
    real_display_numbers: tuple[int, ...]
    min_frame_width_px: int
    min_frame_height_px: int
    background_tolerance_levels: int
    min_foreground_fraction: float
    bounds_status: str

    def __post_init__(self) -> None:
        put = object.__setattr__
        for key in ("launcher_flag_env", "launcher_flag_value"):
            put(self, key, _checked_str(key, getattr(self, key)))
        put(
            self,
            "real_display_numbers",
            _checked_display_numbers(self.real_display_numbers),
        )
        for key in ("min_frame_width_px", "min_frame_height_px"):
            put(self, key, _checked_int(key, getattr(self, key), 1))
        put(
            self,
            "background_tolerance_levels",
            _checked_int(
                "background_tolerance_levels",
                self.background_tolerance_levels,
                0,
                _UINT8_MAX - 1,
            ),
        )
        put(
            self,
            "min_foreground_fraction",
            _checked_fraction("min_foreground_fraction", self.min_foreground_fraction),
        )
        put(self, "bounds_status", _checked_status(self.bounds_status))


@dataclass(frozen=True, slots=True)
class XDisplay:
    """A parsed X11 ``DISPLAY`` value ``[host]:number[.screen]``."""

    host: str
    number: int
    screen: int


@dataclass(frozen=True, slots=True)
class HeadlessDisplayReceipt:
    """The admitted virtual display.

    Postconditions: ``display`` parses as a host-less ``:number[.screen]`` whose
    number and screen equal the non-negative ``number`` and ``screen`` fields.
    """

    display: str
    number: int
    screen: int

    def __post_init__(self) -> None:
        number = _checked_int("number", self.number, 0)
        screen = _checked_int("screen", self.screen, 0)
        parsed = parse_x_display(self.display)
        if parsed.host or (parsed.number, parsed.screen) != (number, screen):
            raise OpenSimHeadlessRenderError(
                "display receipt does not match its DISPLAY", self.display
            )


@dataclass(frozen=True, slots=True)
class HeadlessFrameReceipt:
    """Evidence that a captured frame holds a drawn image.

    Postconditions: ``shape`` is two ints of at least 1 px, ``background_rgb``
    is three 8-bit levels, ``min_foreground_fraction`` is finite and in
    ``(0, 1]``, ``foreground_fraction`` is finite, in ``[0, 1]`` and not below
    it, and ``bounds_status`` is a known status.
    """

    shape: tuple[int, int]
    background_rgb: tuple[int, int, int]
    foreground_fraction: float
    min_foreground_fraction: float
    bounds_status: str

    def __post_init__(self) -> None:
        shape: object = self.shape
        if not isinstance(shape, tuple) or len(shape) != 2:
            raise OpenSimHeadlessRenderError("shape must be (height, width)", shape)
        height, width = (_checked_int("shape", side, 1) for side in shape)
        rgb: object = self.background_rgb
        if not isinstance(rgb, tuple) or len(rgb) != _RGB_CHANNELS:
            raise OpenSimHeadlessRenderError("background_rgb must be (r, g, b)", rgb)
        red, green, blue = (
            _checked_int("background_rgb", level, 0, _UINT8_MAX) for level in rgb
        )
        minimum = _checked_fraction(
            "min_foreground_fraction", self.min_foreground_fraction
        )
        fraction = _checked_fraction(
            "foreground_fraction", self.foreground_fraction, allow_zero=True
        )
        if fraction < minimum:
            raise OpenSimHeadlessRenderError(
                "foreground_fraction is below min_foreground_fraction", fraction
            )
        put = object.__setattr__
        put(self, "shape", (height, width))
        put(self, "background_rgb", (red, green, blue))
        put(self, "foreground_fraction", fraction)
        put(self, "min_foreground_fraction", minimum)
        put(self, "bounds_status", _checked_status(self.bounds_status))


def load_headless_render_settings(
    path: Path = HEADLESS_RENDER_CONFIG_PATH,
) -> HeadlessRenderSettings:
    """Load and validate the headless render settings file.

    Raises:
        OpenSimHeadlessRenderError: on a non-path argument, an unreadable file,
            malformed JSON, a wrong schema or status, a missing key or any
            value outside its documented range (see
            :class:`HeadlessRenderSettings`).
    """
    try:
        raw: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError) as exc:
        raise OpenSimHeadlessRenderError(
            f"cannot read headless render settings {path!r}: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise OpenSimHeadlessRenderError("settings must be a JSON object", type(raw))
    if raw.get("schema_version") != _SCHEMA:
        raise OpenSimHeadlessRenderError(
            f"schema_version must be {_SCHEMA!r}", raw.get("schema_version")
        )
    try:
        numbers = raw["real_display_numbers"]
        if not isinstance(numbers, list):
            raise OpenSimHeadlessRenderError(
                "real_display_numbers must be a non-empty list", numbers
            )
        return HeadlessRenderSettings(
            launcher_flag_env=raw["launcher_flag_env"],
            launcher_flag_value=raw["launcher_flag_value"],
            real_display_numbers=tuple(numbers),
            min_frame_width_px=raw["min_frame_width_px"],
            min_frame_height_px=raw["min_frame_height_px"],
            background_tolerance_levels=raw["background_tolerance_levels"],
            min_foreground_fraction=raw["min_foreground_fraction"],
            bounds_status=raw["bounds_status"],
        )
    except KeyError as exc:
        raise OpenSimHeadlessRenderError(f"missing setting {exc.args[0]}") from exc


def _settings(settings: object) -> HeadlessRenderSettings:
    if settings is None:
        return load_headless_render_settings()
    if not isinstance(settings, HeadlessRenderSettings):
        raise OpenSimHeadlessRenderError(
            "settings must be a HeadlessRenderSettings", type(settings)
        )
    return settings


def parse_x_display(display: str) -> XDisplay:
    """Parse ``[host]:number[.screen]``; a missing screen reads as 0.

    Raises:
        OpenSimHeadlessRenderError: if ``display`` is not a well-formed DISPLAY.
    """
    match = _DISPLAY_RE.match(display) if isinstance(display, str) else None
    if match is None:
        raise OpenSimHeadlessRenderError("malformed X DISPLAY value", display)
    screen = match.group("screen")
    return XDisplay(
        host=match.group("host"),
        number=int(match.group("number")),
        screen=int(screen) if screen is not None else 0,
    )


def require_osim46_headless_display(
    environ: Mapping[str, str] | None = None,
    settings: HeadlessRenderSettings | None = None,
) -> HeadlessDisplayReceipt:
    """Admit the current ``DISPLAY`` only if it is the launcher's virtual X server.

    Args:
        environ: environment to read; the process environment when ``None``.
        settings: bounds; loaded from the config file when ``None``.

    Raises:
        OpenSimHeadlessRenderError: outside the xvfb launcher, on an empty,
            malformed, host-qualified or desktop-session display.
    """
    env = os.environ if environ is None else environ
    cfg = _settings(settings)
    if env.get(cfg.launcher_flag_env) != cfg.launcher_flag_value:
        raise OpenSimHeadlessRenderError("refusing to run outside the xvfb launcher")
    display = env.get("DISPLAY", "")
    if not display:
        raise OpenSimHeadlessRenderError("refusing to use the real display", display)
    parsed = parse_x_display(display)
    if parsed.host or parsed.number in cfg.real_display_numbers:
        raise OpenSimHeadlessRenderError("refusing to use the real display", display)
    return HeadlessDisplayReceipt(
        display=display, number=parsed.number, screen=parsed.screen
    )


def _checked_frame(rgb: object, cfg: HeadlessRenderSettings) -> np.ndarray:
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8:
        raise OpenSimHeadlessRenderError("frame must be a uint8 numpy array", type(rgb))
    if rgb.ndim != 3 or rgb.shape[2] != _RGB_CHANNELS:
        raise OpenSimHeadlessRenderError("frame must have shape (H, W, 3)", rgb.shape)
    if rgb.shape[0] < cfg.min_frame_height_px or rgb.shape[1] < cfg.min_frame_width_px:
        raise OpenSimHeadlessRenderError(
            "frame is smaller than the minimum size", rgb.shape
        )
    return rgb


def _corner_background(rgb: np.ndarray) -> tuple[int, int, int]:
    corners = rgb[[0, 0, -1, -1], [0, -1, 0, -1]]
    counts = Counter(tuple(int(c) for c in corner) for corner in corners)
    colour = counts.most_common(1)[0][0]
    return colour[0], colour[1], colour[2]


def verify_headless_frame(
    rgb: np.ndarray, settings: HeadlessRenderSettings | None = None
) -> HeadlessFrameReceipt:
    """Require a captured frame to hold more than its background colour.

    The background is the most common corner colour. A pixel is foreground when
    any channel differs from it by more than ``background_tolerance_levels``.
    The caller's buffer is only read.

    Raises:
        OpenSimHeadlessRenderError: on a malformed frame or when the foreground
            fraction is below ``min_foreground_fraction``.
    """
    cfg = _settings(settings)
    frame = _checked_frame(rgb, cfg)
    background = _corner_background(frame)
    delta = np.abs(frame.astype(np.int16) - np.asarray(background, dtype=np.int16))
    foreground = np.any(delta > cfg.background_tolerance_levels, axis=2)
    fraction = float(np.count_nonzero(foreground)) / float(foreground.size)
    if fraction < cfg.min_foreground_fraction:
        raise OpenSimHeadlessRenderError(
            f"frame is blank: foreground fraction {fraction:.6g} is below "
            f"{cfg.min_foreground_fraction:.6g}",
            background,
        )
    return HeadlessFrameReceipt(
        shape=(int(frame.shape[0]), int(frame.shape[1])),
        background_rgb=background,
        foreground_fraction=fraction,
        min_foreground_fraction=cfg.min_foreground_fraction,
        bounds_status=cfg.bounds_status,
    )
