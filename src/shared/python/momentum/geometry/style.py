"""The one style module: colours, radii and arrow sweeps (#18489, #18491)."""

import zlib

RGB = tuple[float, float, float]


def _hex(code: str) -> RGB:
    red, green, blue = (int(code[i : i + 2], 16) / 255 for i in (0, 2, 4))
    return (red, green, blue)


# Okabe-Ito based; hips and torso differ in lightness so they survive CVD.
GROUP_COLORS: dict[str, RGB] = {
    "legs": _hex("0072B2"),
    "hips": _hex("6A3D9A"),
    "torso": _hex("DDA0DD"),
    "arms": _hex("E66100"),
    "club": _hex("F0C419"),
    # Two-way splits stay far from the gaining/losing green and red.
    "below": _hex("0072B2"),
    "above": _hex("E69F00"),
    "lower": _hex("0072B2"),
    "upper": _hex("E69F00"),
    "whole": _hex("9AA0A6"),
}
# Owner-sketch colours. Gain/loss is then read from arrow sweep only.
SKETCH_COLORS: dict[str, RGB] = GROUP_COLORS | {
    "legs": _hex("2E9E44"),
    "hips": _hex("7BC96F"),
    "torso": _hex("D7302A"),
}
CUSTOM_COLORS: tuple[RGB, ...] = tuple(
    _hex(code) for code in ("4B4ACF", "56B4E9", "CC79A7", "8C6D31")
)
THEMES = {"default": GROUP_COLORS, "sketch": SKETCH_COLORS}
TREND_COLORS: dict[int, RGB] = {
    1: _hex("22C55E"),
    0: _hex("FFFFFF"),
    -1: _hex("EF4444"),
}
SWEEP_DEG = {1: 60.0, 0: 40.0, -1: 20.0}
OUTLINE: RGB = _hex("14161A")
DASH_COLOR: RGB = _hex("CBD5E1")
FORCE_COLOR: RGB = _hex("F8FAFC")
MOMENT_COLOR: RGB = _hex("22D3EE")
MAX_RADIUS_M = 0.50
FADE_FRACTION = 0.03
MIN_VISIBLE_RADIUS_M = 0.12
MODE_TITLES = {
    "group_com": "Spin of each body part",
    "system_com": "Share of whole-body spin",
}
WHOLE_CAPTION = "combined, direction included"


def group_color(name: str, theme: str = "default") -> RGB:
    """Stable colour of a group; user-defined names map onto a spare palette."""
    colors = THEMES[theme]
    if name in colors:
        return colors[name]
    return CUSTOM_COLORS[zlib.crc32(name.encode()) % len(CUSTOM_COLORS)]


def blend(start: RGB, end: RGB, weight: float) -> RGB:
    """Linear mix with ``weight`` clipped to [0, 1]."""
    w = min(max(weight, 0.0), 1.0)
    red, green, blue = (a + (b - a) * w for a, b in zip(start, end, strict=True))
    return (red, green, blue)


def shade(color: RGB, fraction: float) -> RGB:
    """Pale at zero magnitude, saturated at the swing-wide maximum."""
    return blend((1.0, 1.0, 1.0), color, 0.35 + 0.65 * fraction)


def ring_radius(magnitude: float, h_ref: float) -> float:
    """Strictly proportional torus radius in metres."""
    if h_ref <= 0 or magnitude < 0:
        raise ValueError("h_ref must be positive and magnitude non-negative")
    return MAX_RADIUS_M * magnitude / h_ref


def tube_radius(radius: float) -> float:
    return max(0.16 * radius, 0.012)
