"""Every colour and stylesheet string the Capture Rig tile uses (#9816).

No other module in the package names a colour. They ask this one, which
reads the active palette (:func:`get_current_colors`) and the fleet's
read-only :class:`Styles` constants and composes the strings; spacing comes
from :class:`LayoutMetrics`. Signal colours (recording red, warning amber,
success green) are not palette tokens, so they are taken from the ``Styles``
status constants rather than written here. :func:`connect_theme_changed`
lets a widget restyle itself when the operator switches theme, and
:func:`apply_theme` puts the generated stylesheet on a root widget (the
standalone window and the launcher's embedded widget alike).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from PyQt6.QtGui import QColor
from PyQt6.QtCore import QObject, Qt
from PyQt6.QtWidgets import QWidget

from src.shared.python.core.contracts import require
from src.shared.python.theme.color_derivation import is_dark_bg
from src.shared.python.theme.layout_metrics import LayoutMetrics
from src.shared.python.theme.palette import get_current_colors
from src.shared.python.theme.style_constants import Styles
from src.shared.python.theme.theme_manager import ThemeManager

Palette = Mapping[str, str]


def reference_marker_colors() -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """BGR marker and contrasting outline from the current application palette."""
    palette = get_current_colors()
    foreground = palette["accent"]
    outline = contrast_text(foreground, palette)
    front, back = QColor(foreground), QColor(outline)
    return (
        (front.blue(), front.green(), front.red()),
        (back.blue(), back.green(), back.red()),
    )


def help_document_style() -> str:
    """Keep rich-text help links readable against the active window theme."""
    return f"a {{ color: {get_current_colors()['text']}; text-decoration: underline; }}"


_HEX = re.compile(r"#[0-9a-fA-F]{6}\b")
CHIP_KINDS: tuple[str, ...] = ("neutral", "ok", "warning", "record")
STEP_KINDS: tuple[str, ...] = ("done", "current", "ready", "blocked", "skipped")
HEADER_OBJECT_NAME = "captureRigHeader"
MIN_TEXT_CONTRAST = 4.5  # WCAG AA for body text
_MIX_STEPS = 20
_ARROW_WIDTH = 20


def color_of(style: str) -> str:
    """The first ``#rrggbb`` in a ``Styles`` constant, lower-cased.

    Precondition: ``style`` names a colour (``ValueError`` otherwise).
    """
    match = _HEX.search(style)
    require(match is not None, "style must name a colour", style)
    assert match is not None
    return match.group(0).lower()


@dataclass(frozen=True)
class SignalColors:
    """State colours that must read the same in every theme."""

    record: str
    warning: str
    ok: str
    idle: str


def signal_colors(colors: Palette | None = None) -> SignalColors:
    """Recording / warning / success from ``Styles``; idle from the palette."""
    palette = colors if colors is not None else get_current_colors()
    return SignalColors(
        record=color_of(Styles.STATUS_ERROR),
        warning=color_of(Styles.STATUS_WARNING),
        ok=color_of(Styles.STATUS_SUCCESS),
        idle=palette["text_secondary"],
    )


def contrast_text(background: str, colors: Palette) -> str:
    """The palette's text or background colour, whichever reads on ``background``.

    Postcondition: the result is one of ``colors["text"]`` / ``colors["bg"]``.
    """
    same_side = is_dark_bg(background) == is_dark_bg(colors["bg"])
    return colors["text"] if same_side else colors["bg"]


def _luminance(color: str) -> float:
    """WCAG relative luminance of a ``#rrggbb`` colour, from 0 to 1."""
    channels = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    red, green, blue = (
        c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels
    )
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def contrast_ratio(first: str, second: str) -> float:
    """WCAG contrast of two ``#rrggbb`` colours, from 1 (same) to 21."""
    light, dark = sorted((_luminance(first), _luminance(second)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


def _mix(color: str, target: str, share: float) -> str:
    """``color`` moved ``share`` (0 to 1) of the way towards ``target``."""
    pairs = ((int(color[i : i + 2], 16), int(target[i : i + 2], 16)) for i in (1, 3, 5))
    return "#" + "".join(f"{round(a + (b - a) * share):02x}" for a, b in pairs)


def readable(color: str, background: str, colors: Palette) -> str:
    """``color`` as text on ``background``, shifted only as far as it must be.

    A signal colour chosen for a dark theme can vanish on a light one, so it
    moves towards the palette's text colour until it reaches
    :data:`MIN_TEXT_CONTRAST`. Postcondition: a colour that already reads is
    returned unchanged; the worst case is the palette's own text colour.
    """
    for step in range(_MIX_STEPS):
        shade = _mix(color, colors["text"], step / _MIX_STEPS)
        if contrast_ratio(shade, background) >= MIN_TEXT_CONTRAST:
            return shade
    return colors["text"]


# -- stylesheet strings --------------------------------------------------------------
def tile_style(colors: Palette | None = None) -> str:
    """Preview tile: a recessed panel that shows the frame's letterbox."""
    c = colors if colors is not None else get_current_colors()
    return (
        f"background: {c['bg']}; color: {c['text_secondary']}; "
        f"border: 1px solid {c['border']};"
    )


def header_style(colors: Palette | None = None) -> str:
    """The toolbar-like header frame (session line, status strip, layouts)."""
    c = colors if colors is not None else get_current_colors()
    return (
        f"QFrame#{HEADER_OBJECT_NAME} {{ background: {c['title_bg']}; "
        f"border: 1px solid {c['title_border']}; "
        f"border-radius: {LayoutMetrics.RADIUS_SM}px; }} "
        f"QFrame#{HEADER_OBJECT_NAME} QLabel {{ background: transparent; "
        f"border: none; color: {c['text']}; }}"
    )


def section_label_style(colors: Palette | None = None) -> str:
    """Muted caption above / beside a group of buttons."""
    c = colors if colors is not None else get_current_colors()
    return f"color: {c['label']}; background: transparent; border: none;"


def chip_style(kind: str, colors: Palette | None = None) -> str:
    """A small rounded status chip. Precondition: ``kind`` in :data:`CHIP_KINDS`."""
    require(kind in CHIP_KINDS, "unknown chip kind", kind)
    c = colors if colors is not None else get_current_colors()
    signals = signal_colors(c)
    foreground = {
        "neutral": c["text_secondary"],
        "ok": signals.ok,
        "warning": signals.warning,
        "record": signals.record,
    }[kind]
    if kind != "neutral":
        foreground = readable(foreground, c["group_bg"], c)
    weight = "bold" if kind == "record" else "normal"
    return (
        f"QLabel {{ color: {foreground}; background: {c['group_bg']}; "
        f"border: 1px solid {foreground}; "
        f"border-radius: {LayoutMetrics.RADIUS_SM}px; "
        f"padding: 1px {LayoutMetrics.SPACING_SM}px; font-weight: {weight}; }}"
    )


def step_row_style(kind: str, colors: Palette | None = None) -> str:
    """One step rail row. Precondition: ``kind`` in :data:`STEP_KINDS`.

    Postcondition: the current step is the only bold row, so the eye lands
    on where the operator is.
    """
    require(kind in STEP_KINDS, "unknown step kind", kind)
    c = colors if colors is not None else get_current_colors()
    foreground = {
        "done": readable(signal_colors(c).ok, c["bg"], c),
        "current": c["accent"],
        "ready": c["text"],
        "blocked": c["text_secondary"],
        "skipped": c["label"],
    }[kind]
    weight = "bold" if kind == "current" else "normal"
    return (
        f"QLabel {{ color: {foreground}; background: transparent; "
        f"border: none; font-weight: {weight}; }}"
    )


def rail_action_style(primary: bool) -> str:
    """The rail's one big next action, or one of its lesser siblings."""
    return Styles.BTN_PRIMARY if primary else Styles.BTN_SECONDARY


def readout_style(recording: bool, countdown: bool) -> str:
    """The transport strip's REC readout: red while recording, amber counting down."""
    if recording:
        return Styles.STATUS_ERROR_BOLD
    return Styles.STATUS_WARNING if countdown else Styles.COLOR_RESET


def record_button_style(recording: bool) -> str:
    """The transport button: Stop while recording, Record otherwise."""
    return Styles.BTN_STOP if recording else Styles.BTN_RUN


# -- theme plumbing ------------------------------------------------------------------
def theme_manager() -> ThemeManager:
    """The application's one theme manager."""
    return ThemeManager.instance()


def apply_theme(root: QWidget) -> None:
    """Put the generated stylesheet on ``root`` and keep it updated on theme change."""
    require(root is not None, "root widget is required")
    theme_manager().apply_theme_to_window(root)
    # Direct children only: a themed widget inside this window has its own.
    direct = Qt.FindChildOption.FindDirectChildrenOnly
    styler = root.findChild(_ArrowStyler, options=direct) or _ArrowStyler(root)
    styler.apply()


class _ArrowStyler(QObject):
    """Adds the control arrows after every sheet the theme puts on its parent.

    A child of the window, so Qt drops its theme connection with the window.
    """

    def __init__(self, root: QWidget) -> None:
        super().__init__(root)
        self._root = root
        connect_theme_changed(self.apply)

    def apply(self, *_theme: object) -> None:
        """Append the arrows once to whatever sheet the window has now."""
        sheet, arrows = self._root.styleSheet(), control_arrows_style()
        if arrows not in sheet:
            self._root.setStyleSheet(sheet + arrows)


def control_arrows_style() -> str:
    """Arrows for drop-downs and number boxes.

    The shared theme styles these controls but supplies no arrow picture, so
    Qt draws nothing on a drop-down and stray lines on a number box. The
    arrows are triangles made of borders, so they need no image and follow
    the palette.
    """
    c = get_current_colors()
    side = "border-left: 4px solid {0}; border-right: 4px solid {0};"
    sides = side.format(c["input_bg"])
    down = f"width: 0; height: 0; {sides} border-top: 5px solid {c['text']};"
    up = f"width: 0; height: 0; {sides} border-bottom: 5px solid {c['text']};"
    button = (
        f"subcontrol-origin: border; width: {_ARROW_WIDTH}px; "
        f"border: none; background-color: {c['input_bg']}; margin: 1px;"
    )
    spin = "QAbstractSpinBox"
    return (
        f"\nQComboBox::down-arrow {{ {down} }}"
        f" {spin}::up-button {{ {button} subcontrol-position: top right; }}"
        f" {spin}::down-button {{ {button} subcontrol-position: bottom right; }}"
        f" {spin}::up-arrow {{ {up} }} {spin}::down-arrow {{ {down} }}"
    )


def connect_theme_changed(slot: Callable[[str], None] | Callable[[], None]) -> None:
    """Call ``slot`` whenever the operator switches theme."""
    theme_manager().themeChanged.connect(slot)


def compact_tabs_style() -> str:
    """Keep short inspector tabs visible when the preview owns most of the width."""
    return (
        "QTabBar::tab { min-width: 0px; "
        f"padding: {LayoutMetrics.SPACING_SM}px {LayoutMetrics.SPACING_MD}px; }}"
    )
