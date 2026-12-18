"""Theme-manager lifecycle helper for the Cross-Engine Dashboard window."""

from __future__ import annotations

from functools import partial
from typing import Any, Callable


def release_theme_manager(window: Any) -> None:
    """Drop the singleton ThemeManager's reference to a destroyed dashboard.

    ``apply_theme_to_window`` makes the first window it sees the manager's
    ``main_window``; without this, reopening the dashboard after closing it
    raises ``RuntimeError: wrapped C/C++ object ... has been deleted``.

    Design by Contract
    ------------------
    Post: the manager never retains ``window`` as its ``main_window``.
    """
    try:
        from src.shared.python.theme.theme_manager import ThemeManager

        manager = ThemeManager.instance()
    except ImportError:
        return
    if manager.main_window is window:
        manager.main_window = None


def bind_theme_manager(window: Any) -> None:
    """Make ``window`` the singleton ThemeManager's main window when it has none.

    A manager still bound to a Qt object that has since been deleted (another
    window closed without releasing it) would raise ``RuntimeError: wrapped
    C/C++ object ... has been deleted`` from ``ThemeManager.apply_theme``. A live
    ``main_window`` is left alone.

    Design by Contract
    ------------------
    Pre: ``window`` is not ``None`` (``ValueError`` otherwise).
    Post: the manager's ``main_window`` is live, or the manager is unavailable.
    """
    if window is None:
        raise ValueError("window must be provided")
    try:
        from PyQt6 import sip

        from src.shared.python.theme.theme_manager import ThemeManager

        manager = ThemeManager.instance(main_window=window)
    except ImportError:
        return
    current = manager.main_window
    if current is None or sip.isdeleted(current):
        manager.main_window = window


def dashboard_destroyed_slot(window: Any) -> Callable[..., None]:
    """Bind a dashboard window to a Qt-safe destroyed-signal callback."""
    return partial(_release_dashboard_theme_manager, window)


def _release_dashboard_theme_manager(window: Any, *_args: Any) -> None:
    """Ignore Qt's signal payload while releasing the captured window."""
    release_theme_manager(window)
