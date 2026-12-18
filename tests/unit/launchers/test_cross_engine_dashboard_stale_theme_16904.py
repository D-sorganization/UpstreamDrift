"""Dashboard construction survives a theme manager bound to a deleted window (#16904).

``ThemeManager`` is a process-wide singleton whose first window becomes its
``main_window``. Any other window that binds itself and is later deleted without
releasing the manager (a test, an embedded viewer) leaves a dangling reference,
and the next dashboard then failed in ``ThemeManager.apply_theme`` with
``RuntimeError: wrapped C/C++ object ... has been deleted`` (main CI Standard,
``unit-test-gate``). The dashboard must heal that stale binding itself.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6.QtWidgets")

from PyQt6 import QtWidgets, sip  # noqa: E402

from src.launchers import cross_engine_dashboard as dashboard  # noqa: E402
from src.launchers.cross_engine_dashboard_theme import (  # noqa: E402
    bind_theme_manager,
)
from src.shared.python.theme.theme_manager import ThemeManager  # noqa: E402

_KEEP_ALIVE: list[object] = []

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


@pytest.fixture
def qt_app() -> Iterator[None]:
    app: object = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    _KEEP_ALIVE.append(app)
    ThemeManager.reset_instance()
    yield
    ThemeManager.reset_instance()


def _manager_bound_to_deleted_widget() -> ThemeManager:
    """A singleton whose ``main_window`` is a Qt object that no longer exists."""
    victim = QtWidgets.QWidget()
    manager = ThemeManager.instance(main_window=victim)
    sip.delete(victim)
    assert sip.isdeleted(victim)
    return manager


def test_dashboard_builds_after_the_bound_main_window_was_deleted(qt_app: None) -> None:
    manager = _manager_bound_to_deleted_widget()
    win = dashboard._create_dashboard_window_class()(shape_per_engine=False)
    try:
        assert manager.main_window is win
        assert not sip.isdeleted(manager.main_window)
    finally:
        win.deleteLater()


def test_bind_theme_manager_replaces_only_a_deleted_main_window(qt_app: None) -> None:
    live = QtWidgets.QWidget()
    manager = ThemeManager.instance(main_window=live)
    other = QtWidgets.QWidget()
    try:
        bind_theme_manager(other)
        assert manager.main_window is live
    finally:
        sip.delete(other)
        sip.delete(live)


def test_bind_theme_manager_binds_an_unbound_manager(qt_app: None) -> None:
    manager = ThemeManager.instance()
    assert manager.main_window is None
    window = QtWidgets.QWidget()
    try:
        bind_theme_manager(window)
        assert manager.main_window is window
    finally:
        sip.delete(window)


def test_bind_theme_manager_rejects_a_missing_window(qt_app: None) -> None:
    with pytest.raises(ValueError, match="window"):
        bind_theme_manager(None)
