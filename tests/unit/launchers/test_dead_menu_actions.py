"""Settings-opening menu actions must not raise (issue #12992).

``SettingsWidget`` read ``launcher.layout_manager.view_mode`` (a name that
does not exist), so File > Preferences, Tools > Environment Manager,
Tools > Diagnostics and Window > Open MCP Servers Settings were all dead.
"""

from __future__ import annotations

import contextlib
import gc
import sys
from typing import Any

import pytest

pytest.importorskip("PyQt6")

from src.launchers import upstream_drift_launcher  # noqa: E402
from src.launchers.launcher_constants import ViewMode  # noqa: E402


@pytest.fixture
def qapp_or_skip():
    """Return a QApplication, creating one if the suite has not already."""
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


_DEAD_ACTIONS = (
    "Preferences...",
    "Environment Manager...",
    "Diagnostics...",
    "Open MCP Servers Settings",
)


def _walk(menu, out):
    for action in menu.actions():
        submenu = action.menu()
        if submenu is not None:
            _walk(submenu, out)
        else:
            out.append(action)
    return out


def _teardown_launcher(
    app: Any,
    win: Any,
    existing_top_level: set[Any],
) -> None:
    """Close *win*, remove its app event filter, and flush deferred deletes."""
    from PyQt6.QtCore import QCoreApplication, QEvent

    resize_filter = getattr(win, "_resize_filter", None)
    if resize_filter is not None:
        with contextlib.suppress(RuntimeError):
            app.removeEventFilter(resize_filter)

    theme_mgr = getattr(win, "theme_manager", None)
    shared_tm = (
        getattr(theme_mgr, "_theme_manager", None) if theme_mgr is not None else None
    )
    if (
        theme_mgr is not None
        and shared_tm is not None
        and hasattr(shared_tm, "themeChanged")
    ):
        with contextlib.suppress(TypeError, RuntimeError):
            shared_tm.themeChanged.disconnect(theme_mgr._on_theme_changed)

    with contextlib.suppress(RuntimeError):
        win.close()

    for widget in list(app.topLevelWidgets()):
        if widget not in existing_top_level and widget is not win:
            with contextlib.suppress(RuntimeError):
                QCoreApplication.removePostedEvents(widget)
                widget.close()
                widget.deleteLater()

    with contextlib.suppress(RuntimeError):
        QCoreApplication.removePostedEvents(win)
        win.deleteLater()

    for _ in range(2):
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
        gc.collect()


@pytest.fixture
def launcher(qapp_or_skip, monkeypatch, request):
    """Create an ``UpstreamDriftLauncher`` and fully tear it down after use."""
    from src.launchers.launcher_sidekick_sidebar import SidekickSidebarManager

    # Sidekick extension activation is process-global and refuses to run once
    # another test in the worker imported the extension modules; these tests
    # only exercise the menus, so keep the import-path install out of it.
    monkeypatch.setattr(
        SidekickSidebarManager, "_install_sidekick_import_paths", lambda self: None
    )
    existing_top_level = set(qapp_or_skip.topLevelWidgets())
    win = upstream_drift_launcher.UpstreamDriftLauncher()
    request.addfinalizer(
        lambda: _teardown_launcher(qapp_or_skip, win, existing_top_level)
    )
    return win


@pytest.mark.unit
def test_layout_view_state_is_exposed_without_internals(launcher) -> None:
    """The owner answers the view-state query (Law of Demeter)."""
    state = launcher.get_layout_view_state()
    assert state is not None
    mode, scale = state
    assert isinstance(mode, ViewMode)
    assert scale > 0


@pytest.mark.unit
@pytest.mark.parametrize("label", _DEAD_ACTIONS)
def test_settings_menu_action_opens_settings_tab(launcher, label, monkeypatch) -> None:
    """Triggering the QAction raises nothing and creates the Settings tab."""
    errors: list[BaseException] = []
    monkeypatch.setattr(sys, "excepthook", lambda t, v, tb: errors.append(v))

    by_text = {a.text().replace("&", ""): a for a in _walk(launcher.menu_bar, [])}
    action = by_text.get(label)
    assert action is not None, f"{label!r} missing; have {sorted(by_text)}"
    action.trigger()

    assert not errors, errors
    tabs = launcher.workspace_tabs
    titles = [tabs.tabText(i) for i in range(tabs.count())]
    assert "Settings" in titles


@pytest.mark.unit
@pytest.mark.parametrize("tab", range(5))
def test_open_settings_every_tab_index(launcher, tab) -> None:
    """``_open_settings(tab=n)`` succeeds for each sub-tab."""
    launcher._open_settings(tab=tab)
    tabs = launcher.workspace_tabs
    assert "Settings" in [tabs.tabText(i) for i in range(tabs.count())]
