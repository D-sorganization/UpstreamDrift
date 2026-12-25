"""Settings-opening menu actions must not raise (issue #12992).

``SettingsWidget`` read ``launcher.layout_manager.view_mode`` (a name that
does not exist), so File > Preferences, Tools > Environment Manager,
Tools > Diagnostics and Window > Open MCP Servers Settings were all dead.
"""

from __future__ import annotations

import sys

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


@pytest.fixture
def launcher(qapp_or_skip, monkeypatch):
    from PyQt6.QtCore import QCoreApplication, QEvent

    from src.launchers.launcher_sidekick_sidebar import SidekickSidebarManager

    # Sidekick extension activation is process-global and refuses to run once
    # another test in the worker imported the extension modules; these tests
    # only exercise the menus, so keep the import-path install out of it.
    monkeypatch.setattr(
        SidekickSidebarManager, "_install_sidekick_import_paths", lambda self: None
    )
    win = upstream_drift_launcher.UpstreamDriftLauncher()
    yield win
    # Issue #17407: ``close()`` runs the launcher's own closeEvent teardown
    # (stops background threads/timers, terminates managed processes,
    # shuts down the sidebar); the deferred deletion must then be flushed
    # with ``sendPostedEvents`` -- ``processEvents()`` alone leaves the
    # top-level window (and its child event filters) alive on the worker,
    # slowing every subsequent test. Event-filter children (e.g. the
    # geometry persisters) are owned by the window, so deleting it
    # uninstalls them.
    try:
        win.close()
    finally:
        qapp_or_skip.processEvents()
        win.deleteLater()
        QCoreApplication.sendPostedEvents(win, QEvent.Type.DeferredDelete)
        qapp_or_skip.processEvents()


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


@pytest.mark.unit
def test_no_launcher_windows_leak_from_prior_tests(qapp_or_skip) -> None:
    """Issue #17407: prior ``launcher`` tests must not leak windows/filters.

    Runs after the ``launcher``-fixture tests above in file order; their
    teardown must have closed and deleted every launcher window (which
    also removes child event filters such as the geometry persisters),
    leaving no top-level launcher on the shared xdist worker.
    """
    leaked = [
        w
        for w in qapp_or_skip.topLevelWidgets()
        if isinstance(w, upstream_drift_launcher.UpstreamDriftLauncher)
    ]
    assert leaked == [], f"{len(leaked)} leaked launcher window(s): {leaked!r}"
