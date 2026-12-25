"""Regression test for Qt window and event-filter leaks in test_dead_menu_actions.py.

Reproduces the persistent xdist-worker condition (issue #17407) where an earlier
test on the same worker has already created a ``QApplication``. Asserts that
after ``test_dead_menu_actions.py`` finishes its tests, zero top-level widgets
and zero application-level event filters remain registered on ``QApplication``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("PyQt6")

_MARKER = "TEARDOWN_AUDIT_JSON:"
_TARGET_MODULE = Path(__file__).with_name("test_dead_menu_actions.py")
_REPO_ROOT = Path(__file__).resolve().parents[3]

_AUDIT_SCRIPT = r"""
import gc
import json
import sys
from pathlib import Path

import pytest
from PyQt6.QtCore import QCoreApplication, QEvent, QObject
from PyQt6.QtWidgets import QApplication

from src.launchers.launcher_ui.frameless_window import FramelessResizeFilter

marker = sys.argv[1]
target = sys.argv[2]

app = QApplication.instance() or QApplication([])
baseline_top_level = set(app.topLevelWidgets())

active_app_filters: dict[int, str] = {}
orig_install = QObject.installEventFilter
orig_remove = QObject.removeEventFilter


def _tracked_install(self, filter_obj):
    if self is app and filter_obj is not None:
        obj_id = id(filter_obj)
        active_app_filters[obj_id] = type(filter_obj).__name__
        try:
            filter_obj.destroyed.connect(
                lambda _obj=None, _id=obj_id: active_app_filters.pop(_id, None)
            )
        except (TypeError, RuntimeError):
            pass
    return orig_install(self, filter_obj)


def _tracked_remove(self, filter_obj):
    if self is app and filter_obj is not None:
        active_app_filters.pop(id(filter_obj), None)
    return orig_remove(self, filter_obj)


QObject.installEventFilter = _tracked_install
QObject.removeEventFilter = _tracked_remove

dispatch_count = 0
orig_event_filter = FramelessResizeFilter.eventFilter


def _counting_event_filter(self, obj, event):
    global dispatch_count
    if event is not None and event.type() == QEvent.Type.User:
        dispatch_count += 1
    return orig_event_filter(self, obj, event)


FramelessResizeFilter.eventFilter = _counting_event_filter

node_ids = [
    f"{target}::test_layout_view_state_is_exposed_without_internals",
    f"{target}::test_settings_menu_action_opens_settings_tab[Preferences...]",
    f"{target}::test_open_settings_every_tab_index[0]",
]
exit_code = pytest.main(
    ["-o", "addopts=", "--no-cov", "-p", "no:cacheprovider", "-q", *node_ids]
)

gc.collect()
probe_obj = QObject()
dispatch_count = 0
QCoreApplication.sendEvent(probe_obj, QEvent(QEvent.Type.User))

leaked_top_level = sorted(
    type(widget).__name__
    for widget in app.topLevelWidgets()
    if widget not in baseline_top_level
)
payload = {
    "exit_code": int(exit_code),
    "leaked_top_level": leaked_top_level,
    "lingering_app_filters": sorted(active_app_filters.values()),
    "resize_filter_dispatch_count": dispatch_count,
}
print(marker + json.dumps(payload), flush=True)
"""


def _audit_module_teardown(module_path: Path) -> dict[str, Any]:
    """Run representative tests from *module_path* on a persistent QApplication.

    Args:
        module_path: Absolute path to the test module under audit.

    Returns:
        Parsed teardown audit payload containing exit code, leaked top-level
        widget class names, lingering application event-filter class names, and
        the synthetic ``FramelessResizeFilter.eventFilter`` dispatch count.
    """
    env = os.environ.copy()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("SDL_VIDEODRIVER", "dummy")
    existing_pythonpath = env.get("PYTHONPATH", "")
    root_str = str(_REPO_ROOT)
    env["PYTHONPATH"] = (
        f"{root_str}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else root_str
    )

    proc = subprocess.run(
        [sys.executable, "-c", _AUDIT_SCRIPT, _MARKER, str(module_path)],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(_MARKER):
            data: dict[str, Any] = json.loads(line[len(_MARKER) :])
            return data
    raise AssertionError(
        f"Audit subprocess did not emit {_MARKER!r} (rc={proc.returncode}).\n"
        f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
    )


@pytest.mark.unit
def test_dead_menu_actions_leaves_zero_leaked_windows_or_event_filters() -> None:
    """Running dead-menu tests on a persistent QApplication must leak nothing."""
    result = _audit_module_teardown(_TARGET_MODULE)

    assert result["exit_code"] == 0, f"Audited tests failed: {result}"
    problems: list[str] = []
    if result["leaked_top_level"]:
        problems.append(
            f"Leaked {len(result['leaked_top_level'])} top-level widget(s): "
            f"{result['leaked_top_level']}"
        )
    if result["lingering_app_filters"]:
        problems.append(
            f"Lingering application event filter(s): {result['lingering_app_filters']}"
        )
    if result["resize_filter_dispatch_count"] != 0:
        problems.append(
            "FramelessResizeFilter remained installed on QApplication; "
            f"received {result['resize_filter_dispatch_count']} synthetic event(s)"
        )
    assert not problems, "\n".join(problems)
