"""Capture Rig fixtures: existing tests drive Advanced mode (#16849).

The tile opens in Simple mode by default; here the default is pinned to
Advanced and the settings store is a throwaway file, never the operator's.
"""

from __future__ import annotations

from collections.abc import Iterator
import pytest


@pytest.fixture(autouse=True)
def _isolated_capture_rig_mode(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Pin the Advanced default and keep the saved mode out of the real store."""
    try:
        from PyQt6.QtCore import QSettings

        from src.tools.capture_rig import layout, simple_panel
    except ImportError:  # PyQt6 missing: the GUI tests skip themselves
        yield
        return
    ini = tmp_path_factory.mktemp("capture_rig_mode") / "mode.ini"
    monkeypatch.setattr(simple_panel, "DEFAULT_MODE", simple_panel.Mode.ADVANCED)
    monkeypatch.setattr(
        layout,
        "default_settings",
        lambda: QSettings(str(ini), QSettings.Format.IniFormat),
    )
    yield
