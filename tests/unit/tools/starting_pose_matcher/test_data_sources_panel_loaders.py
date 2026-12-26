"""Loader-argument tests for ``starting_pose_matcher.gui_source_panel``.

Issue #17464: the panel must hand the club loader an explicit worksheet for
Excel workbooks, and must translate the body marker-set label into marker
names before calling the body loader (a bare label is a string, and a string
is a sequence of characters).

Both handlers are exercised with recorder stand-ins for the loaders, so no
workbook or C3D file is needed. ``QMessageBox.warning`` is stubbed: a real
modal box spins a nested event loop and hangs a headless run.
"""

from __future__ import annotations

import os

# Headless GUI BEFORE any Qt import.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
from typing import Any

import pytest

if "PySide6" in sys.modules:  # pragma: no cover - Windows/PySide6 installs
    pytest.skip(
        "PySide6 already loaded — PyQt6 DLLs unavailable", allow_module_level=True
    )

try:
    from PyQt6.QtWidgets import QApplication, QMessageBox

    _HAVE_QT = True
except Exception:  # noqa: BLE001 — DLL load can raise OSError or worse
    _HAVE_QT = False

if not _HAVE_QT:  # pragma: no cover - environment-dependent
    pytest.skip("PyQt6.QtWidgets unavailable", allow_module_level=True)

from PyQt6.QtWidgets import QApplication  # noqa: E402

from src.tools.starting_pose_matcher import gui_source_panel  # noqa: E402
from src.tools.starting_pose_matcher.session_schema import (  # noqa: E402
    DEFAULT_BODY_MARKER_SETS,
)

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.fixture(autouse=True)
def warning_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    """Stub the modal warning box and record its calls."""
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        staticmethod(lambda *args, **kwargs: calls.append(args)),
    )
    return calls


class _Recorder:
    """Callable stand-in for a loader, recording its arguments."""

    def __init__(self, result: Any = None, error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append((args, kwargs))
        if self.error is not None:
            raise self.error
        return self.result

    @property
    def last_kwargs(self) -> dict[str, Any]:
        assert self.calls, "loader was never called"
        return self.calls[-1][1]


# --------------------------------------------------------------------------- #
# Club row: Excel workbooks need an explicit worksheet                       #
# --------------------------------------------------------------------------- #


def test_club_sheet_combo_offers_every_allowed_sheet(qapp):
    """The panel exposes a worksheet selector listing the loader's allow-list."""
    from src.shared.python.motion_matching.load_club_target import ALLOWED_SHEETS

    panel = gui_source_panel.DataSourcesPanel()
    combo = panel.combo_club_sheet
    assert [combo.itemText(i) for i in range(combo.count())] == sorted(ALLOWED_SHEETS)
    assert combo.currentText() == gui_source_panel.DEFAULT_CLUB_SHEET


def test_load_club_passes_selected_sheet_to_loader(
    qapp, monkeypatch: pytest.MonkeyPatch
):
    """``_load_club`` forwards the worksheet for an Excel workbook."""
    recorder = _Recorder(result=object())
    monkeypatch.setattr(gui_source_panel, "load_club_target", recorder)

    panel = gui_source_panel.DataSourcesPanel()
    panel.combo_club_sheet.setCurrentText("GW_wiffle")
    panel._load_club("/tmp/club.xlsx")

    kwargs = recorder.last_kwargs
    assert kwargs["sheet"] == "GW_wiffle"
    assert "opts" in kwargs


# --------------------------------------------------------------------------- #
# Body row: the combo carries a label, the loader wants marker names         #
# --------------------------------------------------------------------------- #


def test_load_body_passes_resolved_marker_names(qapp, monkeypatch: pytest.MonkeyPatch):
    """``_load_body`` translates the combo label into marker names."""
    from src.shared.python.motion_matching.loaders.c3d_body import (
        LOWER_BODY_MARKERS,
    )

    recorder = _Recorder(result=object())
    monkeypatch.setattr(gui_source_panel, "_safe_load_body_target", recorder)

    panel = gui_source_panel.DataSourcesPanel()
    panel.combo_marker_set.setCurrentText("Lower body only")
    panel._load_body("/tmp/body.c3d")

    marker_set = recorder.last_kwargs["marker_set"]
    assert not isinstance(marker_set, str)
    assert tuple(marker_set) == LOWER_BODY_MARKERS


def test_load_body_never_passes_a_bare_label(qapp, monkeypatch: pytest.MonkeyPatch):
    """Every combo label reaches the loader as names, not as its label text."""
    recorder = _Recorder(result=object())
    monkeypatch.setattr(gui_source_panel, "_safe_load_body_target", recorder)

    panel = gui_source_panel.DataSourcesPanel()
    for label in DEFAULT_BODY_MARKER_SETS:
        panel.combo_marker_set.setCurrentText(label)
        panel._load_body("/tmp/body.c3d")
        marker_set = recorder.last_kwargs["marker_set"]
        assert not isinstance(marker_set, str), f"{label!r} was passed as a string"


def test_load_body_all_markers_passes_the_sentinel(
    qapp, monkeypatch: pytest.MonkeyPatch
):
    """``All markers`` is a sentinel: only the file knows its marker labels."""
    from src.shared.python.motion_matching.loaders.c3d_body import ALL_MARKERS

    recorder = _Recorder(result=object())
    monkeypatch.setattr(gui_source_panel, "_safe_load_body_target", recorder)

    panel = gui_source_panel.DataSourcesPanel()
    panel.combo_marker_set.setCurrentText("All markers")
    panel._load_body("/tmp/body.c3d")

    assert recorder.last_kwargs["marker_set"] is ALL_MARKERS


def test_load_body_failure_warns_and_keeps_state(
    qapp, monkeypatch: pytest.MonkeyPatch, warning_calls: list[tuple[Any, ...]]
):
    """A loader failure is surfaced, and the panel keeps its previous source."""
    recorder = _Recorder(error=ValueError("marker_set must be non-empty"))
    monkeypatch.setattr(gui_source_panel, "_safe_load_body_target", recorder)

    panel = gui_source_panel.DataSourcesPanel()
    panel._load_body("/tmp/body.c3d")

    assert warning_calls, "the failure branch must report to the user"
    assert panel._body_path is None
    assert panel.lbl_body_path.text() == "(no file)"
