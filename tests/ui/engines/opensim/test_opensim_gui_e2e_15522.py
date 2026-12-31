"""Native headless QTest input drives the OpenSim Golf GUI (Refs #15522).

Real mouse events go through the real ``OpenSimGolfGUI`` window, buttons,
matplotlib canvas and status labels. Only the two process-external seams are
replaced: the OpenSim runtime probe (the library is not installable in CI) and
the blocking modal boundaries (``QFileDialog`` / ``QMessageBox``), which are
recorded rather than shown. The Help mouse test opens the real modal guide
asynchronously. The keyboard test exercises its blocking event loop.
The model injected for the run path is a
``GolfSwingModel`` stand-in returning the real ``SimulationResult`` dataclass.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PyQt6")
pytest.importorskip("matplotlib")

from PyQt6.QtCore import QEvent, QTimer, Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication, QDialog, QPushButton, QTextEdit  # noqa: E402

pytestmark = pytest.mark.unit

_GUI = "src.engines.physics_engines.opensim.python.opensim_gui"
_RUNTIME = "src.shared.python.engine_core.opensim_runtime"
_CORE = "src.engines.physics_engines.opensim.python.opensim_golf.core"


class _Dialogs:
    """Records modal-box calls instead of blocking the offscreen run."""

    def __init__(self) -> None:
        self.critical: list[tuple[str, str]] = []
        self.warning: list[tuple[str, str]] = []


class _FakeModel:
    """Stands in for ``GolfSwingModel`` and returns a real result object."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error

    def run_simulation(self) -> Any:
        if self.error is not None:
            raise self.error
        core = importlib.import_module(_CORE)
        t = np.linspace(0.0, 0.5, 11)
        return core.SimulationResult(
            time=t,
            states=np.column_stack([np.sin(t), np.cos(t)]),
            muscle_forces=np.zeros((11, 1)),
            control_signals=np.zeros((11, 1)),
            joint_torques=np.column_stack([t, 2 * t]),
            marker_positions={},
        )


@pytest.fixture
def dialogs(monkeypatch: pytest.MonkeyPatch) -> _Dialogs:
    gui = importlib.import_module(_GUI)
    record = _Dialogs()
    monkeypatch.setattr(
        gui.QMessageBox,
        "critical",
        lambda _p, title, text, *a, **k: record.critical.append((title, text)),
    )
    monkeypatch.setattr(
        gui.QMessageBox,
        "warning",
        lambda _p, title, text, *a, **k: record.warning.append((title, text)),
    )
    return record


@pytest.fixture
def window(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """Launch the real window with OpenSim reported as not installed."""
    gui = importlib.import_module(_GUI)
    runtime = importlib.import_module(_RUNTIME)

    def _missing(*_a: Any, **_k: Any) -> Any:
        raise ModuleNotFoundError("No module named 'opensim'")

    monkeypatch.setattr(gui, "probe_opensim", lambda: runtime.probe_opensim(_missing))
    win = gui.OpenSimGolfGUI(model_path=None)
    win.show()
    QTest.qWaitForWindowExposed(win)  # type: ignore[call-overload]  # PyQt6 6.9 stubs
    try:
        yield win
    finally:
        win._main_widget.cleanup()
        win.close()


def _click(button: QPushButton) -> None:
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)  # type: ignore[call-overload]  # PyQt6 6.9 stubs


def test_launch_reports_setup_required_with_run_disabled(window: Any) -> None:
    assert window.windowTitle() == "OpenSim Golf Interface"
    assert window.isVisible()
    assert "OpenSim Not Installed" in window.lbl_status.text()
    assert "conda install -c opensim-org opensim" in window.lbl_details.text()
    assert not window.btn_run.isEnabled()
    assert window.btn_load.isEnabled()
    assert window.btn_help.isEnabled()


def test_clicking_disabled_run_does_nothing(window: Any, dialogs: _Dialogs) -> None:
    _click(window.btn_run)
    assert window.result is None
    assert dialogs.warning == []
    assert dialogs.critical == []


def test_load_click_with_cancelled_dialog_keeps_state(
    window: Any, monkeypatch: pytest.MonkeyPatch, dialogs: _Dialogs
) -> None:
    gui = importlib.import_module(_GUI)
    asked: list[str] = []

    def _cancel(_parent: Any, caption: str, *_a: Any, **_k: Any) -> tuple[str, str]:
        asked.append(caption)
        return "", ""

    monkeypatch.setattr(gui.QFileDialog, "getOpenFileName", _cancel)
    _click(window.btn_load)
    assert asked == ["Select OpenSim Model"]
    assert window.model_path is None
    assert window.model is None
    assert dialogs.critical == []


def test_load_click_without_opensim_reports_not_installed(
    window: Any, monkeypatch: pytest.MonkeyPatch, dialogs: _Dialogs, tmp_path: Any
) -> None:
    gui = importlib.import_module(_GUI)
    chosen = str(tmp_path / "golfer.osim")
    monkeypatch.setattr(
        gui.QFileDialog, "getOpenFileName", lambda *_a, **_k: (chosen, "")
    )
    _click(window.btn_load)
    assert window.model_path == chosen
    assert window.model is None
    assert "Status: ERROR" in window.lbl_status.text()
    assert not window.btn_run.isEnabled()
    assert [title for title, _ in dialogs.critical]
    assert window.initialization_error


def test_run_click_plots_results_and_reports_duration(
    window: Any, dialogs: _Dialogs
) -> None:
    window.model = _FakeModel()
    window.btn_run.setEnabled(True)
    _click(window.btn_run)
    assert window.result is not None
    assert "Simulation Complete. Duration: 0.50s, Steps: 11" in (
        window.lbl_details.text()
    )
    titles = [ax.get_title() for ax in window.fig.axes]
    assert "Joint Angles (rad)" in titles
    assert "Joint Torques (Nm)" in titles
    assert "Marker Trajectories (X-Y)" in titles
    assert window.btn_run.isEnabled()
    assert dialogs.critical == []


def test_run_click_surfaces_solver_failure_and_recovers(
    window: Any, dialogs: _Dialogs
) -> None:
    window.model = _FakeModel(error=RuntimeError("integrator diverged"))
    window.btn_run.setEnabled(True)
    _click(window.btn_run)
    assert window.result is None
    assert dialogs.critical == [("Simulation Error", "integrator diverged")]
    assert "Error occurred" in window.lbl_details.text()
    assert "Running" not in window.lbl_details.text()
    assert window.btn_run.isEnabled()


ALLOWED_MODAL_ACTIONS: frozenset[str] = frozenset({"help", "close", "accept"})
ALLOWED_MODAL_KEYS: frozenset[int] = frozenset(
    {int(Qt.Key.Key_Space), int(Qt.Key.Key_Return), int(Qt.Key.Key_Escape)}
)
MAX_TIMEOUT_MS: int = 30_000
MAX_PAYLOAD_DEPTH: int = 16


class ModalHarnessError(RuntimeError):
    """Base contract error for the offscreen OpenSim modal test harness."""


class InvalidEventSpecError(ModalHarnessError, ValueError):
    """Raised on invalid event codes, actions, timeouts, or bool smuggling."""


class CyclicEventPayloadError(ModalHarnessError, ValueError):
    """Raised on cyclic or excessively deep mock event payloads."""


class MissingModalHandleError(ModalHarnessError, LookupError):
    """Raised when an expected modal QDialog or Close button is absent."""


def _validate_timeout_ms(timeout_ms: object) -> int:
    if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, (int, float)):
        raise InvalidEventSpecError(
            f"timeout_ms must be int|float, got {type(timeout_ms).__name__}"
        )
    if not 0 <= timeout_ms <= MAX_TIMEOUT_MS:
        raise InvalidEventSpecError(
            f"timeout_ms out of [0, {MAX_TIMEOUT_MS}]: {timeout_ms!r}"
        )
    return int(timeout_ms)


def _validate_event_code(
    code: object, allowed: frozenset[int] = ALLOWED_MODAL_KEYS
) -> int:
    if isinstance(code, bool) or not isinstance(code, int):
        raise InvalidEventSpecError(
            f"event code must be non-bool int, got {type(code).__name__}"
        )
    if code not in allowed:
        raise InvalidEventSpecError(f"unexpected event code: {code}")
    return code


def _validate_action_name(action: object) -> str:
    if not isinstance(action, str) or action not in ALLOWED_MODAL_ACTIONS:
        raise InvalidEventSpecError(f"unexpected modal action: {action!r}")
    return action


def _validate_event_payload(
    payload: object, *, max_depth: int = MAX_PAYLOAD_DEPTH
) -> None:
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
        raise InvalidEventSpecError(
            f"max_depth must be positive int, got {max_depth!r}"
        )
    active: set[int] = set()
    stack: list[tuple[object, int, bool]] = [(payload, 0, False)]
    while stack:
        node, depth, exiting = stack.pop()
        if exiting:
            active.discard(id(node))
            continue
        if depth > max_depth:
            raise CyclicEventPayloadError(
                f"event payload exceeds max_depth={max_depth}"
            )
        if not isinstance(node, (Mapping, list, tuple)):
            continue
        if id(node) in active:
            raise CyclicEventPayloadError("cyclic event payload")
        active.add(id(node))
        stack.append((node, depth, True))
        children = node.values() if isinstance(node, Mapping) else node
        stack.extend((child, depth + 1, False) for child in children)


def _flush_events(app: QApplication, *, passes: int = 2) -> None:
    if isinstance(passes, bool) or not isinstance(passes, int) or passes < 1:
        raise InvalidEventSpecError(f"passes must be positive int, got {passes!r}")
    for _ in range(passes):
        app.processEvents()


def _require_modal_handle(dialogs: Sequence[QDialog], index: int = -1) -> QDialog:
    if isinstance(index, bool) or not isinstance(index, int):
        raise InvalidEventSpecError(
            f"index must be non-bool int, got {type(index).__name__}"
        )
    if not dialogs or index < -len(dialogs) or index >= len(dialogs):
        raise MissingModalHandleError("expected an open modal QDialog handle")
    handle = dialogs[index]
    if handle is None or not isinstance(handle, QDialog):
        raise MissingModalHandleError(f"invalid modal handle: {handle!r}")
    return handle


def _find_close_button(dialog: QDialog | None) -> QPushButton:
    if dialog is None or not isinstance(dialog, QDialog):
        raise MissingModalHandleError("cannot locate Close button on None/non-QDialog")
    for btn in dialog.findChildren(QPushButton):
        if btn.text() == "Close":
            return btn
    raise MissingModalHandleError("modal dialog missing Close QPushButton")


def _dispose_dialog(dialog: QDialog | None, app: QApplication) -> None:
    if dialog is None:
        return
    if dialog.isVisible():
        dialog.close()
    dialog.deleteLater()
    _flush_events(app)
    app.sendPostedEvents(dialog, QEvent.Type.DeferredDelete)


@pytest.fixture
def guides(qapp: QApplication) -> Iterator[list[QDialog]]:
    opened: list[QDialog] = []
    try:
        yield opened
    finally:
        for dialog in opened:
            _dispose_dialog(dialog, qapp)


@pytest.fixture
def trace(monkeypatch: pytest.MonkeyPatch, guides: list[QDialog]) -> list[str]:
    events: list[str] = []

    def _open(dialog: QDialog) -> int:
        guides.append(dialog)
        dialog.accepted.connect(lambda: events.append("dialog_accepted"))
        dialog.open()
        events.append("help_exec_opened")
        return 0

    monkeypatch.setattr(QDialog, "exec", _open)
    return events


def _drive_mouse(
    action: str, button: QPushButton, events: list[str], app: QApplication
) -> None:
    _validate_action_name(action)
    if action == "close" and not button.isVisible():
        return
    events.append(f"{action}_click_enter")
    _click(button)
    events.append(f"{action}_click_exit")
    _flush_events(app)


def test_help_click_opens_modal_guide_and_close_click_dismisses_it(
    window: Any, qapp: QApplication, guides: list[QDialog], trace: list[str]
) -> None:
    # Nested Close during Help mouse release crashed a Linux worker (#18053).
    _drive_mouse("help", window.btn_help, trace, qapp)
    dialog = _require_modal_handle(guides)
    assert QApplication.activeModalWidget() is dialog
    assert dialog.isVisible() and dialog.isModal()
    assert dialog.windowTitle() == "OpenSim Golf - Getting Started Guide"
    _drive_mouse("close", _find_close_button(dialog), trace, qapp)
    assert trace == [
        "help_click_enter",
        "help_exec_opened",
        "help_click_exit",
        "close_click_enter",
        "dialog_accepted",
        "close_click_exit",
    ]
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert not dialog.isVisible()
    assert QApplication.activeModalWidget() is None


def test_help_only_opens_guide_without_firing_close_side_effects(
    window: Any, qapp: QApplication, guides: list[QDialog], trace: list[str]
) -> None:
    _drive_mouse("help", window.btn_help, trace, qapp)
    dialog = _require_modal_handle(guides)
    guide = dialog.findChild(QTextEdit)
    assert guide is not None and "OpenSim" in guide.toPlainText()
    assert dialog.isVisible() and dialog.result() == 0
    assert len(guides) == 1 and "dialog_accepted" not in trace


def test_close_only_dismisses_modal_without_reinvoking_help(
    window: Any, qapp: QApplication, guides: list[QDialog], trace: list[str]
) -> None:
    for count in (1, 2):
        _drive_mouse("help", window.btn_help, trace, qapp)
        dialog = _require_modal_handle(guides)
        close = _find_close_button(dialog)
        _drive_mouse("close", close, trace, qapp)
        _drive_mouse("close", close, trace, qapp)
        assert not dialog.isVisible()
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert trace.count("dialog_accepted") == len(guides) == count


def test_keyboard_activation_of_help_button_opens_the_guide(
    window: Any, qapp: QApplication, guides: list[QDialog]
) -> None:
    def _dismiss() -> None:
        dialog = QApplication.activeModalWidget()
        if isinstance(dialog, QDialog):
            guides.append(dialog)
            dialog.accept()

    window.btn_help.setFocus()
    QTimer.singleShot(_validate_timeout_ms(0), _dismiss)
    key = Qt.Key(_validate_event_code(int(Qt.Key.Key_Space)))
    QTest.keyClick(window.btn_help, key)  # type: ignore[call-overload]  # PyQt6 6.9 stubs
    _flush_events(qapp)
    dialog = _require_modal_handle(guides)
    assert dialog.windowTitle() == "OpenSim Golf - Getting Started Guide"
    assert dialog.result() == QDialog.DialogCode.Accepted
    guide = dialog.findChild(QTextEdit)
    assert guide is not None and "OpenSim" in guide.toPlainText()


def test_modal_harness_input_validation_and_cyclic_payload_guards(
    qapp: QApplication,
) -> None:
    """Verifies Dec 19 Efficiency Policy guards (python -O safe)."""
    for bad_timeout in (
        True,
        False,
        float("nan"),
        float("inf"),
        -1,
        MAX_TIMEOUT_MS + 1,
    ):
        with pytest.raises(InvalidEventSpecError):
            _validate_timeout_ms(bad_timeout)

    for bad_code in (True, False, 999_999, "Key_Space"):
        with pytest.raises(InvalidEventSpecError):
            _validate_event_code(bad_code)

    with pytest.raises(InvalidEventSpecError):
        _validate_action_name("teleport")

    with pytest.raises(MissingModalHandleError):
        _require_modal_handle([])
    with pytest.raises(MissingModalHandleError):
        _find_close_button(None)

    with pytest.raises(InvalidEventSpecError):
        _flush_events(qapp, passes=True)
    shared: list[str] = ["help"]
    _validate_event_payload([shared, shared])
    cyclic: dict[str, object] = {}
    cyclic["self"] = cyclic
    with pytest.raises(CyclicEventPayloadError):
        _validate_event_payload(cyclic)

    deep: dict[str, object] = {}
    cur = deep
    for _ in range(MAX_PAYLOAD_DEPTH + 2):
        nxt: dict[str, object] = {}
        cur["child"] = nxt
        cur = nxt
    with pytest.raises(CyclicEventPayloadError):
        _validate_event_payload(deep)
