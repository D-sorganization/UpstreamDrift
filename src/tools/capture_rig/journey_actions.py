"""Capture action feedback and navigation around the existing commands (#9913)."""

from __future__ import annotations

from typing import TYPE_CHECKING
from pathlib import Path

from . import workflow
from .capture_activity import CaptureAction, save_action

if TYPE_CHECKING:
    from .gui import CaptureRigWidget


class JourneyActions:
    """Explain every dispatched action and keep its capture/settings stable."""

    def __init__(self, host: CaptureRigWidget) -> None:
        self.host = host
        self.active_action: str | None = None
        self.cancelled = False
        self.operation: CaptureAction | None = None
        self.operation_root: Path | None = None
        self.history_warning = ""

    def _label(self, action: str) -> str:
        return dict(self.host._ACTIONS).get(action, action.replace("_", " "))

    def trigger(self, action: str) -> None:
        """Dispatch one journey action by name.

        The actions needing no subprocess answer themselves (log, stop, load,
        preview, record, annotate, inspect targets); the rest resolve a
        command through the rig and start it with :meth:`begin`. While a
        command or action is already live only ``stop`` gets through, and a
        command that cannot be built is reported with a retry rather than
        raised.
        """
        host = self.host
        if action == "show_log":
            host._show_log(True)
            return
        if action == "stop":
            self.cancelled = self.active_action is not None
            host.journey.notice(
                "Stopping the current action…"
                if self.cancelled
                else "No action is running."
            )
            host.runner.stop()
            return
        if host.runner.busy or self.active_action is not None:
            host.journey.notice(
                "An action is running. Wait for it to finish, or press Stop.", busy=True
            )
            return
        if action == "load":
            if host.open_session() is not None:
                host.journey.notice(
                    "Capture loaded. Review its status or continue with the next step."
                )
            return
        if action == "preview":
            host.journey.notice(
                "Opening cameras…" if not host.preview.active else "Stopping preview…"
            )
            host.toggle_preview()
            return
        if action == "record":
            host.journey.notice(
                "Prepare your swing. The countdown and recording status appear below the cameras."
            )
            host.record_bar.toggle()
            return
        if action == "annotate":
            dialog = host.annotate_dialog()
            if dialog is None:
                host.journey.notice(
                    "Load a capture and select a playable view before annotating."
                )
                return
            host.journey.notice(
                "Annotation editor opened. Save your points, then review this capture."
            )
            dialog.exec()
            host.refresh_session()
            return
        if action == "inspect_targets":
            if host.refresh_session() is None:
                host.journey.notice(
                    "Load or record a capture session before inspecting targets."
                )
                return
            host.journey.notice("Capture session prepared for Inspect Targets handoff.")
            return
        if action == "import" and not host.capture.pending_import:
            host.capture.choose_import_files()
            if not host.capture.pending_import:
                host.journey.notice("Import cancelled. No videos were selected.")
                return
        try:
            argv = host.command_for(action)
        except (ValueError, TypeError) as exc:
            host.journey.notice(f"Cannot {self._label(action)}: {exc}", retry=action)
            host._append_log(f"cannot run {action}: {exc}\n")
            return
        self.begin(action)
        host.runner.run(argv)
        host.library_actions.refresh()
        host.calibration_actions.refresh()

    def begin(self, action: str) -> None:
        """Register ``action`` as the live one and lock the input panels.

        Precondition: no other action is running (``trigger`` enforces it, a
        direct caller does not). The operation is stamped with the session it
        was started for, so :meth:`complete` reports against that session even
        after the operator switches to another.
        """
        self.active_action = action
        self.cancelled = False
        host = self.host
        context = ""
        if action == "ingest":
            context = f"{host.process.estimator()} · {host.process.ingest_out(host.capture.session_dir()) or 'observations'}"
        elif action == "compare":
            context = "mediapipe · openpose_dnn"
        elif action in {"reconstruct", "fit_model", "kinetics", "compare_models"}:
            selection = host.match.selection()
            context = (
                f"{host.process.model_name()} · {selection.name or 'default match'}"
            )
        self.operation = CaptureAction(action=action, context=context)
        self.operation_root = host.capture.session_dir()
        host.journey.active_id = self.operation.id
        self.history_warning = ""
        self._save_operation()
        host.journey.notice(
            f"Running {self._label(action)} for {host.capture.session_dir().name}"
            f"{' · ' + context if context else ''}…{self.history_warning}",
            busy=True,
        )
        for panel in (host.capture, host.process, host.match):
            panel.setEnabled(False)
        host._apply_workflow(host.media)

    def _save_operation(self) -> None:
        if self.operation is None or self.operation_root is None:
            return
        try:
            save_action(self.operation_root, self.operation)
        except (ValueError, OSError) as exc:
            self.history_warning = f" Activity history could not be saved: {exc}"
            self.host._append_log(self.history_warning + "\n")

    def complete(self, code: int) -> None:
        """Close the live action with the recorder's ``code`` and unlock panels.

        Postcondition: no action is active and the panels are enabled again;
        the history row is finished with ``code`` (or ``cancelled`` when Stop
        was pressed), so a failed run still leaves its record behind. Safe to
        call when nothing was begun.
        """
        action = self.active_action
        self.active_action = None
        host = self.host
        if self.operation is not None:
            self.operation = self.operation.complete(code, cancelled=self.cancelled)
            self._save_operation()
            self.operation = None
        host.journey.active_id = None
        host.journey.refresh_details()
        for panel in (host.capture, host.process, host.match):
            panel.setEnabled(True)
        host._apply_workflow(host.media)
        if action is None:
            return
        label = self._label(action)
        if self.cancelled:
            host.journey.notice(
                f"{label} cancelled. Review any partial output before retrying.",
                retry=action,
            )
        elif code:
            host.journey.notice(
                f"{label} failed (exit {code}). Open Activity Log for the cause, adjust the inputs, then retry.",
                retry=action,
            )
        else:
            host.journey.notice(
                f"{label} finished. Review Capture Status and Results, or continue with the next step."
            )
        if self.history_warning:
            host.journey.append_notice(self.history_warning)

    def show_step(self, key: str) -> None:
        """Navigate to instructions/settings without silently starting a job."""
        host = self.host
        step = next((item for item in workflow.STEPS if item.key == key), None)
        if step is None:
            host.journey.notice(
                "That workflow step is unavailable. Open Help and Workflow."
            )
            return
        host.panes.set_visible("rail", True)
        host.rail.select_step(key)
        host.panes.docks["rail"].raise_()
        host.workflow._show(
            next(i for i, item in enumerate(workflow.STEPS) if item.key == key)
        )
        host.panes.set_visible("inputs", True)
        host.panes.docks["inputs"].raise_()
        panel = (
            host.capture
            if key in {"setup", "capture"}
            else host.match
            if key == "reconstruct"
            else host.process
        )
        tabs = panel.parentWidget()
        # Settings use Qt's stacked tab container; locate the owning tab widget.
        from PyQt6.QtWidgets import QTabWidget

        while tabs is not None and not isinstance(tabs, QTabWidget):
            tabs = tabs.parentWidget()
        if isinstance(tabs, QTabWidget):
            tabs.setCurrentWidget(panel)
        host.journey.notice(
            f"{step.title}: {step.purpose} Review Step Details and use its action button when ready."
        )

    def clear_capture(self, reason: str) -> None:
        """Empty every capture-derived view and say why in the journey panel.

        Postcondition: no panel still shows data from the capture that was
        rejected, so a session that fails to load cannot leave stale results
        on screen behind the refusal.
        """
        host = self.host
        host.playback.clear_capture()
        host.match.load(None)
        host.provenance.clear_capture()
        for table in (
            host.swing_table,
            host.analysis_table,
            host.model_table,
            host.kinetics_table,
            host.reliability_table,
        ):
            table.fill(None)
        host.journey.set_capture(None)
        host.journey.notice(f"Cannot load this capture: {reason}")
