"""The Simple-mode take: launch, acknowledgement, finalization, resume (#16850).

``CaptureRigWidget`` owns the recorder process and the session bundle;
:class:`~.simple_panel.SimplePanel` owns the five steps. This module is the
seam between them, holding only the rules the Simple page needs:

* one take, one session, one plan: the recorder is launched against exactly
  the plan and cameras Record admitted, the take owns its session folder, and
  the streaming acknowledgement, Stop, the completion reload and the expected
  playable views all read that take -- never the panel's mutable selection
  (#17000);
* REC is lit only by the recorder's own streaming line
  (:data:`RECORDER_STREAMING_MARKER`), never by the click that requested it;
* Review opens only on the take's own reloaded session with a playable view
  of this take, and only after its capture record was published there;
* a reopened session is resumed through the same load path Playback uses, and
  the stored verdict is history: only live evidence whose
  :class:`~.simple_steps.CalibrationIdentity` -- one immutable (plan, devices,
  view) triple -- names the capture the take describes can admit the next one;
* every refusal is a stable ``UDCAP-*`` code with fixed operator text; the
  banner and the log export never receive a raw exception string or a
  filesystem path.

The rig is reached only through the narrow callables injected below, so this
module never reads through the widget and importing it never pulls in ``gui``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .plan_resolver import TakeVerdict
from .simple_panel import SimplePanel, Step
from .simple_steps import (
    CalibrationVerdict,
    CaptureRecord,
    SimpleStepsError,
    calibration_evidence,
    load_capture_record,
    resolve_calibration_verdict,
    save_capture_record,
)
from .session import SessionMedia

#: ``rig.recorder.record_all`` logs this once every recorder is streaming;
#: it is the recorder's own acknowledgement of a started take, and the only
#: thing allowed to light the Simple REC chip.
RECORDER_STREAMING_MARKER = "recorders streaming after"


@dataclass(frozen=True)
class OperatorError:
    """A bounded operator-facing refusal: stable code, fixed text, no payload.

    ``banner`` is what the Simple banner shows and ``log_line`` what the log
    export receives; neither can carry an exception string or a path.
    """

    code: str
    text: str

    @property
    def banner(self) -> str:
        """The banner line: fixed sentence plus the stable code."""
        return f"{self.text} [{self.code}]"

    @property
    def log_line(self) -> str:
        """The log-export line: the same bounded sentence, never a payload."""
        return f"{self.text} [{self.code}]\n"


BUSY = OperatorError(
    "UDCAP-BUSY", "Cannot record: a command is still running; press Stop first."
)
NO_PLAN = OperatorError("UDCAP-NO-PLAN", "Cannot record: no plan is selected.")
PLAN_CHANGED = OperatorError(
    "UDCAP-PLAN-CHANGED",
    "Cannot record: the selected plan changed after Record was pressed.",
)
SELECTION_MISMATCH = OperatorError(
    "UDCAP-SELECTION-MISMATCH",
    "Cannot record: the Capture selection is not the camera set of the plan.",
)
LAUNCH_FAILED = OperatorError(
    "UDCAP-LAUNCH", "Cannot record: the recorder could not be started."
)
NEVER_ACKNOWLEDGED = OperatorError(
    "UDCAP-NEVER-STREAMED",
    "Recording failed: the recorder never reported that its cameras were "
    "streaming. Press Record to retry.",
)
TAKE_SESSION_MOVED = OperatorError(
    "UDCAP-TAKE-SESSION",
    "Recording failed: the session the rig loaded is not the folder this "
    "take records. Press Record to retry.",
)
NO_TAKE_RECORDING = OperatorError(
    "UDCAP-NO-RECORDING",
    "Recording failed: none of this take's views produced a playable "
    "recording. Press Record to retry.",
)
RECORD_UNPUBLISHED = OperatorError(
    "UDCAP-RECORD-PUBLISH",
    "Recording finished but its capture record could not be published. "
    "Press Record to retry.",
)
STOP_UNWRITABLE = OperatorError(
    "UDCAP-STOP-FAILED",
    "The stop request could not be written; the take runs to its duration.",
)
RESUME_REFUSAL = OperatorError("UDCAP-RESUME", "Cannot resume this session")
STALE_PASS = OperatorError(
    "UDCAP-STALE-PASS",
    "The saved take was recorded calibrated, but the session's current "
    "calibration does not confirm it; new takes stay preview-only.",
)
STALE_FAIL = OperatorError(
    "UDCAP-STALE-FAIL",
    "The saved take was refused for calibration; the session's current "
    "calibration, not the saved verdict, decides the next take.",
)
UNREADABLE_RECORD = "the capture record could not be read"


class TakeRefusal(Exception):
    """A take rule refused before the recorder moved.

    The exception argument is the stable code only, so even an interpolating
    handler cannot leak a path or a raw failure into banner or log.
    """

    error = LAUNCH_FAILED

    def __init__(self, error: OperatorError | None = None) -> None:
        """Carry ``error`` (or the class default) and expose only its code."""
        self.error = error or type(self).error
        super().__init__(self.error.code)


class SelectionMismatch(TakeRefusal):
    """The Capture panel contradicts the cameras the plan admitted."""

    error = SELECTION_MISMATCH


def refusal_for(exc: Exception) -> OperatorError:
    """The one operator-facing error ``exc`` may show: bounded, never raw."""
    return exc.error if isinstance(exc, TakeRefusal) else LAUNCH_FAILED


@dataclass(frozen=True)
class LaunchedTake:
    """The facts of one started take, immutable for as long as it runs.

    ``record`` is the capture record admission produced (plan, verdict,
    cameras); ``session`` is the folder the recorder was launched against;
    ``views`` are exactly the cameras this take records. Stop, completion and
    the expected playable views read these, never the mutable panel.
    """

    record: CaptureRecord
    session: Path
    views: tuple[str, ...]


class SimpleTakeController:
    """Drives one Simple-mode take from Record's request to Review's artefact.

    Invariants: at most one take exists at a time and it carries its plan,
    record and session as immutable facts; ``streaming`` only ever becomes
    true from the recorder's own output line while that take is current; a
    take that was not acknowledged, exited non-zero, or produced no playable
    view of its own is refused with a stable code and left on Record, never
    handed to Review.
    """

    def __init__(
        self,
        *,
        panel: Callable[[], SimplePanel],
        busy: Callable[[], bool],
        launch: Callable[[CaptureRecord], tuple[Path, tuple[str, ...]]],
        append_log: Callable[[str], None],
        stop_file: Callable[[Path], Path],
        current_session: Callable[[], Path],
        refresh_session: Callable[[], SessionMedia | None],
        media: Callable[[], SessionMedia | None],
    ) -> None:
        """Bind the panel seam to the rig's recorder and session accessors."""
        self._panel = panel
        self._busy = busy
        self._launch = launch
        self._append_log = append_log
        self._stop_file = stop_file
        self._current_session = current_session
        self._refresh_session = refresh_session
        self._media = media
        self._take: LaunchedTake | None = None
        self.streaming = False

    @property
    def take_session(self) -> Path | None:
        """The session folder of the Simple take in flight, if any."""
        return None if self._take is None else self._take.session

    def start(self, plan_id: str) -> None:
        """Ask the rig to launch exactly the take Record admitted.

        Precondition: ``plan_id`` is the plan Record selected. REC stays off
        until :meth:`on_output` sees the recorder's own acknowledgement for
        this take; a refusal clears the take and reports a bounded code.
        """
        panel = self._panel()
        if self._busy():
            self._refuse(panel, BUSY)
            return
        try:
            record = panel.capture_record()
        except (ValueError, TypeError):
            self._refuse(panel, NO_PLAN)
            return
        if record.plan_id != plan_id:
            self._refuse(panel, PLAN_CHANGED)
            return
        try:
            session, views = self._launch(record)
        except TakeRefusal as exc:
            self._refuse(panel, exc.error)
            return
        except (ValueError, TypeError, OSError):
            self._refuse(panel, LAUNCH_FAILED)
            return
        self._take, self.streaming = LaunchedTake(record, session, views), False

    def _refuse(self, panel: SimplePanel, error: OperatorError) -> None:
        """Report ``error`` in banner and log; nothing raw is ever shown."""
        self._take = None
        self.streaming = False
        panel.take_aborted(error.banner)
        self._append_log(error.log_line)

    def on_output(self, text: str) -> None:
        """Watch recorder output; acknowledge the current take exactly once."""
        if (
            self._take is not None
            and not self.streaming
            and RECORDER_STREAMING_MARKER in text
        ):
            self.streaming = True
            self._panel().take_acknowledged()

    def stop(self) -> None:
        """Ask the recorder to end the take now; the process still has to exit.

        The stop file lands in the take's own session even after the operator
        moved the Capture selection; without a Simple take in flight (an
        Advanced-mode stop) the currently selected folder stands in.
        """
        try:
            take = self._take
            session = take.session if take is not None else self._current_session()
            self._stop_file(session).write_text("stop", encoding="utf-8")
        except (ValueError, TypeError, OSError):
            self._append_log(STOP_UNWRITABLE.log_line)

    def finish(self, code: int) -> None:
        """Finalize the pending take after its recorder exited ``code``.

        Postcondition: Review is shown only when the take's own session
        reloads with a playable view of this take and its capture record was
        published there; every other outcome is refused with a stable code
        and leaves the panel on Record with REC off. A call with no pending
        take (an Advanced-mode command) does nothing.
        """
        take, self._take = self._take, None
        if take is None:
            return
        panel = self._panel()
        streamed, self.streaming = self.streaming, False
        media = self._media()
        error = self._refusal(code, streamed, take, media)
        if error is not None:
            self._refuse(panel, error)
            return
        assert media is not None  # `_refusal` cleared any missing or moved session
        try:
            save_capture_record(take.session, take.record)
        except (OSError, ValueError, TypeError):
            self._refuse(panel, RECORD_UNPUBLISHED)
            return
        panel.take_finalized(media, self._verdict(take.record))

    def _refusal(
        self,
        code: int,
        streamed: bool,
        take: LaunchedTake,
        media: SessionMedia | None,
    ) -> OperatorError | None:
        """Why this take is not reviewable, or ``None`` when it is."""
        if code != 0:
            return OperatorError(
                "UDCAP-RECORDER-EXIT",
                f"Recording failed: the recorder exited {code}. Press Record to retry.",
            )
        if not streamed:
            return NEVER_ACKNOWLEDGED
        if media is None or media.root != take.session:
            return TAKE_SESSION_MOVED
        playable = {view.view for view in media.views if view.playable is not None}
        if not playable.intersection(take.views):
            return NO_TAKE_RECORDING
        return None

    @staticmethod
    def _verdict(record: CaptureRecord) -> TakeVerdict:
        """The stamp a reviewable take carries, from its capture-time verdict."""
        if record.verdict is CalibrationVerdict.PASS:
            return TakeVerdict.CALIBRATED
        return TakeVerdict.PREVIEW_ONLY

    def open_session(self) -> SessionMedia | None:
        """Read the session once, then resume Simple mode where it belongs.

        The bundle is loaded by the rig's single session path, so Playback and
        resume share one read instead of each opening the folder.
        """
        media = self._refresh_session()
        if media is not None:
            self.resume(media)
        return media

    def resume(self, media: SessionMedia) -> Step | None:
        """Land Simple mode on the step the session's capture record names.

        The record restores the saved plan, cameras and angle choices and is
        read as history only: the next take's calibration stamp comes from the
        evidence this session shows now, and only from evidence whose
        (plan, devices, view) identity is the capture the record describes. A
        stored PASS the current capture does not prove keeps new takes
        preview-only; a stored FAIL is stated as history and never installed
        over the capture. Returns the step landed on, or ``None`` with the
        bounded reason in the banner when the record is missing or invalid.
        """
        panel = self._panel()
        try:
            record = load_capture_record(media.root)
        except (OSError, ValueError) as exc:
            panel.report_error(RESUME_REFUSAL.banner, _resume_details(exc))
            return None
        live = calibration_evidence(media, record.identity)
        live_verdict = resolve_calibration_verdict(live)
        panel.set_calibration_evidence(live, record.identity)
        try:
            landed = panel.resume_capture(record.saved())
        except (ValueError, TypeError, OSError) as exc:
            panel.report_error(RESUME_REFUSAL.banner, _resume_details(exc))
            return None
        report = self._history(record, live_verdict)
        if report is not None:
            panel.report_error(report.banner)
        return landed

    @staticmethod
    def _history(
        record: CaptureRecord, live_verdict: CalibrationVerdict
    ) -> OperatorError | None:
        """The stored verdict the current capture does not support, if any."""
        if record.verdict is live_verdict:
            return None
        if record.verdict is CalibrationVerdict.PASS:
            return STALE_PASS
        if record.verdict is CalibrationVerdict.FAIL:
            return STALE_FAIL
        return None


def _resume_details(exc: Exception) -> str:
    """Bounded detail for a resume refusal: record names, never paths."""
    if isinstance(exc, SimpleStepsError):
        return str(exc)
    return UNREADABLE_RECORD


__all__ = [
    "RECORDER_STREAMING_MARKER",
    "LaunchedTake",
    "OperatorError",
    "SelectionMismatch",
    "SimpleTakeController",
    "TakeRefusal",
    "refusal_for",
]
