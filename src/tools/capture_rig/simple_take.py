"""The Simple-mode take: launch, acknowledgement, finalization, resume (#16850).

``CaptureRigWidget`` owns the recorder process and the session bundle;
:class:`~.simple_panel.SimplePanel` owns the five steps. This module is the
seam between them, holding only the rules the Simple page needs:

* a take starts through the rig's one launch path, and the panel is told why
  when it cannot start;
* REC is lit only by the recorder's own streaming line
  (:data:`RECORDER_STREAMING_MARKER`), never by the click that requested it;
* Review opens only on a session that reloads with a playable recording and
  whose capture record was written;
* a reopened session is resumed through the same load path Playback uses, so
  the bundle is read once.

The rig is reached only through the narrow callables injected below, so this
module never reads through the widget and importing it never pulls in ``gui``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from src.shared.python.core.contracts import require

from .plan_resolver import TakeVerdict
from .simple_panel import SimplePanel, Step
from .simple_steps import (
    CalibrationVerdict,
    CaptureRecord,
    evidence_for_verdict,
    load_capture_record,
    save_capture_record,
)
from .session import SessionMedia

#: ``rig.recorder.record_all`` logs this once every recorder is streaming;
#: it is the recorder's own acknowledgement of a started take, and the only
#: thing allowed to light the Simple REC chip.
RECORDER_STREAMING_MARKER = "recorders streaming after"
BUSY_TEXT = "Cannot record: a command is still running; press Stop first."
NEVER_STREAMED = "the recorder never reported that its cameras were streaming"
NO_PLAYABLE = "its session has no playable recording"
RETRY_SUFFIX = ". Press Record to retry."
RESUME_REFUSAL = "Cannot resume this session"


class SimpleTakeController:
    """Drives one Simple-mode take from Record's request to Review's artefact.

    Invariants: at most one take is pending at a time; ``streaming`` only ever
    becomes true from the recorder's own output line; a take that was not
    acknowledged, exited non-zero or produced nothing playable is reported and
    left on Record, never handed to Review.
    """

    def __init__(
        self,
        *,
        panel: Callable[[], SimplePanel],
        busy: Callable[[], bool],
        launch: Callable[[], None],
        append_log: Callable[[str], None],
        stop_path: Callable[[], Path],
        refresh_session: Callable[[], SessionMedia | None],
        media: Callable[[], SessionMedia | None],
    ) -> None:
        """Bind the panel seam to the rig's recorder and session accessors."""
        self._panel = panel
        self._busy = busy
        self._launch = launch
        self._append_log = append_log
        self._stop_path = stop_path
        self._refresh_session = refresh_session
        self._media = media
        self.pending: CaptureRecord | None = None
        self.streaming = False

    def start(self, plan_id: str) -> None:
        """Ask the rig to launch the take Record resolved to ``plan_id``.

        Precondition: ``plan_id`` is the plan Record selected. REC stays off
        until :meth:`on_output` sees the recorder's own acknowledgement; a
        refusal clears the pending take and reports the reason.
        """
        panel = self._panel()
        if self._busy():
            panel.take_aborted(BUSY_TEXT)
            return
        try:
            record = panel.capture_record()
            require(
                record.plan_id == plan_id,
                "the requested plan is not the selected plan",
                plan_id,
            )
            self.pending, self.streaming = record, False
            self._launch()
        except (ValueError, TypeError, OSError) as exc:
            self.pending = None
            panel.take_aborted(f"Cannot record: {exc}")
            self._append_log(f"cannot record: {exc}\n")

    def on_output(self, text: str) -> None:
        """Watch recorder output; acknowledge a pending take exactly once."""
        if (
            self.pending is not None
            and not self.streaming
            and RECORDER_STREAMING_MARKER in text
        ):
            self.streaming = True
            self._panel().take_acknowledged()

    def stop(self) -> None:
        """Ask the recorder to end the take now; the process still has to exit."""
        try:
            self._stop_path().write_text("stop", encoding="utf-8")
        except (ValueError, OSError) as exc:
            self._append_log(f"cannot stop the take: {exc}\n")

    def finish(self, code: int) -> None:
        """Finalize the pending take after its recorder exited ``code``.

        Postcondition: Review is shown only when the session reloads with a
        playable recording and its capture record was written; every other
        outcome is reported and leaves the panel on Record with REC off. A
        call with no pending take (an Advanced-mode command) does nothing.
        """
        record, self.pending = self.pending, None
        if record is None:
            return
        panel = self._panel()
        media = self._media()
        reason = self._refusal(code, media)
        if reason:
            panel.take_aborted(f"Recording failed: {reason}{RETRY_SUFFIX}")
            return
        assert media is not None  # `_refusal` only clears on a playable session
        try:
            path = save_capture_record(media.root, record)
        except (OSError, ValueError) as exc:
            panel.take_aborted(
                f"Recording finished but its capture record could not be saved: {exc}"
            )
            return
        self._append_log(f"capture record {path}\n")
        panel.take_finalized(media, self._verdict(record))

    def _refusal(self, code: int, media: SessionMedia | None) -> str:
        """Why this take is not reviewable, or ``""`` when it is."""
        if code != 0:
            return f"the recorder exited {code}"
        if not self.streaming:
            return NEVER_STREAMED
        if media is None or not any(view.playable is not None for view in media.views):
            return NO_PLAYABLE
        return ""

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

        The saved verdict is restored *before* navigation, so Record's
        admission rule sees it. Returns the step landed on, or ``None`` with
        the reason in the banner when the record is missing or invalid.
        """
        panel = self._panel()
        try:
            record = load_capture_record(media.root)
        except (OSError, ValueError) as exc:
            panel.report_error(RESUME_REFUSAL, str(exc))
            return None
        try:
            panel.set_calibration_evidence(evidence_for_verdict(record.verdict))
            return panel.resume_capture(record.saved())
        except (ValueError, TypeError, OSError) as exc:
            panel.report_error(RESUME_REFUSAL, str(exc))
            return None


__all__ = ["RECORDER_STREAMING_MARKER", "SimpleTakeController"]
