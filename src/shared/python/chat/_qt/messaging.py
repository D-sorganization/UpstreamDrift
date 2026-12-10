# mypy: ignore-errors
"""Messaging, input affordances, export and session helpers for the chat dock.

Extracted verbatim from ``chat._chat_dock_widget_qt`` (Tools issue #5641) so
the dock module fits UpstreamDrift's 1200-line budget. The mixin carries no
state of its own: it operates on attributes that ``ChatDockWidget.__init__``
sets up, and is only meant to be mixed into that class.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import mimetypes
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PyQt6 import sip
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication, QFileDialog

from shared.python.ui.owned_timer import restart_owned_single_shot

from . import exports as _exports
from . import sessions as _sessions
from .bubbles import ChatMessageBubble

logger = logging.getLogger(__name__)

# Lets the layout settle before scrolling to the newest bubble.
_SCROLL_DEFER_MS = 10
_SCROLL_TIMER_NAME = "chat-scroll-to-bottom"
MAX_ATTACHMENT_BYTES = 10 * 1024 * 1024

# Flip to True when slice 3.3 delivers file_upload server-side (#5727).
FILE_UPLOAD_BACKEND_DELIVERED = False

ATTACHMENT_PENDING_PREFIX = "[Attachment pending:"
ATTACHMENT_REJECTED_PREFIX = "[Attachment not delivered:"
ATTACHMENT_DEDUP_PREFIX = "[Attachment already selected (not delivered):"


def attachment_bubble_implies_accepted(text: str) -> bool:
    """Return True when bubble text claims the backend accepted an upload."""
    return text.startswith("[Uploaded file") or text == "[Captured screenshot]"


def format_attachment_pending_bubble(filename: str) -> str:
    """Return the pending-delivery bubble text for ``filename``."""
    return f"{ATTACHMENT_PENDING_PREFIX} {filename}]"


def format_attachment_deduplicated_bubble(filename: str, *, delivered: bool) -> str:
    """Return the deduplicated bubble text for ``filename``.

    Preconditions: ``filename`` is a non-empty string.
    Postcondition: delivered uploads claim acceptance; undelivered ones do not.
    """
    if delivered:
        return f"[Uploaded file (deduplicated): {filename}]"
    return f"{ATTACHMENT_DEDUP_PREFIX} {filename}]"


def format_attachment_rejection_bubble(filename: str, detail: str) -> str:
    """Return the rejection bubble text for ``filename`` with ``detail``."""
    return f"{ATTACHMENT_REJECTED_PREFIX} {filename}] {detail}"


def format_attachment_accepted_bubble(filename: str) -> str:
    """Return the accepted-upload bubble text for ``filename``."""
    return f"[Uploaded file: {filename}]"


def file_upload_error_detail(detail: str) -> bool:
    """Return True when the backend rejected a file_upload action."""
    return "file_upload" in detail and "Unknown action" in detail


@dataclass(frozen=True)
class AttachmentIntakeEntry:
    """Librarian-compatible intake manifest entry for an attached file."""

    sha256: str
    filename: str
    size_bytes: int
    mime_type: str
    path: str


@dataclass(frozen=True)
class ActionChipModel:
    """Structured tool execution / confirmation card in the conversation stream."""

    action_id: str
    name: str
    status: str
    summary: str
    requires_confirmation: bool = False


def compute_attachment_intake(
    path: Path, max_bytes: int = MAX_ATTACHMENT_BYTES
) -> tuple[AttachmentIntakeEntry, bytes]:
    """Read, validate, and hash an attached file for the Librarian intake manifest."""
    if not path.exists() or not path.is_file():
        raise ValueError(f"Attachment does not exist or is not a file: {path}")
    data = path.read_bytes()
    if not data:
        raise ValueError(f"Attachment is empty: {path.name}")
    if len(data) > max_bytes:
        raise ValueError(f"Attachment {path.name} exceeds limit ({max_bytes} bytes)")
    mime, _ = mimetypes.guess_type(path.name)
    entry = AttachmentIntakeEntry(
        sha256=hashlib.sha256(data).hexdigest(),
        filename=path.name,
        size_bytes=len(data),
        mime_type=mime or "application/octet-stream",
        path=str(path.resolve()),
    )
    return entry, data


def format_action_chip_text(chip: ActionChipModel) -> str:
    """Format an ActionChipModel into a structured chat stream representation."""
    if not chip.name or not chip.status:
        raise ValueError("ActionChipModel requires non-empty name and status")
    badge = "CONFIRM REQUIRED" if chip.requires_confirmation else chip.status.upper()
    return f"[ActionChip {badge}: {chip.name}#{chip.action_id}] {chip.summary}"


class MessagingMixin:
    """Messaging, input affordances, export and session helpers for the chat dock."""

    # ── Input affordances ───────────────────────────────────────────

    def _pending_attachment_bubbles(
        self,
    ) -> list[tuple[str, str, ChatMessageBubble]]:
        pending = getattr(self, "_attachment_bubbles_pending_delivery", None)
        if pending is None:
            pending = []
            self._attachment_bubbles_pending_delivery = pending
        return pending

    def _track_pending_attachment_bubble(
        self, sha256: str | None, filename: str, bubble: ChatMessageBubble
    ) -> None:
        if FILE_UPLOAD_BACKEND_DELIVERED:
            return
        self._pending_attachment_bubbles().append((sha256, filename, bubble))

    def _apply_file_upload_rejection(self, detail: str) -> bool:
        """Update pending attachment bubbles when the backend rejects file_upload."""
        if FILE_UPLOAD_BACKEND_DELIVERED:
            return False
        if not file_upload_error_detail(detail):
            return False
        pending = self._pending_attachment_bubbles()
        if not pending:
            return False
        manifest = getattr(self, "_attachment_manifest_by_sha", None)
        while pending:
            sha256, filename, bubble = pending.pop(0)
            # A rejected upload was never delivered: forget it so the same
            # file is resent instead of being reported as deduplicated.
            if sha256 is not None and manifest is not None:
                manifest.pop(sha256, None)
            bubble.set_content(format_attachment_rejection_bubble(filename, detail))
        return True

    def _ingest_attachment_path(
        self, path: Path, max_bytes: int = MAX_ATTACHMENT_BYTES
    ) -> tuple[AttachmentIntakeEntry, bool]:
        entry, data = compute_attachment_intake(path, max_bytes=max_bytes)
        manifest = getattr(self, "_attachment_manifest_by_sha", None)
        if manifest is None:
            manifest = {}
            self._attachment_manifest_by_sha = manifest
        is_dup = entry.sha256 in manifest
        if not is_dup:
            b64 = base64.b64encode(data).decode("ascii")
            self._send_ws(
                {
                    "action": "file_upload",
                    "filename": entry.filename,
                    "sha256": entry.sha256,
                    "content": b64,
                }
            )
            manifest[entry.sha256] = asdict(entry)
            if FILE_UPLOAD_BACKEND_DELIVERED:
                accepted = format_attachment_accepted_bubble(entry.filename)
                self._add_bubble("user", accepted)
            else:
                bubble = self._add_bubble(
                    "user", format_attachment_pending_bubble(entry.filename)
                )
                self._track_pending_attachment_bubble(
                    entry.sha256, entry.filename, bubble
                )
        else:
            text = format_attachment_deduplicated_bubble(
                entry.filename, delivered=FILE_UPLOAD_BACKEND_DELIVERED
            )
            self._add_bubble("user", text)
        return entry, is_dup

    def attachment_manifest(self) -> list[dict[str, Any]]:
        """Return copies of the intake manifest entries keyed by SHA-256."""
        return list(getattr(self, "_attachment_manifest_by_sha", {}).values())

    def add_action_chip(self, chip: ActionChipModel) -> ChatMessageBubble:
        """Add ``chip`` as an assistant bubble and return the bubble."""
        return self._add_bubble("assistant", format_action_chip_text(chip))

    def _on_upload(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Attach File", "", "All Files (*)"
        )
        if file_path:
            try:
                self._ingest_attachment_path(Path(file_path))
            except (OSError, ValueError) as exc:
                self._status_label.setText(f"Upload failed: {exc}")

    def _on_screenshot(self) -> None:
        from typing import cast as _cast

        app = QApplication.instance()
        if not app:
            return
        parent = self.parentWidget()
        screen = _cast("QApplication", app).primaryScreen()
        if not screen:
            return
        pixmap = parent.grab() if parent else screen.grabWindow(0)  # type: ignore[arg-type]
        from PyQt6.QtCore import QBuffer, QByteArray, QIODevice

        ba = QByteArray()
        buffer = QBuffer(ba)
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        pixmap.save(buffer, "PNG")
        b64 = base64.b64encode(ba.data()).decode("ascii")
        filename = "screenshot.png"
        self._send_ws({"action": "file_upload", "filename": filename, "content": b64})
        if FILE_UPLOAD_BACKEND_DELIVERED:
            self._add_bubble("user", "[Captured screenshot]")
        else:
            pending_text = format_attachment_pending_bubble(filename)
            bubble = self._add_bubble("user", pending_text)
            self._track_pending_attachment_bubble(None, filename, bubble)

    def _on_mic_toggle(self) -> None:
        if self._voice_manager.is_recording:
            self._voice_manager.stop()
            self._mic_btn.setText("\U0001f3a4")
            self._mic_btn.setToolTip("Voice input (Ctrl+Shift+V)")
        else:
            self._voice_manager.start()
            self._mic_btn.setText("[REC]")
            self._mic_btn.setToolTip("Recording... click to stop (Ctrl+Shift+V)")
            self._status_label.setText("Listening...")

    def _on_voice_transcription(self, text: str) -> None:
        self._mic_btn.setText("\U0001f3a4")
        self._mic_btn.setToolTip("Voice input (Ctrl+Shift+V)")
        cursor = self._input_edit.textCursor()
        cursor.insertText(text)
        self._input_edit.setTextCursor(cursor)
        self._status_label.setText("Transcription complete")

    def _on_voice_error(self, message: str) -> None:
        self._mic_btn.setText("\U0001f3a4")
        self._mic_btn.setToolTip("Voice input (Ctrl+Shift+V)")
        self._status_label.setText(f"Voice: {message}")

    # ── Messaging helpers ───────────────────────────────────────────

    def _send_ws(self, payload: dict) -> None:
        if self._socket and self._socket.isValid():
            self._socket.sendTextMessage(json.dumps(payload))

    def _format_agent_label(self) -> str:
        """Return the human-readable label for the current AI agent.

        Format: ``Agent (<model>)`` when the active model name is known,
        falling back to ``Agent (<provider>)`` when only the provider id
        is set, and finally to plain ``Agent`` when neither is populated.
        Centralised here so the bubble factory, header chrome, and any
        future call sites (e.g. status pill, tooltips) share one source
        of truth — DRY.

        DbC postcondition: returned string is non-empty.
        """
        model = (self._current_model or "").strip()
        provider = (self._current_provider or "").strip()
        if model:
            return f"Agent ({model})"
        if provider:
            return f"Agent ({provider})"
        return "Agent"

    def _add_bubble(self, role: str, content: str) -> ChatMessageBubble:
        """Add a message bubble to the scroll area.

        Assistant bubbles get an ``"Agent (<model>)"`` label sourced from
        the active provider/model state so users can tell which model
        produced each turn (e.g. ``Agent (llama3.1:8b)``,
        ``Agent (gpt-4o)``). User bubbles always show ``"You"``.
        """
        if role is None:
            raise ValueError("role must be provided")
        bubble = ChatMessageBubble(
            role,
            content,
            accent_color=self._accent_color,
            theme_provider=self._theme_provider,
            agent_label=self._format_agent_label() if role != "user" else None,
        )
        count = self._message_layout.count()
        self._message_layout.insertWidget(count - 1, bubble)
        self._scroll_to_bottom()
        return bubble

    def _populate_history(self, messages: list[dict]) -> None:
        """Clear and rebuild message bubbles from history."""
        if messages is None:
            raise ValueError("messages must be provided")
        while self._message_layout.count() > 1:
            item = self._message_layout.takeAt(0)
            if item:
                w = item.widget()
                if w:
                    w.deleteLater()
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role in ("user", "assistant"):
                self._add_bubble(role, content)

    def _scroll_to_bottom(self) -> None:
        scroll_area = self._scroll_area

        def scroll_now() -> None:
            scrollbar = scroll_area.verticalScrollBar()
            if scrollbar is not None:
                scrollbar.setValue(scrollbar.maximum())

        # Scroll-area-owned so a deferred scroll never touches a deleted
        # dock (Tools #5667). One named timer is restarted per request, so
        # loading a long history queues a single scroll, not one per bubble.
        restart_owned_single_shot(
            scroll_area, _SCROLL_DEFER_MS, scroll_now, name=_SCROLL_TIMER_NAME
        )

    def _stop_scroll_timer(self) -> None:
        """Cancel a pending deferred scroll (called when the dock closes).

        A closing dock must not run Qt layout work from a timer that fires
        mid-teardown (Tools #5672). Safe if the scroll area is already gone.
        """
        scroll_area = getattr(self, "_scroll_area", None)
        if scroll_area is None or sip.isdeleted(scroll_area):
            return
        for timer in scroll_area.findChildren(QTimer, _SCROLL_TIMER_NAME):
            timer.stop()

    # ── Export / condense (Tools issues #2735, #2736) ───────────────

    def _get_thread_markdown(self) -> str:
        return _exports.get_thread_markdown(self)

    def _copy_entire_thread(self) -> None:
        _exports.copy_entire_thread(self)

    def _export_to_markdown(self) -> None:
        """Backwards-compat shim retained for older history-browser code paths."""
        self._export_thread("markdown", "Markdown Files (*.md)", ".md")

    def _export_thread(self, fmt: str, file_filter: str, suffix: str) -> None:
        _exports.export_thread(self, fmt, file_filter, suffix)

    def _condense_thread(self) -> None:
        """Legacy server-side condense; retained for back-compat."""
        self._status_label.setText("Condensing thread...")
        self._send_ws({"action": "condense", "app_context": self._app_context})

    def _build_session_snapshot(self) -> Any:
        return _exports.build_session_snapshot(self)

    def _run_condense_local(self, strategy: str) -> None:
        _exports.run_condense_local(self, strategy)

    def _refresh_token_indicator(self) -> None:
        _exports.refresh_token_indicator(self)

    def _request_review(self) -> None:
        self._status_label.setText("Review requested...")
        self._send_ws({"action": "request_review", "provider": "openai"})

    # ── Conversation management (Tools issue #2872) ─────────────────

    def _resolve_use_session_target(self, target: str) -> str | None:
        return _sessions.resolve_use_session_target(self, target)

    def _handle_use_session(self, target: str) -> None:
        sid = self._resolve_use_session_target(target)
        if sid is None:
            self._add_bubble("assistant", f"No matching session for '{target}'.")
            return
        self._add_context_session(sid)

    def _add_context_session(self, session_id: str) -> None:
        _sessions.add_context_session(self, session_id)

    def _remove_context_session(self, session_id: str) -> None:
        _sessions.remove_context_session(self, session_id)

    def breadcrumb_labels(self) -> list[str]:
        """Return the labels for the active context-session breadcrumb."""
        return _sessions.breadcrumb_labels(self)

    def _refresh_breadcrumb(self) -> None:
        _sessions.refresh_breadcrumb(self)
