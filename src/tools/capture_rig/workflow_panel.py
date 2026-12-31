"""The "Step details" dock: guidance for the workflow's current step (#9845).

Split out of :mod:`.gui` so the tile's widget groups and its controller stay
under the file-size budget. The navigating itself is the
:class:`~.step_rail.StepRail`'s job; this panel sits under the rail in the same
dock and spells out the step the rail marks as current, so the two never show
the same thing twice.
"""

from __future__ import annotations

from PyQt6.QtWidgets import QGroupBox, QTextBrowser, QVBoxLayout, QWidget

from src.shared.python.theme.layout_metrics import LayoutMetrics

from . import workflow


class WorkflowPanel(QGroupBox):
    """The current step's purpose, requirements and instructions."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Step details", parent)
        self.guidance = QTextBrowser()
        self.guidance.setOpenExternalLinks(False)
        self._states: tuple[workflow.StepState, ...] = ()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(
            LayoutMetrics.SPACING_SM,
            LayoutMetrics.SPACING_SM,
            LayoutMetrics.SPACING_SM,
            LayoutMetrics.SPACING_SM,
        )
        layout.addWidget(self.guidance, 1)

    def refresh(self, states: tuple[workflow.StepState, ...]) -> None:
        """Show the guidance for the current step of ``states``.

        Postcondition: :meth:`statuses` reports exactly ``states``.
        """
        self._states = states
        current = workflow.current(states)
        self._show(states.index(current) if current is not None else 0)

    def _show(self, row: int) -> None:
        if not (0 <= row < len(self._states)):
            self.guidance.clear()
            return
        state = self._states[row]
        step = state.step
        html = [f"<h3>{step.title}</h3><p>{step.purpose}</p>"]
        html.append(f"<p><b>Status:</b> {state.status.value}")
        if state.reason:
            html.append(f" &mdash; {state.reason}")
        html.append("</p><p><b>You need</b></p><ul>")
        html.extend(f"<li>{r}</li>" for r in step.requirements)
        html.append("</ul><p><b>Do</b></p><ol>")
        html.extend(f"<li>{s}</li>" for s in step.instructions)
        html.append("</ol>")
        self.guidance.setHtml("".join(html))

    def statuses(self) -> dict[str, workflow.Status]:
        """``{step key: status}`` of every workflow step shown in the panel."""
        return {s.step.key: s.status for s in self._states}


__all__ = ["WorkflowPanel"]
