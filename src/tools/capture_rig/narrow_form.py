"""Make a settings form fit a narrow pane instead of scrolling sideways (#16848)."""

from __future__ import annotations

from PyQt6.QtCore import QEvent, QObject, QRect, Qt
from PyQt6.QtWidgets import QComboBox, QFormLayout, QLabel, QWidget

from src.shared.python.core.contracts import require

#: Characters a drop-down always shows; the open list shows each entry whole.
MIN_COMBO_CHARS = 8


class _WholeLabels(QObject):
    """Keeps every wrapped label of one form tall enough for all its lines.

    A tab widget asks its page for one size, whatever the width, so it never
    learns that wrapped labels need more height and squashes the rows. A minimum
    height on the label does reach it.
    """

    def __init__(self, host: QWidget, labels: list[QLabel]) -> None:
        super().__init__(host)
        self._host = host
        self._labels = labels
        for watched in (host, *labels):
            watched.installEventFilter(self)

    def eventFilter(self, watched: QObject | None, event: QEvent | None) -> bool:
        """Refit a label that changed width, or all of them after a new text."""
        kind = event.type() if event is not None else None
        if kind == QEvent.Type.Resize and isinstance(watched, QLabel):
            self._fit(watched)
        elif kind == QEvent.Type.LayoutRequest and watched is self._host:
            for label in self._labels:
                self._fit(label)
        return False

    @staticmethod
    def _fit(label: QLabel) -> None:
        # Not heightForWidth: it never goes below the minimum set last time.
        inner = label.contentsRect()
        lines = label.fontMetrics().boundingRect(
            QRect(0, 0, inner.width(), 0), Qt.TextFlag.TextWordWrap, label.text()
        )
        needed = lines.height() + label.height() - inner.height()
        if needed != label.minimumHeight():
            label.setMinimumHeight(needed)


def narrow_combo(combo: QComboBox) -> None:
    """Stop ``combo``'s longest entry from setting the width of its pane."""
    combo.setMinimumContentsLength(MIN_COMBO_CHARS)
    combo.setSizeAdjustPolicy(
        QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
    )


def narrow_form(form: QFormLayout) -> None:
    """Let ``form`` be as narrow as its widest single control.

    Every field sits under its label at the full width of the pane, and long
    labels wrap and keep room for every line. Call it once every row has been
    added.
    Precondition: ``form`` has rows.
    """
    require(form.rowCount() > 0, "add the form's rows first")
    labels: list[QLabel] = []
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    for row in range(form.rowCount()):
        for role in (QFormLayout.ItemRole.LabelRole, QFormLayout.ItemRole.FieldRole):
            item = form.itemAt(row, role)
            widget = item.widget() if item is not None else None
            if isinstance(widget, QLabel):
                widget.setWordWrap(True)
                labels.append(widget)
            elif isinstance(widget, QComboBox):
                narrow_combo(widget)
    host = form.parentWidget()
    if host is not None:
        _WholeLabels(host, labels)
