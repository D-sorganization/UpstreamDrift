"""Make a settings form fit a narrow pane instead of scrolling sideways (#16848)."""

from __future__ import annotations

from PyQt6.QtWidgets import QComboBox, QFormLayout, QLabel

from src.shared.python.core.contracts import require

#: Characters a drop-down always shows; the open list shows each entry whole.
MIN_COMBO_CHARS = 8


def narrow_combo(combo: QComboBox) -> None:
    """Stop ``combo``'s longest entry from setting the width of its pane."""
    combo.setMinimumContentsLength(MIN_COMBO_CHARS)
    combo.setSizeAdjustPolicy(
        QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
    )


def narrow_form(form: QFormLayout) -> None:
    """Let ``form`` be as narrow as its widest single control.

    Every field sits under its label at the full width of the pane, and long
    labels wrap. Call it once every row has been added.
    Precondition: ``form`` has rows.
    """
    require(form.rowCount() > 0, "add the form's rows first")
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    for row in range(form.rowCount()):
        for role in (QFormLayout.ItemRole.LabelRole, QFormLayout.ItemRole.FieldRole):
            item = form.itemAt(row, role)
            widget = item.widget() if item is not None else None
            if isinstance(widget, QLabel):
                widget.setWordWrap(True)
            elif isinstance(widget, QComboBox):
                narrow_combo(widget)
