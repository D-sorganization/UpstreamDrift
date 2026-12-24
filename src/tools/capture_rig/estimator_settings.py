"""Per-estimator settings forms for the Capture Rig Process panel.

Moved out of :mod:`.gui` (which re-exports :class:`EstimatorSettings`) to keep
that module inside the file-size budget.
"""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QLineEdit,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .commands import ESTIMATOR_OPTIONS, OptionSpec
from .control_tips import explain
from .narrow_form import narrow_form
from .wrap_button import WrapCheckBox


def option_title(spec: OptionSpec) -> str:
    """``min_peak`` as an operator reads it: ``Min peak``."""
    return spec.name.replace("_", " ").capitalize()


class EstimatorSettings(QWidget):
    """One form per estimator built from :data:`ESTIMATOR_OPTIONS`."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._fields: dict[str, dict[str, QWidget]] = {}
        self._forms: dict[str, QWidget] = {}
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        for name, specs in ESTIMATOR_OPTIONS.items():
            form_widget = QWidget()
            form = QFormLayout(form_widget)
            form.setContentsMargins(0, 0, 0, 0)
            self._fields[name] = {}
            for spec in specs:
                field = self._field(spec)
                tip = f"{spec.help} ({spec.name})"  # the name the detector knows
                self._fields[name][spec.name] = field
                title = option_title(spec)
                if isinstance(field, QCheckBox):
                    field.setText(title)
                    form.addRow(field)
                else:
                    form.addRow(title, field)
                    label = form.labelForField(field)
                    if label is not None:
                        explain(label, tip)
                explain(field, tip)
            if specs:
                narrow_form(form)
            form_widget.hide()
            self._forms[name] = form_widget
            self._layout.addWidget(form_widget)

    @staticmethod
    def _field(spec: OptionSpec) -> QWidget:
        if spec.kind == "bool":
            box = WrapCheckBox()
            box.setChecked(bool(spec.default))
            return box
        if spec.kind == "int":
            spin = QSpinBox()
            spin.setRange(int(spec.minimum or 0), int(spec.maximum or 10_000))
            spin.setValue(int(spec.default))
            return spin
        if spec.kind == "float":
            dspin = QDoubleSpinBox()
            dspin.setDecimals(3)
            dspin.setSingleStep(0.05)
            dspin.setRange(float(spec.minimum or 0.0), float(spec.maximum or 1e6))
            dspin.setValue(float(spec.default))
            return dspin
        return QLineEdit(str(spec.default))

    def show_for(self, estimator: str) -> None:
        """Show only ``estimator``'s settings form (none for one without a form)."""
        for name, form in self._forms.items():
            form.setVisible(name == estimator)

    def values(self, estimator: str) -> dict[str, float | int | bool | str]:
        """The current settings for ``estimator`` (empty for one without a form)."""
        out: dict[str, float | int | bool | str] = {}
        for key, field in self._fields.get(estimator, {}).items():
            if isinstance(field, QCheckBox):
                out[key] = field.isChecked()
            elif isinstance(field, QSpinBox):
                out[key] = int(field.value())
            elif isinstance(field, QDoubleSpinBox):
                out[key] = float(field.value())
            elif isinstance(field, QLineEdit):
                out[key] = field.text().strip()
        return out
