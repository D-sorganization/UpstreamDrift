"""Every Advanced-mode control explains itself on hover (#16848, P2)."""

from __future__ import annotations

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtWidgets import (  # noqa: E402
    QAbstractButton,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QSlider,
    QSpinBox,
    QWidget,
)

from src.tools.capture_rig import control_tips  # noqa: E402
from src.tools.capture_rig.control_tips import apply_tips  # noqa: E402
from src.tools.capture_rig.gui import CaptureRigWidget  # noqa: E402

pytestmark = pytest.mark.unit

_APP: QApplication | None = None
_INTERACTIVE = (QAbstractButton, QComboBox, QLineEdit, QAbstractSpinBox, QSlider)
_MAPS = (
    control_tips.CAPTURE_TIPS,
    control_tips.PROCESS_TIPS,
    control_tips.MATCH_TIPS,
    control_tips.JOURNEY_TIPS,
    control_tips.OVERLAY_TIPS,
    control_tips.PLAYBACK_TIPS,
    control_tips.BANNER_TIPS,
    control_tips.CHIP_TIPS,
    control_tips.CALIBRATE_TIPS,
    control_tips.SHELL_TIPS,
)


def _app() -> QApplication:
    """The one QApplication, held so it is not collected under a live widget."""
    global _APP
    app = QApplication.instance()
    _APP = app if isinstance(app, QApplication) else QApplication([])
    return _APP


def _owner(widget: QWidget) -> QWidget | None:
    """The nearest ancestor defined by the capture rig, if any."""
    parent = widget.parentWidget()
    while parent is not None:
        if type(parent).__module__.startswith("src.tools.capture_rig"):
            return parent
        parent = parent.parentWidget()
    return None


def _is_qt_internal(widget: QWidget) -> bool:
    # The blank button in a table's corner has no object name before PyQt6 6.12.
    meta = widget.metaObject()
    if meta is not None and meta.className() == "QTableCornerButton":
        return True
    name = widget.objectName()
    if name.startswith("qt_") or name in ("ScrollLeftButton", "ScrollRightButton"):
        return True
    return isinstance(widget.parentWidget(), (QComboBox, QAbstractSpinBox))


def _unexplained(window: QWidget) -> list[str]:
    missing = []
    for widget in window.findChildren(QWidget):
        if not isinstance(widget, _INTERACTIVE) or _is_qt_internal(widget):
            continue
        if widget.toolTip():
            continue
        owner = _owner(widget)
        owner_name = type(owner).__name__ if owner is not None else "?"
        missing.append(f"{owner_name}: {type(widget).__name__} {widget.objectName()}")
    return missing


def test_every_control_in_both_modes_has_a_tooltip() -> None:
    """The audit that found the gaps, kept as the guard against new ones."""
    _app()
    assert _unexplained(CaptureRigWidget()) == []


def _unnamed(window: QWidget) -> list[str]:
    """Controls a screen reader cannot name: no name, row label or worded caption.

    A field without its own name can otherwise be announced as the title of the
    group box around it, or as nothing.
    """
    labelled = [label.buddy() for label in window.findChildren(QLabel)]
    missing = []
    for widget in window.findChildren(QWidget):
        if not isinstance(widget, _INTERACTIVE) or _is_qt_internal(widget):
            continue
        caption = widget.text() if isinstance(widget, QAbstractButton) else ""
        if (
            widget.accessibleName().strip()
            or widget in labelled
            or any(char.isalpha() for char in caption)
        ):
            continue
        missing.append(f"{type(widget.parentWidget()).__name__}: {widget.toolTip()}")
    return missing


def test_every_control_in_both_modes_has_a_name() -> None:
    _app()
    assert _unnamed(CaptureRigWidget()) == []


def test_a_field_is_named_after_its_row() -> None:
    _app()
    capture = CaptureRigWidget().capture
    assert capture.plan_edit.accessibleName() == "Plan file"
    assert capture.session_edit.accessibleName() == "Session folder"
    names = {b.accessibleName() for b in capture.findChildren(QAbstractButton)}
    assert {"Browse for the plan file", "Browse for the session folder"} <= names


def test_a_name_the_control_already_has_is_kept() -> None:
    _app()

    class Panel(QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.own_edit = QLineEdit()
            self.own_edit.setAccessibleName("Its own name")
            QFormLayout(self).addRow("Row", self.own_edit)

    panel = Panel()
    apply_tips(panel, {"own_edit": "Explains the field."})
    assert panel.own_edit.accessibleName() == "Its own name"


def test_every_tooltip_is_a_sentence_not_a_label() -> None:
    for tips in _MAPS:
        for name, text in tips.items():
            assert len(text) >= 40, name
            assert text.endswith("."), name
            assert "  " not in text, name


def test_the_named_controls_carry_exactly_their_entry() -> None:
    _app()
    window = CaptureRigWidget()
    for owner, tips in (
        (window.capture, control_tips.CAPTURE_TIPS),
        (window.process, control_tips.PROCESS_TIPS),
        (window.match, control_tips.MATCH_TIPS),
        (window.journey, control_tips.JOURNEY_TIPS),
    ):
        for name, text in tips.items():
            assert getattr(owner, name).toolTip() == text, name


def test_a_form_row_label_gets_the_same_tooltip_as_its_field() -> None:
    _app()
    window = CaptureRigWidget()
    form = window.process.layout()
    assert isinstance(form, QFormLayout)
    label = form.labelForField(window.process.body_mass_spin)
    assert isinstance(label, QLabel)
    assert label.toolTip() == control_tips.PROCESS_TIPS["body_mass_spin"]


def test_a_richer_existing_tooltip_is_not_overwritten() -> None:
    """The tape-measure guide on the measurements field must survive."""
    _app()
    window = CaptureRigWidget()
    assert "shank" in window.process.measurements_edit.toolTip()

    class Panel(QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.count_spin = QSpinBox(self)
            self.count_spin.setToolTip("kept")

    panel = Panel()
    apply_tips(panel, {"count_spin": "A replacement that must not be applied."})
    assert panel.count_spin.toolTip() == "kept"


def test_estimator_settings_explain_each_option() -> None:
    _app()
    window = CaptureRigWidget()
    fields = [
        field
        for field in window.process.settings.findChildren(QWidget)
        if isinstance(field, _INTERACTIVE) and not _is_qt_internal(field)
    ]
    assert fields
    assert all(field.toolTip() for field in fields)


def test_apply_tips_refuses_a_wrong_name_an_empty_tip_or_a_non_widget() -> None:
    _app()

    class Panel(QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.name_edit = QLineEdit(self)
            self.title = "not a widget"

    panel = Panel()
    with pytest.raises(AttributeError):
        apply_tips(panel, {"missing_edit": "Explains a control that is not there."})
    with pytest.raises(ValueError, match="empty tooltip"):
        apply_tips(panel, {"name_edit": "   "})
    with pytest.raises(TypeError, match="not a widget"):
        apply_tips(panel, {"title": "Explains something that is not a control."})
