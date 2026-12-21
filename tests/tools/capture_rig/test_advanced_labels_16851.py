"""Advanced mode shows plain labels and tooltips for its jargon (#16851)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtCore import QSettings  # noqa: E402
from PyQt6.QtWidgets import QApplication, QFormLayout, QLabel  # noqa: E402

from src.tools.capture_rig import advanced_labels, workflow  # noqa: E402
from src.tools.capture_rig.exposure_and_labels import (  # noqa: E402
    REQUIRED_JARGON_KEYS,
    load_advanced_label_catalog,
)
from src.tools.capture_rig.gui import CapturePanel, CaptureRigWidget  # noqa: E402

pytestmark = pytest.mark.unit

RENAMED_BUTTONS = {
    "plan_check": "Check Camera Assignments",
    "proxy": "Make Preview Clips",
    "ingest": "Detect Poses",
    "reconstruct": "Build 3-D Motion",
    "kinetics": "Joint Torques",
}
OLD_BUTTON_TEXT = ("Plan check", "Proxies", "Ingest", "Reconstruct", "Kinetics")


_APP: QApplication | None = None


def _app() -> QApplication:
    """The one QApplication, held so it is not collected under a live widget."""
    global _APP
    app = QApplication.instance()
    _APP = app if isinstance(app, QApplication) else QApplication([])
    return _APP


def _settings(tmp_path: Path) -> QSettings:
    return QSettings(str(tmp_path / "rig.ini"), QSettings.Format.IniFormat)


def _form_rows(panel: CapturePanel) -> dict[str, tuple[str, str]]:
    """Row label text -> (label tooltip, field tooltip)."""
    form = panel.layout()
    assert isinstance(form, QFormLayout)
    rows: dict[str, tuple[str, str]] = {}
    for index in range(form.rowCount()):
        label_item = form.itemAt(index, QFormLayout.ItemRole.LabelRole)
        field_item = form.itemAt(index, QFormLayout.ItemRole.FieldRole)
        if label_item is None or field_item is None:
            continue
        label, field = label_item.widget(), field_item.widget()
        if isinstance(label, QLabel) and field is not None:
            rows[label.text()] = (label.toolTip(), field.toolTip())
    return rows


# -- the catalog says what the controls really do ------------------------------


def test_every_jargon_term_has_a_plain_label_and_an_explanation() -> None:
    for term in REQUIRED_JARGON_KEYS:
        assert advanced_labels.plain(term)
        assert advanced_labels.plain(term).casefold() != term.casefold()
        assert len(advanced_labels.tip(term)) >= 25


def test_no_tooltip_promises_units_the_rig_was_never_measured_for() -> None:
    """Shutter and gain are driver steps; saying ms or dB would be a guess."""
    for text in (
        advanced_labels.tip("gain"),
        advanced_labels.tip("auto_exposure"),
        advanced_labels.EXPOSURE_TIP,
    ):
        assert "driver's own steps" in text
    assert "dB" not in advanced_labels.plain("gain")
    assert "not dB" in advanced_labels.tip("gain")
    assert "not ms" in advanced_labels.EXPOSURE_TIP


def test_the_mode_entry_describes_the_capture_mode_not_the_app_mode() -> None:
    entry = load_advanced_label_catalog().resolve("mode")
    assert "frames per second" in entry.tooltip
    assert "Simple" not in entry.tooltip


def test_unknown_terms_are_refused() -> None:
    with pytest.raises(Exception, match="unknown Advanced label key"):
        advanced_labels.plain("shutter")


# -- action buttons ------------------------------------------------------------


def test_plain_actions_renames_only_the_jargon_and_keeps_the_order() -> None:
    given = (("plan_check", "Plan check"), ("record", "Record"), ("ingest", "Ingest"))
    assert advanced_labels.plain_actions(given) == (
        ("plan_check", "Check Camera Assignments"),
        ("record", "Record"),
        ("ingest", "Detect Poses"),
    )


def test_a_blocked_button_still_says_why_before_what_it_does() -> None:
    assert advanced_labels.action_tip("ingest", {"ingest": "record first"}) == (
        "record first"
    )
    assert advanced_labels.action_tip("ingest", {}) == advanced_labels.tip("ingest")
    assert advanced_labels.action_tip("record", {}) == ""


def test_the_advanced_window_shows_the_plain_button_labels() -> None:
    _app()
    widget = CaptureRigWidget()
    try:
        for action, text in RENAMED_BUTTONS.items():
            assert widget.buttons[action].text() == text
        shown = {button.text() for button in widget.buttons.values()}
        assert shown.isdisjoint(OLD_BUTTON_TEXT)
        assert set(widget.buttons) == {key for key, _ in CaptureRigWidget._ACTIONS}
    finally:
        widget.close()


def test_every_renamed_button_has_a_tooltip() -> None:
    _app()
    widget = CaptureRigWidget()
    try:
        for action in RENAMED_BUTTONS:
            assert widget.buttons[action].toolTip()
    finally:
        widget.close()


def test_the_result_tabs_read_plainly_and_explain_themselves() -> None:
    _app()
    widget = CaptureRigWidget()
    try:
        tabs = widget.results
        titles = {tabs.tabText(i): tabs.tabToolTip(i) for i in range(tabs.count())}
        assert titles["Joint Torques"] == advanced_labels.tip("kinetics")
        assert titles["Audit Trail"] == advanced_labels.tip("provenance")
        assert "Kinetics" not in titles
        assert "Provenance" not in titles
    finally:
        widget.close()


# -- the capture form ----------------------------------------------------------


def test_the_capture_form_shows_plain_labels_with_matching_tooltips(
    tmp_path: Path,
) -> None:
    _app()
    panel = CapturePanel(settings=_settings(tmp_path))
    rows = _form_rows(panel)
    for old in ("Mode", "Views", "Exposure", "Gain", "Auto-exposure"):
        assert old not in rows
    for term in ("mode", "views", "gain", "auto_exposure"):
        label_tip, field_tip = rows[advanced_labels.plain(term)]
        assert label_tip == field_tip == advanced_labels.tip(term)
    assert rows[advanced_labels.EXPOSURE_LABEL] == (
        advanced_labels.EXPOSURE_TIP,
        advanced_labels.EXPOSURE_TIP,
    )


def test_the_capture_form_still_drives_the_same_controls(tmp_path: Path) -> None:
    """Renaming the rows must not change what the panel sends to the commands."""
    _app()
    panel = CapturePanel(settings=_settings(tmp_path))
    panel.plan_edit.setText(str(tmp_path / "plan.json"))
    panel.views_edit.setText("cam_b, cam_c")
    panel.exposure_edit.setText("-6")
    panel.gain_edit.setText("12")
    selection = panel.selection()
    assert selection.views == ("cam_b", "cam_c")
    assert selection.controls.exposure == -6.0
    assert selection.controls.gain == 12.0


# -- the guidance text names the buttons the operator can see ------------------


def test_the_workflow_guide_names_the_buttons_as_they_now_read() -> None:
    text = " ".join(line for step in workflow.STEPS for line in step.instructions)
    for old in OLD_BUTTON_TEXT:
        assert f"*{old}*" not in text
    for new in RENAMED_BUTTONS.values():
        assert f"*{new}*" in text
