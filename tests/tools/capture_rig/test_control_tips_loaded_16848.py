"""Hover help on what the first pass missed: rows, loaded checkboxes, readers (#16848)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtWidgets import (  # noqa: E402
    QApplication,
    QCheckBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QWidget,
)

from src.tools.capture_rig import control_tips  # noqa: E402
from src.tools.capture_rig.control_tips import apply_tips, explain  # noqa: E402
from src.tools.capture_rig.gui import CaptureRigWidget  # noqa: E402
from src.tools.capture_rig.match_panel import MatchPanel  # noqa: E402
from src.tools.capture_rig.overlay_box import VariantOverlayBox  # noqa: E402
from src.tools.capture_rig.session import (  # noqa: E402
    SessionMedia,
    VariantMedia,
    ViewMedia,
)

pytestmark = [pytest.mark.unit, pytest.mark.ui]

_APP = QApplication.instance() or QApplication([])


def _loaded(root: Path) -> SessionMedia:
    """Two camera angles and one match that has a reconstruction to draw."""
    return SessionMedia(
        root=root,
        plan_name="p",
        views=tuple(
            ViewMedia(name, name, None, None, None, 60.0) for name in ("dtl", "face")
        ),
        swing_summary=None,
        reconstruction=None,
        problems=(),
        variants=(
            VariantMedia(
                "pair", ("dtl", "face"), "observations", {}, root, True, False
            ),
        ),
    )


def _row_label(panel: QWidget, text: str) -> QLabel:
    labels = [w for w in panel.findChildren(QLabel) if w.text() == text]
    assert len(labels) == 1, text
    return labels[0]


def test_checkboxes_created_by_a_session_explain_themselves(tmp_path: Path) -> None:
    match, overlay = MatchPanel(), VariantOverlayBox()
    match.load(_loaded(tmp_path))
    overlay.load(_loaded(tmp_path))
    assert set(match.view_checks) == {"dtl", "face"}
    assert {c.toolTip() for c in match.view_checks.values()} == {control_tips.VIEW_TIP}
    pair = next(c for c in overlay.findChildren(QCheckBox) if c.text() == "pair")
    assert pair.toolTip() == control_tips.VARIANT_TIP
    bare = [c.text() for c in overlay.findChildren(QCheckBox) if not c.toolTip()]
    assert bare == []


def test_rows_that_hold_more_than_one_control_have_an_explained_label() -> None:
    window = CaptureRigWidget()
    capture, match = window.capture, window.match
    for text, owner, expected in (
        ("Plan file", capture, control_tips.CAPTURE_TIPS["plan_edit"]),
        ("Session folder", capture, control_tips.CAPTURE_TIPS["session_edit"]),
        ("Source", match, control_tips.SOURCE_TIP),
        ("Views", match, control_tips.VIEW_TIP),
    ):
        assert _row_label(owner, text).toolTip() == expected, text


def test_a_nested_panel_does_not_label_the_row_that_holds_it() -> None:
    """Only a plain wrapper is stepped through; a panel's own controls are not
    the subject of the outer row."""

    class Inner(QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.name_edit = QLineEdit(self)

    outer = QWidget()
    form = QFormLayout(outer)
    inner = Inner()
    form.addRow("Inner", inner)
    apply_tips(inner, {"name_edit": "Explains the inner field and nothing else."})
    label = form.labelForField(inner)
    assert label is not None and label.toolTip() == ""


def test_a_screen_reader_gets_the_same_words_as_the_tooltip() -> None:
    window = CaptureRigWidget()
    for owner, tips in (
        (window.capture, control_tips.CAPTURE_TIPS),
        (window.process, control_tips.PROCESS_TIPS),
        (window.match, control_tips.MATCH_TIPS),
    ):
        for name in tips:
            widget = getattr(owner, name)
            assert widget.accessibleDescription() == widget.toolTip(), name


def test_explain_keeps_existing_words_and_refuses_blank_text() -> None:
    field = QLineEdit()
    field.setAccessibleDescription("kept")
    explain(field, "Shown on hover.")
    assert (field.toolTip(), field.accessibleDescription()) == (
        "Shown on hover.",
        "kept",
    )
    richer = QLineEdit()
    richer.setToolTip("A longer guide the panel wrote.")
    explain(richer, "Shown on hover.")
    assert richer.accessibleDescription() == "A longer guide the panel wrote."
    with pytest.raises(ValueError, match="empty tooltip"):
        explain(QLineEdit(), "  ")
