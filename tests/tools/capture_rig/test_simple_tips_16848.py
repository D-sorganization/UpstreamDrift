"""Hover help for Simple mode, including rows made per camera (#16848)."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtWidgets import (  # noqa: E402
    QAbstractButton,
    QApplication,
    QCheckBox,
    QComboBox,
    QTableWidget,
    QWidget,
)

from src.tools.capture_rig import control_tips  # noqa: E402
from src.tools.capture_rig.simple_panel import (  # noqa: E402
    AssignStep,
    CalibrateStep,
    ErrorBanner,
    ModeShell,
    Step,
)
from src.tools.capture_rig.gui import CaptureRigWidget  # noqa: E402
from src.tools.capture_rig.simple_steps import (  # noqa: E402
    load_simple_steps_settings,
)
from src.tools.capture_rig.plan_resolver import PlanResolution  # noqa: E402
from src.tools.capture_rig.simple_steps import RecordStep  # noqa: E402
from tests.tools.capture_rig.test_control_tips_16848 import (  # noqa: E402
    _INTERACTIVE,
    _is_qt_internal,
)

pytestmark = pytest.mark.unit

_APP: QApplication | None = None


@pytest.fixture(autouse=True)
def _app() -> None:
    """Hold the one QApplication so it outlives every widget here."""
    global _APP
    app = QApplication.instance()
    _APP = app if isinstance(app, QApplication) else QApplication([])


def _assert_explains(widget: QWidget, text: str) -> None:
    assert widget.toolTip() == text
    assert widget.accessibleDescription() == text


def test_each_step_button_says_what_the_step_is_for() -> None:
    shell = CaptureRigWidget().findChild(ModeShell)
    assert shell is not None
    buttons = shell.simple.step_buttons
    assert len(control_tips.STEP_TIPS) == len(Step)
    for step, text in zip(Step, control_tips.STEP_TIPS, strict=True):
        _assert_explains(buttons[step], text)
    _assert_explains(shell.toggle, control_tips.SHELL_TIPS["toggle"])
    _assert_explains(shell.simple.connect_button, control_tips.CONNECT_TIP)


def test_rows_made_for_each_camera_explain_themselves_on_every_visit() -> None:
    step = AssignStep(load_simple_steps_settings())
    for views in (["cam_a"], ["cam_a", "cam_b"]):
        step.set_cameras(views)
        for view in views:
            combo, check = step._row(view)
            assert isinstance(combo, QComboBox)
            assert isinstance(check, QCheckBox)
            _assert_explains(combo, control_tips.ANGLE_TIP)
            _assert_explains(check, control_tips.AUTO_EXPOSURE_TIP)
            assert view in combo.accessibleName()
            assert view in check.accessibleName()


def test_the_exposure_tip_does_not_promise_what_recording_ignores() -> None:
    """Step 2's toggle is not sent to the recorder; the help must say so."""
    assert "not used when recording" in control_tips.AUTO_EXPOSURE_TIP


def test_banner_and_calibration_controls_are_explained() -> None:
    banner = ErrorBanner()
    for name, text in control_tips.BANNER_TIPS.items():
        _assert_explains(getattr(banner, name), text)
    step = CalibrateStep(load_simple_steps_settings())
    for name, text in control_tips.CALIBRATE_TIPS.items():
        _assert_explains(getattr(step, name), text)


def test_an_unnamed_table_corner_button_is_not_audited() -> None:
    """Older PyQt6 leaves the corner button's object name empty."""
    table = QTableWidget(1, 1)
    corner = next(
        child
        for child in table.findChildren(QWidget)
        if child.metaObject().className() == "QTableCornerButton"
    )
    corner.setObjectName("")
    assert _is_qt_internal(corner)


def test_every_simple_control_tells_a_screen_reader_what_it_shows_on_hover() -> None:
    """A tooltip alone is not enough, and an input also needs a name."""
    window = CaptureRigWidget()
    shell = window.findChild(ModeShell)
    assert shell is not None
    controls = [
        child
        for child in (shell.toggle, *shell.simple.findChildren(QWidget))
        if isinstance(child, _INTERACTIVE) and not _is_qt_internal(child)
    ]
    assert len(controls) > 20  # Record, Review and the playback row are included
    silent = [
        f"{type(c.parentWidget()).__name__}: {type(c).__name__} {c.toolTip()!r}"
        for c in controls
        if not c.toolTip() or c.accessibleDescription() != c.toolTip()
    ]
    assert silent == []
    unnamed = [
        f"{type(c.parentWidget()).__name__}: {type(c).__name__} {c.toolTip()!r}"
        for c in controls
        if not isinstance(c, QAbstractButton) and not c.accessibleName()
    ]
    assert unnamed == []
    symbols = [
        c.text()
        for c in controls
        if isinstance(c, QAbstractButton)
        and not any(ch.isalpha() for ch in c.text())
        and not c.accessibleName()
    ]
    assert symbols == []
    verdict = shell.simple.chips.hud.verdict
    assert verdict.toolTip() and verdict.accessibleDescription() == verdict.toolTip()
    detail = shell.simple.banner.detail_view
    assert detail.accessibleName() and detail.accessibleDescription()


def test_the_record_step_description_follows_its_changing_tooltip() -> None:
    step = RecordStep()
    for reason in ("Pick an angle for cam_a first.", "Another reason."):
        step.set_resolution(PlanResolution.blocked(reason))
        _assert_explains(step.record_button, reason)


def test_describe_replaces_the_text_and_refuses_a_blank_one() -> None:
    label = QWidget()
    control_tips.describe(label, "First.", name="Speed")
    control_tips.describe(label, "Second.")
    _assert_explains(label, "Second.")
    assert label.accessibleName() == "Speed"
    with pytest.raises(ValueError, match="empty tooltip"):
        control_tips.describe(label, "  ")
