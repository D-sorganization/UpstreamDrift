"""Advanced mode's panes show all of their controls, arrows included (#16848)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtCore import QEvent, QPoint, QRect, QSettings  # noqa: E402
from PyQt6.QtGui import QColor, QFont, QHelpEvent  # noqa: E402
from PyQt6.QtWidgets import (  # noqa: E402
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStyle,
    QStyleOptionComboBox,
    QStyleOptionSpinBox,
    QTabBar,
    QWidget,
)
from pytestqt.qtbot import QtBot  # noqa: E402

from src.shared.python.theme.colors import BUILTIN_THEMES  # noqa: E402
from src.shared.python.theme.typography import get_qfont  # noqa: E402
from src.shared.python.theme.palette import get_current_colors  # noqa: E402
from src.tools.capture_rig import labels, simple_panel, step_rail, styling, workflow  # noqa: E402
from src.tools.capture_rig.flow_layout import FlowLayout  # noqa: E402
from src.tools.capture_rig.gui import CaptureRigWidget  # noqa: E402
from src.tools.capture_rig.labels import ElidedButton  # noqa: E402
from src.tools.capture_rig.overlay_box import VariantOverlayBox  # noqa: E402
from src.tools.capture_rig.simple_panel import Mode  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.ui, pytest.mark.headless_safe]


# -- arrows --------------------------------------------------------------------


@pytest.fixture
def themed(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> Iterator[QWidget]:
    """A themed window, putting the operator's theme back afterwards."""
    manager = styling.theme_manager()
    # Windows of earlier tests are deleted, which the shared manager cannot tell.
    monkeypatch.setattr(manager, "_registered_windows", [])
    before = manager.get_current_theme_name()
    root = QWidget()
    qtbot.addWidget(root)
    styling.apply_theme(root)
    yield root
    manager.change_theme(before)


def _ink(widget: QWidget, area: QRect) -> int:
    """How many pixels of ``area`` differ from the field's own background."""
    image = widget.grab().toImage()
    ground = QColor(get_current_colors()["input_bg"])
    return sum(
        abs(image.pixelColor(x, y).lightness() - ground.lightness()) > 60
        for x in range(area.left(), area.right() + 1)
        for y in range(area.top(), area.bottom() + 1)
    )


def _combo_arrow(combo: QComboBox) -> QRect:
    option = QStyleOptionComboBox()
    combo.initStyleOption(option)
    style = combo.style()
    assert style is not None
    return style.subControlRect(
        QStyle.ComplexControl.CC_ComboBox,
        option,
        QStyle.SubControl.SC_ComboBoxArrow,
        combo,
    ).adjusted(1, 2, -2, -2)


def _spin_button(spin: QSpinBox, control: QStyle.SubControl) -> QRect:
    option = QStyleOptionSpinBox()
    spin.initStyleOption(option)
    style = spin.style()
    assert style is not None
    return style.subControlRect(QStyle.ComplexControl.CC_SpinBox, option, control, spin)


@pytest.mark.parametrize("theme", ["Light", "Dark"])
def test_a_drop_down_shows_an_arrow(themed: QWidget, theme: str) -> None:
    styling.theme_manager().change_theme(theme)
    combo = QComboBox(themed)
    combo.addItem("one")
    combo.resize(140, 30)
    themed.show()
    assert 10 <= _ink(combo, _combo_arrow(combo)) <= 60


@pytest.mark.parametrize("theme", ["Light", "Dark"])
def test_a_number_box_shows_two_separate_arrows(themed: QWidget, theme: str) -> None:
    styling.theme_manager().change_theme(theme)
    spin = QSpinBox(themed)
    spin.resize(100, 30)
    themed.show()
    up = _spin_button(spin, QStyle.SubControl.SC_SpinBoxUp)
    down = _spin_button(spin, QStyle.SubControl.SC_SpinBoxDown)
    assert not up.intersects(down)
    for button in (up, down):
        inner = button.adjusted(3, 2, -3, -2)
        assert 6 <= _ink(spin, inner) <= 40


def test_the_arrows_survive_a_theme_change(themed: QWidget) -> None:
    for theme in ("Dark", "Light"):
        styling.theme_manager().change_theme(theme)
        sheet = themed.styleSheet()
        assert BUILTIN_THEMES[theme]["bg"] in sheet
        assert styling.control_arrows_style() in sheet


# -- fit -----------------------------------------------------------------------


@pytest.fixture(params=[(1600, 900), (1280, 720)], ids=["desktop", "laptop"])
def rig(
    qtbot: QtBot, tmp_path: Path, request: pytest.FixtureRequest
) -> Iterator[CaptureRigWidget]:
    settings = QSettings(str(tmp_path / "rig.ini"), QSettings.Format.IniFormat)
    settings.setValue(simple_panel.MODE_KEY, Mode.ADVANCED.value)
    widget = CaptureRigWidget(settings=settings)
    qtbot.addWidget(widget)
    styling.apply_theme(widget)
    widget.resize(*request.param)
    widget.show()
    qtbot.wait(50)
    yield widget
    widget.shutdown()


def _overflow(rig: CaptureRigWidget, key: str) -> int:
    """Pixels of the pane's content that its dock cuts off on the right."""
    area = rig.panes.docks[key].widget()
    assert isinstance(area, QScrollArea)
    content, viewport = area.widget(), area.viewport()
    assert content is not None and viewport is not None
    return content.width() - viewport.width()


@pytest.mark.parametrize("key", ["rail", "playback"])
def test_a_pane_is_not_cut_off_on_the_right(rig: CaptureRigWidget, key: str) -> None:
    assert _overflow(rig, key) <= 0


def test_the_workflow_pane_fits_whichever_step_is_open(
    rig: CaptureRigWidget, qtbot: QtBot
) -> None:
    for step in workflow.STEPS:
        rig.rail.select_step(step.key)
        qtbot.wait(5)
        assert _overflow(rig, "rail") <= 0, step.title


def test_the_workflow_pane_fits_in_a_wider_font(
    rig: CaptureRigWidget, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each machine has its own fonts; the pane must not depend on them."""

    def wide(size: int, weight: int) -> QFont:
        font = get_qfont(size, weight)
        font.setStretch(150)
        return font

    monkeypatch.setattr(step_rail, "get_qfont", wide)
    for step in workflow.STEPS:
        rig.rail.select_step(step.key)
        qtbot.wait(5)
        assert _overflow(rig, "rail") <= 0, step.title


def test_a_shortened_button_still_gives_its_whole_name(qtbot: QtBot) -> None:
    host = QWidget()
    qtbot.addWidget(host)
    button = ElidedButton("Check Camera Assignments")
    button.setToolTip("Checks the plan.")
    QHBoxLayout(host).addWidget(button)
    host.show()
    host.resize(600, 60)
    assert button.text() == button.full_text
    assert button.hover_text() == "Checks the plan."
    host.resize(100, 60)
    assert button.text() != button.full_text
    assert button.hover_text() == "Check Camera Assignments\nChecks the plan."
    assert button.accessibleName() == "Check Camera Assignments"
    host.resize(600, 60)
    assert button.text() == button.full_text


def test_every_dock_tab_shows_its_name(rig: CaptureRigWidget) -> None:
    bars = [b for b in rig.panes.findChildren(QTabBar) if b.parent() is rig.panes]
    shown = [b for b in bars if b.isVisible() and b.count() > 1]
    assert shown
    for bar in shown:
        assert bar.tabRect(bar.count() - 1).right() <= bar.width(), bar.tabText(0)


def test_a_widget_can_be_inserted_into_a_wrapping_row(qtbot: QtBot) -> None:
    host = QWidget()
    qtbot.addWidget(host)
    flow = FlowLayout(host)
    first, last, middle = QCheckBox("a"), QCheckBox("c"), QCheckBox("b")
    flow.add_widget(first)
    flow.add_widget(last, starts_line=True)
    flow.insert_widget(1, middle)
    items = [flow.itemAt(i) for i in range(flow.count())]
    assert [i.widget() for i in items if i is not None] == [first, middle, last]
    host.resize(600, 100)
    host.show()
    assert middle.y() == first.y() and last.y() > first.y()


def test_changing_step_leaves_no_old_buttons_behind(
    rig: CaptureRigWidget, qtbot: QtBot
) -> None:
    """The second row of buttons used to stay, hidden behind the new ones."""
    first = workflow.STEPS[0].key
    rig.rail.select_step(first)
    qtbot.wait(20)
    before = len(rig.rail.findChildren(QPushButton))
    for step in (*workflow.STEPS, workflow.STEPS[0]):
        rig.rail.select_step(step.key)
    qtbot.wait(50)
    assert len(rig.rail.findChildren(QPushButton)) == before


# -- review follow-ups -----------------------------------------------------------


def test_a_buttons_size_does_not_depend_on_how_short_it_is(qtbot: QtBot) -> None:
    """Qt gives an empty button a floor, which must not count as its frame."""
    button = ElidedButton("Check Camera Assignments")
    qtbot.addWidget(button)
    button.show()
    button.resize(600, 30)
    frame, hint = button._frame(), button.sizeHint()
    button.resize(0, 30)
    button.resizeEvent(None)
    assert button.text() != button.full_text
    assert button._frame() == frame
    assert button.sizeHint() == hint
    button.resize(hint.width(), 30)
    assert button.text() == button.full_text


def test_hovering_a_shortened_button_shows_its_whole_name(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    shown: list[str] = []
    monkeypatch.setattr(
        labels.QToolTip, "showText", lambda _pos, text, _widget: shown.append(text)
    )
    button = ElidedButton("Check Camera Assignments")
    qtbot.addWidget(button)
    button.setToolTip("Checks the plan.")
    button.show()
    button.resize(60, 30)
    hover = QHelpEvent(QEvent.Type.ToolTip, QPoint(5, 5), QPoint(5, 5))
    assert button.event(hover)
    assert shown == ["Check Camera Assignments\nChecks the plan."]


@pytest.mark.parametrize("theme", ["Light", "Dark"])
def test_a_decimal_box_shows_its_arrows_too(themed: QWidget, theme: str) -> None:
    """Playback's speed and confidence are decimal boxes."""
    styling.theme_manager().change_theme(theme)
    spin = QDoubleSpinBox(themed)
    spin.resize(100, 30)
    themed.show()
    for control in (
        QStyle.SubControl.SC_SpinBoxUp,
        QStyle.SubControl.SC_SpinBoxDown,
    ):
        assert 6 <= _ink(spin, _spin_button(spin, control).adjusted(3, 2, -3, -2)) <= 40


def test_applying_the_theme_again_adds_nothing(themed: QWidget) -> None:
    count = len(themed.children())
    styling.apply_theme(themed)
    assert len(themed.children()) == count
    assert themed.styleSheet().count(styling.control_arrows_style()) == 1


def test_a_widget_can_be_inserted_at_either_end_but_not_beyond(qtbot: QtBot) -> None:
    host = QWidget()
    qtbot.addWidget(host)
    flow = FlowLayout(host)
    first, middle, last = QCheckBox("a"), QCheckBox("b"), QCheckBox("c")
    flow.insert_widget(0, middle)
    flow.insert_widget(0, first)
    flow.insert_widget(2, last)
    items = [flow.itemAt(i) for i in range(flow.count())]
    assert [i.widget() for i in items if i is not None] == [first, middle, last]
    for index in (-1, 4):
        with pytest.raises((ValueError, AssertionError)):
            flow.insert_widget(index, QCheckBox("x", host))
    assert flow.count() == 3


def test_model_overlay_options_wrap_with_the_variants_first(qtbot: QtBot) -> None:
    box = VariantOverlayBox()
    qtbot.addWidget(box)
    variants = [
        SimpleNamespace(
            name=n, label=n.title(), has_reconstruction=True, has_model_fit=False
        )
        for n in ("raw", "smoothed")
    ]
    box.load(cast(Any, SimpleNamespace(root=Path("s"), variants=variants)))
    box.resize(1200, 60)
    box.show()
    checks = sorted(box.findChildren(QCheckBox), key=lambda c: c.x())
    assert [c.text() for c in checks[:3]] == ["Raw", "Smoothed", "Joint torques"]
    assert len({c.y() for c in checks}) == 1
    box.resize(260, 200)
    qtbot.wait(20)
    assert len({c.y() for c in checks}) > 1
    assert max(c.geometry().right() for c in checks) <= 260
    box.load(None)
    qtbot.wait(20)  # the old boxes are deleted by the event loop
    left = [c.text() for c in box.findChildren(QCheckBox) if not c.isHidden()]
    assert left == ["Joint torques", "Forces", "Torques", "Legend"]


@pytest.mark.parametrize("width", [120, 260, 600, 1200])
def test_the_scale_label_stays_beside_its_slider(qtbot: QtBot, width: int) -> None:
    box = VariantOverlayBox()
    qtbot.addWidget(box)
    box.resize(width, 240)
    box.show()
    qtbot.wait(20)
    pair = box.scale_slider.parentWidget()
    assert pair is not None and pair is not box
    label = pair.findChild(QLabel)
    assert label is not None and label.text() == "Scale"
    assert label.geometry().right() < box.scale_slider.x()


def test_theming_a_child_first_does_not_stop_its_window(themed: QWidget) -> None:
    """A host window can theme the rig before it themes itself."""
    host = QWidget()
    child = QWidget(host)
    styling.apply_theme(child)
    styling.apply_theme(host)
    arrows = styling.control_arrows_style()
    assert host.styleSheet().count(arrows) == child.styleSheet().count(arrows) == 1
    styling.theme_manager().change_theme("Dark")
    assert host.styleSheet().count(styling.control_arrows_style()) == 1
    host.deleteLater()


@pytest.mark.parametrize(
    ("tip", "hover"),
    [("", "Record"), ("Record a take.", "Record a take."), ("R.", "Record\nR.")],
)
def test_a_buttons_hover_text_says_its_name_once(
    qtbot: QtBot, tip: str, hover: str
) -> None:
    button = ElidedButton("Record")
    qtbot.addWidget(button)
    button.setToolTip(tip)
    button.show()
    assert button.hover_text() == tip  # nothing is hidden at full width
    button.resize(30, 30)
    assert button.text() != "Record"
    assert button.hover_text() == hover


def test_playbacks_labels_stay_beside_their_controls_when_narrow(
    rig: CaptureRigWidget, qtbot: QtBot
) -> None:
    panel = rig.playback
    panel.setParent(None)
    panel.resize(330, 700)
    panel.show()
    qtbot.wait(20)
    controls = (
        panel.view_combo,
        panel.set_combo,
        panel.confidence_spin,
        panel.speed_spin,
    )
    tops = set()
    for control in controls:
        pair = control.parentWidget()
        assert pair is not None and pair is not panel
        label = pair.findChild(QLabel)
        assert label is not None and label.text()
        assert label.geometry().right() < control.x()
        assert pair.geometry().right() <= panel.width()
        tops.add(pair.y())
    assert len(tops) >= 3
    panel.close()
    panel.deleteLater()
