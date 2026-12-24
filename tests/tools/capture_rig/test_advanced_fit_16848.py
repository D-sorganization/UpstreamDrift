"""Advanced mode's panes show all of their controls, arrows included (#16848)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtCore import QRect, QSettings  # noqa: E402
from PyQt6.QtGui import QColor, QFont  # noqa: E402
from PyQt6.QtWidgets import (  # noqa: E402
    QCheckBox,
    QComboBox,
    QHBoxLayout,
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
from src.shared.python.theme.typography import Sizes, Weights, get_qfont  # noqa: E402
from src.shared.python.theme.palette import get_current_colors  # noqa: E402
from src.tools.capture_rig import simple_panel, step_rail, styling, workflow  # noqa: E402
from src.tools.capture_rig.flow_layout import FlowLayout  # noqa: E402
from src.tools.capture_rig.gui import CaptureRigWidget  # noqa: E402
from src.tools.capture_rig.labels import ElidedButton  # noqa: E402
from src.tools.capture_rig.simple_panel import Mode  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.ui, pytest.mark.headless_safe]


# -- arrows --------------------------------------------------------------------


@pytest.fixture
def themed(qtbot: QtBot) -> Iterator[QWidget]:
    """A themed window, putting the operator's theme back afterwards."""
    manager = styling.theme_manager()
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
