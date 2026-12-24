"""Advanced mode's Settings forms fit their pane without scrolling sideways (#16848)."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtCore import QSettings  # noqa: E402
from PyQt6.QtGui import QFont  # noqa: E402
from PyQt6.QtWidgets import (  # noqa: E402
    QApplication,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QStyle,
    QStyleOptionButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from pytestqt.qtbot import QtBot  # noqa: E402

from src.shared.python.core.contracts import PreconditionError  # noqa: E402
from src.tools.capture_rig import styling  # noqa: E402
from src.tools.capture_rig.commands import ESTIMATOR_OPTIONS  # noqa: E402
from src.tools.capture_rig.estimator_settings import (  # noqa: E402
    EstimatorSettings,
    option_title,
)
from src.tools.capture_rig.gui import CaptureRigWidget  # noqa: E402
from src.tools.capture_rig.match_panel import MatchPanel  # noqa: E402
from src.tools.capture_rig.narrow_form import narrow_form  # noqa: E402
from src.tools.capture_rig.simple_panel import Mode  # noqa: E402
from src.tools.capture_rig.wrap_button import (  # noqa: E402
    WrapCheckBox,
    WrapRadioButton,
)

pytestmark = [pytest.mark.unit, pytest.mark.ui, pytest.mark.headless_safe]


@pytest.fixture(params=["Light", "Dark"])
def theme(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A built-in theme, putting the operator's own back afterwards."""
    manager = styling.theme_manager()
    # Windows of earlier tests are deleted, which the shared manager cannot tell.
    monkeypatch.setattr(manager, "_registered_windows", [])
    before = manager.get_current_theme_name()
    manager.change_theme(request.param)
    yield request.param
    monkeypatch.setattr(manager, "_registered_windows", [])
    manager.change_theme(before)


@pytest.fixture(params=[100, 130], ids=["font", "wide-font"])
def font(qapp: QApplication, request: pytest.FixtureRequest) -> Iterator[QFont]:
    """Each machine has its own fonts; the pane must not depend on them."""
    before = qapp.font()
    font = QFont(before)
    font.setStretch(request.param)
    qapp.setFont(font)
    yield font
    qapp.setFont(before)


@pytest.fixture(params=[(1600, 900), (1280, 720)], ids=["desktop", "laptop"])
def rig(
    qtbot: QtBot,
    tmp_path: Path,
    theme: str,
    font: QFont,
    request: pytest.FixtureRequest,
) -> Iterator[CaptureRigWidget]:
    ini = QSettings(str(tmp_path / "rig.ini"), QSettings.Format.IniFormat)
    widget = CaptureRigWidget(settings=ini)
    qtbot.addWidget(widget)
    styling.apply_theme(widget)
    widget.resize(*request.param)
    widget.show()
    widget.mode_shell.set_mode(Mode.ADVANCED)
    widget.panes.docks["inputs"].raise_()
    yield widget
    widget.shutdown()


def _pages(rig: CaptureRigWidget, qtbot: QtBot) -> Iterator[tuple[QScrollArea, str]]:
    """The Settings pane showing each of its tabs in turn."""
    area = rig.panes.docks["inputs"].widget()
    assert isinstance(area, QScrollArea)
    tabs = area.widget()
    assert isinstance(tabs, QTabWidget)
    for index in range(tabs.count()):
        tabs.setCurrentIndex(index)
        qtbot.wait(30)
        yield area, tabs.tabText(index)


def _passes(check: Callable[[], None]) -> bool:
    try:
        check()
    except AssertionError:
        return False
    return True


def test_no_settings_tab_scrolls_sideways(rig: CaptureRigWidget, qtbot: QtBot) -> None:
    for area, name in _pages(rig, qtbot):
        content, view = area.widget(), area.viewport()
        assert content is not None and view is not None
        assert content.width() <= view.width(), name
        bar = area.horizontalScrollBar()
        assert bar is not None and not bar.isVisible(), name


def test_every_detector_fits_with_its_labels_whole(
    rig: CaptureRigWidget, qtbot: QtBot
) -> None:
    combo = rig.process.estimator_combo
    for index in range(combo.count()):
        combo.setCurrentIndex(index)
        for area, name in _pages(rig, qtbot):
            content, view = area.widget(), area.viewport()
            assert content is not None and view is not None
            assert content.width() <= view.width(), (combo.currentText(), name)
            for label in area.findChildren(QLabel):
                if label.isVisible() and label.wordWrap():
                    needed = label.heightForWidth(label.width())
                    assert label.height() >= needed, label.text()


def test_match_with_many_cameras_fits_a_narrow_pane(qtbot: QtBot) -> None:
    panel = MatchPanel()
    qtbot.addWidget(panel)
    views = [SimpleNamespace(view=f"cam_{n}") for n in range(8)]
    long_name = "a match with quite a long name for a drop-down list"
    variant = SimpleNamespace(
        name="m",
        label=long_name,
        views=("cam_0", "cam_1"),
        source={"kind": "triangulated"},
        has_reconstruction=True,
        has_model_fit=True,
    )
    media = SimpleNamespace(
        views=views, observation_sets=("observations",), variants=(variant,)
    )
    panel.load(cast(Any, media))
    panel.resize(228, 700)
    panel.show()
    qtbot.wait(20)
    assert panel.width() == 228
    checks = panel.view_checks.values()
    assert len({c.y() for c in checks}) > 1  # they wrap
    assert max(c.geometry().right() for c in checks) <= panel.views_box.width()


def test_a_drop_down_uses_the_width_of_its_pane(
    rig: CaptureRigWidget, qtbot: QtBot
) -> None:
    for _area, name in _pages(rig, qtbot):
        if name == "Process":
            combo, field = rig.process.estimator_combo, rig.process.exclude_edit
            assert combo.width() == field.width()


def test_an_option_reads_as_words_and_hovers_as_its_real_name(qtbot: QtBot) -> None:
    settings = EstimatorSettings()
    qtbot.addWidget(settings)
    for name, specs in ESTIMATOR_OPTIONS.items():
        for spec in specs:
            field = settings._fields[name][spec.name]
            assert "_" not in option_title(spec)
            assert spec.name in field.toolTip() and spec.help in field.toolTip()
            if isinstance(field, QCheckBox):
                assert field.text() == option_title(spec)
        assert settings.values(name) == {s.name: s.default for s in specs}


def _form_width(qtbot: QtBot, *, narrow: bool) -> int:
    """The least width of a form with a long label and a long drop-down entry."""
    host = QWidget()
    qtbot.addWidget(host)
    form = QFormLayout(host)
    combo = QComboBox()
    combo.addItem("an entry far wider than any settings pane should ever have to be")
    form.addRow("A label that is also rather long for one line", combo)
    if narrow:
        narrow_form(form)
    return host.minimumSizeHint().width()


def test_a_narrow_form_wraps_labels_and_ignores_long_entries(qtbot: QtBot) -> None:
    assert _form_width(qtbot, narrow=False) > 400
    assert _form_width(qtbot, narrow=True) < 200


def test_a_form_without_rows_is_refused(qtbot: QtBot) -> None:
    host = QWidget()
    qtbot.addWidget(host)
    with pytest.raises(PreconditionError):
        narrow_form(QFormLayout(host))


def test_a_browse_button_has_room_for_its_dots(rig: CaptureRigWidget) -> None:
    row = rig.capture.plan_edit.parentWidget()
    assert row is not None
    button = row.findChild(QPushButton)
    assert button is not None
    option = QStyleOptionButton()
    button.initStyleOption(option)
    style = button.style()
    assert style is not None
    room = style.subElementRect(
        QStyle.SubElement.SE_PushButtonContents, option, button
    ).width()
    assert room >= button.fontMetrics().horizontalAdvance(button.text())


def test_wrapped_labels_stay_whole_inside_a_tab(qtbot: QtBot) -> None:
    """A tab widget ignores how much taller its page gets when labels wrap."""
    long_text = "a label that is much too long for one line of a narrow pane"
    page = QWidget()
    form = QFormLayout(page)
    for _ in range(12):
        form.addRow(long_text, QComboBox())
    status = QLabel("short")
    form.addRow("Status", status)
    narrow_form(form)
    tabs, area = QTabWidget(), QScrollArea()
    qtbot.addWidget(area)
    tabs.addTab(page, "Page")
    area.setWidgetResizable(True)
    area.setWidget(tabs)
    area.resize(228, 300)
    area.show()

    def whole() -> None:
        for label in page.findChildren(QLabel):
            needed = label.heightForWidth(label.width())
            assert label.height() >= needed, label.text()

    qtbot.waitUntil(lambda: _passes(whole), timeout=2000)
    one_line = status.minimumHeight()
    status.setText(long_text)
    qtbot.waitUntil(lambda: status.minimumHeight() > one_line, timeout=2000)
    whole()
    area.resize(600, 300)
    qtbot.waitUntil(lambda: status.minimumHeight() == one_line, timeout=2000)


@pytest.mark.parametrize("kind", [WrapCheckBox, WrapRadioButton])
def test_a_button_wraps_only_when_it_must(
    qtbot: QtBot, theme: str, font: QFont, kind: type[WrapCheckBox | WrapRadioButton]
) -> None:
    host = QWidget()
    qtbot.addWidget(host)
    styling.apply_theme(host)
    button = kind("keep each estimator's joints")
    layout = QVBoxLayout(host)
    layout.addWidget(button)
    layout.addStretch()
    host.show()
    qtbot.waitExposed(host)
    longest = button.minimumSizeHint().width()
    assert longest < button.sizeHint().width()

    def drawn(width: int) -> list[str]:
        button.setFixedWidth(width)
        qtbot.wait(20)
        option = QStyleOptionButton()
        button.initStyleOption(option)
        return option.text.split("\n")

    assert drawn(button.sizeHint().width()) == [button.text()]
    one_line = button.minimumHeight()
    lines = drawn(longest)
    assert " ".join(lines) == button.text() == "keep each estimator's joints"
    metrics = button.fontMetrics()
    assert button.height() >= len(lines) * metrics.height() > one_line
    option = QStyleOptionButton()
    button.initStyleOption(option)
    style = button.style()
    assert style is not None
    room = style.subElementRect(kind._CONTENTS, option, button).width()
    assert max(metrics.horizontalAdvance(line) for line in lines) <= room
    drawn(button.sizeHint().width())
    assert button.minimumHeight() == one_line
