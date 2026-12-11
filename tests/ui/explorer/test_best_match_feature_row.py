"""Offscreen QTest: best-match model features in the live playback (#16382).

The Model Explorer's Results Playback panel (the one the launcher's Model
Explorer tile opens a matched swing in) carries a feature row: GRF/CoP,
flexible shaft, advanced graphics and a jump to the impact the Shot card
reports. Each switch is clicked with QTest and must change the rendered frame.
"""

from __future__ import annotations

import os
import time
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
mujoco = pytest.importorskip("mujoco", reason="golfer playback needs mujoco")
pytest.importorskip("PyQt6", reason="the panel needs PyQt6")

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from src.shared.python.motion_matching.same_input.bundle import (  # noqa: E402
    InputBundle,
)
from src.tools.model_explorer.default_match import DEMO_BUNDLE  # noqa: E402
from src.tools.model_explorer.results_playback_panel import (  # noqa: E402
    ResultsPlaybackPanel,
)
from src.tools.model_explorer.results_session import ResultsSession  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.ui]

STRIDE = 20
WAIT_S = 120.0


def _require_offscreen_gl() -> None:
    model = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
    try:
        mujoco.Renderer(model, 16, 16).close()
    except Exception as exc:  # noqa: BLE001 - any GL backend failure means skip
        pytest.skip(f"no offscreen OpenGL for mujoco.Renderer: {exc}")


@pytest.fixture(scope="module")
def panel(tmp_path_factory: pytest.TempPathFactory) -> Generator[Any, None, None]:
    _require_offscreen_gl()
    app = QApplication.instance() or QApplication(["features"])
    assert isinstance(app, QApplication)
    demo = InputBundle.load(DEMO_BUNDLE)
    q = np.asarray(demo.reference_q[::STRIDE], dtype=float)
    rest = np.zeros_like(q)
    order, dt_s = demo.coordinate_order, float(demo.dt_s) * STRIDE
    path = tmp_path_factory.mktemp("features") / "demo_small.npz"
    InputBundle(
        demo.spec_bytes, order, dt_s, q[0], rest[0], rest[1:], q, rest, "mujoco"
    ).save(path)
    widget = ResultsPlaybackPanel(ResultsSession.load(Path(path)))
    widget.resize(900, 700)
    widget.show()
    yield widget
    widget.stop()
    widget.deleteLater()


def _click(box: Any) -> None:
    QTest.mouseClick(box, Qt.MouseButton.LeftButton)


def _settle(panel: Any, timeout_s: float = 60.0) -> None:
    """Process events until the debounced fit and the ball layout finish.

    ``current_image`` re-renders the playback, so a queued viewport fit or a
    pending ball layout would change the frame between two captures.
    """
    deadline = time.monotonic() + timeout_s
    while (panel.fit_pending() or panel._ball_poll.isActive()) and (
        time.monotonic() < deadline
    ):
        QTest.qWait(10)
    assert not panel.fit_pending(), "the debounced viewport fit did not settle"
    assert not panel._ball_poll.isActive(), "the ball layout did not settle"


def test_feature_row_has_every_switch(panel: Any) -> None:
    row = panel.features
    for name in ("grf_check", "shaft_check", "graphics_check", "impact_button"):
        assert getattr(row, name).objectName().startswith("BestMatch")
    assert row.graphics_check.isChecked(), "advanced graphics are on by default"
    assert not row.impact_button.isEnabled(), "no impact before the Shot card"


def test_grf_cop_draws_the_contact_wrenches(panel: Any) -> None:
    row = panel.features
    panel.show_frame(panel.slider.maximum() // 2)
    _settle(panel)
    before = panel.current_image()
    _click(row.grf_check)
    assert row.grf_check.isChecked()
    row.wait_until_ready(WAIT_S)
    _settle(panel)
    after = panel.current_image()
    assert not np.array_equal(before, after)
    assert "GRF" in row.status_label.text() and "CoP" in row.status_label.text()
    _click(row.grf_check)
    _settle(panel)
    assert np.array_equal(before, panel.current_image())


def test_flexible_shaft_bends_the_club(panel: Any) -> None:
    row = panel.features
    panel.show_frame(panel.slider.maximum() // 2)
    _settle(panel)
    before = panel.current_image()
    _click(row.shaft_check)
    assert row.shaft_check.isChecked()
    row.wait_until_ready(WAIT_S)
    _settle(panel)
    after = panel.current_image()
    assert not np.array_equal(before, after)
    assert "Shaft tip deflection" in row.status_label.text()
    _click(row.shaft_check)
    _settle(panel)


def test_advanced_graphics_switches_the_look(panel: Any) -> None:
    row = panel.features
    _settle(panel)
    lit = panel.current_image()
    _click(row.graphics_check)
    assert not row.graphics_check.isChecked()
    _settle(panel)
    assert not np.array_equal(lit, panel.current_image())
    _click(row.graphics_check)
    _settle(panel)
    assert np.array_equal(lit, panel.current_image())


def test_jump_to_impact_follows_the_shot_card(panel: Any) -> None:
    times = np.asarray(panel.session.pose_source.time_s, dtype=float)
    impact_s = float(times[len(times) * 2 // 3])
    summary = SimpleNamespace(
        contact=True,
        impact_time_s=impact_s,
        club_speed_mph=101.0,
        ball_speed_mph=148.0,
    )
    panel.show_shot(summary)
    row = panel.features
    assert row.impact_button.isEnabled()
    assert "101" in row.impact_label.text()
    panel.show_frame(0)
    _click(row.impact_button)
    assert panel.current_frame == int(np.argmin(np.abs(times - impact_s)))
    panel.show_shot(SimpleNamespace(**{**vars(summary), "contact": False}))
    assert row.impact_button.isEnabled(), "a miss still has its closest approach"
    assert "closest approach" in row.impact_label.text()


def test_shaft_overlay_is_built_off_the_gui_thread(panel: Any) -> None:
    """The kinematics pass and the cantilever build run on a worker."""
    import threading

    from src.tools.model_explorer import best_match_features as bmf

    row = panel.features
    main = threading.get_ident()
    built: list[int] = []
    tracked: list[int] = []
    original_init = bmf.FlexibleShaftOverlay.__init__
    original_tracks = row._playback.geom_tracks

    def init_spy(self: Any, *args: Any, **kwargs: Any) -> None:
        built.append(threading.get_ident())
        original_init(self, *args, **kwargs)

    def tracks_spy(pattern: str) -> Any:
        tracked.append(threading.get_ident())
        return original_tracks(pattern)

    row._shaft_future = None
    row._shaft_missing = False
    bmf.FlexibleShaftOverlay.__init__ = init_spy  # type: ignore[method-assign]
    row._playback.geom_tracks = tracks_spy
    try:
        _click(row.shaft_check)
        row.wait_until_ready(WAIT_S)
    finally:
        bmf.FlexibleShaftOverlay.__init__ = original_init  # type: ignore[method-assign]
        row._playback.geom_tracks = original_tracks
        _click(row.shaft_check)
    assert tracked and main not in tracked
    assert built and main not in built


def test_shaft_overlay_after_close_is_a_no_op(
    panel: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Late overlay/redraw calls after close() must not touch the shut-down worker."""
    from src.tools.model_explorer.best_match_feature_row import BestMatchFeatureRow

    host = panel.features
    row = BestMatchFeatureRow(panel, host._playback, host._pose)
    redrawn: list[int] = []
    monkeypatch.setattr(panel, "show_frame", redrawn.append)
    row.close()
    row.close()  # idempotent
    assert row._shaft_overlay() is None
    row._redraw()
    assert redrawn == []
