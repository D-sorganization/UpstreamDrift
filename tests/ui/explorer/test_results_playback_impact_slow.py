"""Offscreen: impact-zone slow motion on the results playback panel (#15524).

The panel plays current simulations. Their impact reaches it as the Shot
card summary, so ``show_shot`` must qualify (or disqualify) a "Slow impact"
switch, and the switch must slow the timeline around impact without moving
the frame on screen or changing the chosen speed.
"""

from __future__ import annotations

import os
from collections.abc import Generator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
mujoco = pytest.importorskip("mujoco", reason="golfer playback needs mujoco")
pytest.importorskip("PyQt6", reason="the panel needs PyQt6")

from PyQt6.QtWidgets import QApplication  # noqa: E402

from src.shared.python.motion_matching.same_input.bundle import (  # noqa: E402
    InputBundle,
)
from src.tools.model_explorer.default_match import DEMO_BUNDLE  # noqa: E402
from src.tools.model_explorer.playback_clock import SPEEDS  # noqa: E402
from src.tools.model_explorer.results_playback_panel import (  # noqa: E402
    ResultsPlaybackPanel,
)
from src.tools.model_explorer.results_session import ResultsSession  # noqa: E402
from src.tools.model_explorer.shot_card_rows import ShotSummary  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.ui]

STRIDE = 40


def _require_offscreen_gl() -> None:
    model = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
    try:
        mujoco.Renderer(model, 16, 16).close()
    except Exception as exc:  # noqa: BLE001 - any GL backend failure means skip
        pytest.skip(f"no offscreen OpenGL for mujoco.Renderer: {exc}")


@pytest.fixture
def panel(tmp_path: Path) -> Generator[Any, None, None]:
    _require_offscreen_gl()
    app = QApplication.instance() or QApplication(["impact-slow"])
    assert isinstance(app, QApplication)
    demo = InputBundle.load(DEMO_BUNDLE)
    q = np.asarray(demo.reference_q[::STRIDE], dtype=float)
    rest = np.zeros_like(q)
    order, dt_s = demo.coordinate_order, float(demo.dt_s) * STRIDE
    path = tmp_path / "demo_small.npz"
    InputBundle(
        demo.spec_bytes, order, dt_s, q[0], rest[0], rest[1:], q, rest, "mujoco"
    ).save(path)
    target = "src.tools.model_explorer.results_playback_panel.flight_unavailable_reason"
    with patch(target, return_value=None):
        widget = ResultsPlaybackPanel(ResultsSession.load(Path(path)))
    widget._now = lambda: 0.0
    yield widget
    widget.stop()
    widget.deleteLater()


def _mid_time(panel: Any) -> float:
    times = panel._pose.time_s
    return float(times[len(times) // 2])


def _hit(panel: Any) -> ShotSummary:
    return ShotSummary("at impact", contact=True, impact_time_s=_mid_time(panel))


def test_slow_impact_is_off_until_a_shot_qualifies_it(panel: Any) -> None:
    check = panel.impact_slow_check
    assert not check.isEnabled() and not check.isChecked()
    assert panel.impact_slow_active is False
    panel.show_shot(_hit(panel))
    assert check.isEnabled() and not check.isChecked()


@pytest.mark.parametrize(
    "summary",
    [
        ShotSummary("missed", contact=False, impact_time_s=0.1),
        ShotSummary("not computed", contact=True, impact_time_s=None),
        ShotSummary("after the run", contact=True, impact_time_s=1.0e6),
    ],
)
def test_an_unusable_impact_switches_slow_motion_off(
    panel: Any, summary: ShotSummary
) -> None:
    panel.show_shot(_hit(panel))
    panel.impact_slow_check.setChecked(True)
    assert panel.impact_slow_active is True
    panel.show_shot(summary)
    assert not panel.impact_slow_check.isEnabled()
    assert not panel.impact_slow_check.isChecked()
    assert panel.impact_slow_active is False


def test_slow_impact_slows_the_timeline_around_impact(panel: Any) -> None:
    panel.show_shot(_hit(panel))
    times = panel._pose.time_s
    start = int(np.searchsorted(times, _mid_time(panel) - 0.004))
    panel.show_frame(start)
    panel.play_button.setChecked(True)  # plays from `start` at wall 0
    wall = 3.0 * float(times[1] - times[0])
    plain = panel._clock.frame_at(wall)
    panel.impact_slow_check.setChecked(True)  # rebased at wall 0, same frame
    assert panel._clock.frame_at(0.0) == start
    assert panel._clock.frame_at(wall) < plain
    panel.play_button.setChecked(False)


def test_toggling_keeps_the_frame_and_the_speed(panel: Any) -> None:
    panel.show_shot(_hit(panel))
    panel.speed_combo.setCurrentIndex(SPEEDS.index(0.5))
    frame = panel.current_frame
    panel.impact_slow_check.setChecked(True)
    assert panel.speed == 0.5 and panel.current_frame == frame
    panel.impact_slow_check.setChecked(False)
    assert panel.speed == 0.5 and panel.impact_slow_active is False


def test_a_new_shot_keeps_the_chosen_speed(panel: Any) -> None:
    panel.speed_combo.setCurrentIndex(SPEEDS.index(0.5))
    panel.show_shot(_hit(panel))
    assert panel.speed == 0.5
