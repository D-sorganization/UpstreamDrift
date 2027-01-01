"""Native offscreen QTest of Advanced Golf Analysis with real MuJoCo dynamics.

Only GPU rendering is replaced; model loading, workers, controls and recording
remain production code. This does not qualify rendered pixels or golf physics.
"""

from __future__ import annotations

import os
from time import monotonic

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytestmark = pytest.mark.unit


@pytest.fixture
def analysis_window(monkeypatch, tmp_path):
    try:
        from PyQt6 import QtCore, QtTest, QtWidgets
        import matplotlib  # noqa: F401
        import mujoco
    except (ImportError, OSError) as exc:
        pytest.skip(f"PyQt6/matplotlib/MuJoCo not loadable: {exc}")
    from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf import (
        sim_widget,
    )
    from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.gui.core import (
        AdvancedGolfAnalysisWindow,
    )

    class HeadlessRenderer:
        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            pass

    monkeypatch.setattr(mujoco, "Renderer", HeadlessRenderer)
    monkeypatch.setattr(sim_widget.MuJoCoSimWidget, "_render_once", lambda self: None)
    monkeypatch.chdir(tmp_path)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = AdvancedGolfAnalysisWindow()
    window.resize(1280, 800)
    window.show()
    app.processEvents()
    yield window, QtCore.Qt, QtTest.QTest
    for child in window.findChildren(sim_widget.MuJoCoSimWidget):
        child.release_resources()
    window.grip_modelling_tab.close()
    window.status_timer.stop()
    window.timer.stop()
    window.close()
    window.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    app.processEvents()


def _wait(qtest, predicate, message: str) -> None:
    deadline = monotonic() + 8
    while not predicate() and monotonic() < deadline:
        qtest.qWait(10)
    assert predicate(), message


def _load_golf(window, qt, qtest):
    combo = window.physics_tab.model_combo
    _wait(qtest, combo.isEnabled, "initial model load did not finish")
    # Select the shipped upper-body golf model using native keyboard events.
    combo.setFocus()
    qtest.keyClick(combo, qt.Key.Key_Home)
    _wait(qtest, combo.isEnabled, "first model load did not finish")
    for _ in range(3):
        qtest.keyClick(combo, qt.Key.Key_Down)
        _wait(qtest, combo.isEnabled, "golf model load did not finish")
    assert (
        window.physics_tab.model_configs[combo.currentIndex()]["name"] == "upper_body"
    )
    assert window.sim_widget.model.nu > 0
    # A queued async load completion replaces sim.data (fresh qpos) on the
    # GUI thread; drain it now so it cannot land mid-edit under CI load.
    sim = window.sim_widget
    loader = getattr(sim, "loader_thread", None)
    if loader is not None:
        _wait(qtest, lambda: not loader.isRunning(), "async model load did not finish")
    _wait(qtest, lambda: combo.isEnabled(), "model combo not re-enabled after load")
    return sim


def test_golf_launch_pause_step_reset_and_record(analysis_window):
    window, qt, qtest = analysis_window
    sim = _load_golf(window, qt, qtest)
    window.tab_widget.setCurrentWidget(window.controls_tab)
    controls = window.controls_tab
    qtest.mouseClick(controls.play_pause_btn, qt.MouseButton.LeftButton)
    assert not sim.running
    paused = sim.get_time()
    qtest.qWait(40)
    assert sim.get_time() == paused
    qtest.mouseClick(controls.record_btn, qt.MouseButton.LeftButton)
    qtest.mouseClick(controls.play_pause_btn, qt.MouseButton.LeftButton)
    _wait(qtest, lambda: sim.get_time() > paused, "MuJoCo did not advance")
    _wait(qtest, lambda: sim.recorder.get_num_frames() > 0, "no recording frames")
    qtest.mouseClick(controls.play_pause_btn, qt.MouseButton.LeftButton)
    qtest.mouseClick(controls.record_btn, qt.MouseButton.LeftButton)
    assert np.isfinite(sim.data.qpos).all()
    qtest.mouseClick(controls.reset_btn, qt.MouseButton.LeftButton)
    assert sim.get_time() == 0


def test_close_stops_golf_simulation_and_status_timers(analysis_window):
    window, qt, qtest = analysis_window
    sim = _load_golf(window, qt, qtest)
    _wait(qtest, lambda: sim.get_time() > 0, "MuJoCo did not start")
    window.close()
    assert not window.isVisible()
    assert not sim.running
    assert not sim.timer.isActive()
    assert not window.status_timer.isActive()
    hand = window.grip_modelling_tab.sim_widget
    assert not hand.timer.isActive()
    assert sim.renderer is None
    assert hand.renderer is None
    window.close()  # repeated shutdown must remain safe
    stopped = sim.get_time()
    qtest.qWait(50)
    assert sim.get_time() == stopped


def test_kinematic_pose_edit_reaches_real_model(analysis_window):
    window, qt, qtest = analysis_window
    sim = _load_golf(window, qt, qtest)
    mode = window.physics_tab.mode_combo
    mode.setFocus()
    qtest.keyClick(mode, qt.Key.Key_End)
    assert sim.operating_mode == "kinematic"
    window.tab_widget.setCurrentWidget(window.controls_tab)
    name, widgets = next(iter(window.controls_tab.joint_widgets.items()))
    spin = widgets["spin"]
    spin.setFocus()
    spin.selectAll()
    qtest.keyClicks(spin, "0.25")
    qtest.keyClick(spin, qt.Key.Key_Return)
    joint = sim.model.joint(name)
    _wait(
        qtest,
        lambda: sim.data.qpos[joint.qposadr[0]] == pytest.approx(0.25),
        "kinematic spin edit did not reach qpos",
    )
    qtest.qWait(40)
    assert sim.operating_mode == "kinematic"
    assert sim.data.qpos[joint.qposadr[0]] == pytest.approx(0.25)


def test_close_discards_model_load_that_completes_after_close(
    analysis_window, monkeypatch
):
    """A load whose result is still queued at close must not revive the sim.

    ``release_resources`` joins the loader thread, but the thread's queued
    ``finished_loading`` is only delivered on the next event-loop pass. Before
    the fix that late delivery installed fresh data (time 0), built a renderer
    and restarted the 60 fps timer on a closed window.
    """
    import threading

    from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf import (
        sim_widget,
    )

    window, qt, qtest = analysis_window
    sim = _load_golf(window, qt, qtest)
    gate = threading.Event()
    load_xml = sim_widget.ModelLoaderThread.run

    def gated_run(self):
        gate.wait()
        load_xml(self)

    monkeypatch.setattr(sim_widget.ModelLoaderThread, "run", gated_run)
    loaded_model = sim.model
    window.physics_tab.load_current_model()
    loader = sim.loader_thread
    gate.set()
    loader.wait()  # finished, but its result is still queued for the GUI thread
    window.close()
    qtest.qWait(50)
    assert sim.model is loaded_model
    assert not sim.timer.isActive()
    assert sim.renderer is None
    assert not sim.running
