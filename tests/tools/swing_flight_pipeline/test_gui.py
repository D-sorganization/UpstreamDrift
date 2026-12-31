"""Tests for the Swing-to-Flight Pipeline GUI tool.

Covers UI construction, preset application, and the full ``_run_pipeline``
control-flow (success path, ImportError path, generic-exception path),
with all physics stages mocked via ``sys.modules``.
"""

from __future__ import annotations

import math
import os
import sys
import types
from dataclasses import dataclass, replace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication  # noqa: E402

from src.shared.python.contracts import PreconditionError  # noqa: E402
from src.shared.python.ui.provenance_value import ProvenanceValueLabel  # noqa: E402
from src.shared.python.ui.units import UnitSystem  # noqa: E402
from src.tools.swing_flight_pipeline.gui import (  # noqa: E402
    SwingFlightWidget,
    SwingFlightWindow,
    get_dockable_ui,
)

pytestmark = pytest.mark.unit

_APP: QApplication | None = None


def _ensure_qapp() -> QApplication:
    global _APP
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    _APP = app
    return app


# ---------------------------------------------------------------------------
# Mock pipeline scaffolding
# ---------------------------------------------------------------------------


@dataclass
class _MockImpactState:
    ball_velocity: np.ndarray
    ball_angular_velocity: np.ndarray


@dataclass
class _MockLaunch:
    velocity: float
    launch_angle: float
    spin_rate: float


@dataclass
class _MockTrajPoint:
    position: np.ndarray


@dataclass
class _MockResult:
    swing_state: Any
    impact_state: _MockImpactState
    launch_conditions: _MockLaunch
    carry_m: float
    max_height_m: float
    flight_time_s: float
    landing_angle_deg: float
    trajectory: list


class _MockSwingState:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


class _MockPipeline:
    last_swing: Any = None

    def run(self, swing):
        _MockPipeline.last_swing = swing
        return _MockResult(
            swing_state=swing,
            impact_state=_MockImpactState(
                ball_velocity=np.array([60.0, 0.0, 20.0]),
                ball_angular_velocity=np.array([0.0, 300.0, 0.0]),
            ),
            launch_conditions=_MockLaunch(
                velocity=63.0, launch_angle=12.5, spin_rate=300.0
            ),
            carry_m=220.0,
            max_height_m=28.0,
            flight_time_s=6.2,
            landing_angle_deg=42.0,
            trajectory=[
                _MockTrajPoint(position=np.array([0.0, 0.0, 0.0])),
                _MockTrajPoint(position=np.array([100.0, 0.0, 20.0])),
                _MockTrajPoint(position=np.array([220.0, 0.0, 0.0])),
            ],
        )


def _install_mock_pipeline_module():
    """Inject a fake ``swing_ball_flight_pipeline`` module into sys.modules."""
    mod = types.ModuleType("src.shared.python.physics.swing_ball_flight_pipeline")
    mod.SwingBallFlightPipeline = _MockPipeline
    mod.SwingState = _MockSwingState
    return patch.dict(
        sys.modules,
        {"src.shared.python.physics.swing_ball_flight_pipeline": mod},
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module", autouse=True)
def _qapp():
    return _ensure_qapp()


@pytest.fixture
def widget():
    w = SwingFlightWidget()
    yield w
    w.cleanup()
    w.deleteLater()


# ---------------------------------------------------------------------------
# Construction / defaults
# ---------------------------------------------------------------------------


def test_widget_constructs_with_defaults(widget):
    assert widget._speed_spin.value() == pytest.approx(45.0)
    assert widget._loft_spin.value() == pytest.approx(10.5)
    assert widget._mass_spin.value() == pytest.approx(0.200)
    assert widget._engine_combo.currentText() == "manual"
    assert widget._result is None


@pytest.mark.parametrize("system", [UnitSystem.METRIC, UnitSystem.IMPERIAL])
def test_default_inputs_come_from_swing_state_config(system, monkeypatch):
    """The GUI must not keep its own copy of the defaults (#17119)."""
    from src.tools.swing_flight_pipeline import gui

    defaults = gui.SwingStateConfig(
        clubhead_speed_ms=41.0, loft_deg=12.0, clubhead_mass_kg=0.210
    )
    monkeypatch.setattr(gui, "SwingStateConfig", lambda **kw: replace(defaults, **kw))
    w = SwingFlightWidget(unit_system=system)
    try:
        _, config = w._read_provider_and_config()
        assert config.clubhead_speed_ms == pytest.approx(41.0, abs=0.01)
        assert w._loft_spin.value() == pytest.approx(12.0)
        assert config.clubhead_mass_kg == pytest.approx(0.210, abs=0.001)
    finally:
        w.cleanup()
        w.deleteLater()


def test_widget_spin_ranges(widget):
    smin, smax = widget._speed_spin.minimum(), widget._speed_spin.maximum()
    assert (smin, smax) == (pytest.approx(20.0), pytest.approx(60.0))
    lmin, lmax = widget._loft_spin.minimum(), widget._loft_spin.maximum()
    assert (lmin, lmax) == (pytest.approx(5.0), pytest.approx(60.0))
    mmin, mmax = widget._mass_spin.minimum(), widget._mass_spin.maximum()
    assert (mmin, mmax) == (pytest.approx(0.100), pytest.approx(0.400))


def test_engine_combo_lists_all_engines(widget):
    items = [
        widget._engine_combo.itemText(i) for i in range(widget._engine_combo.count())
    ]
    assert items == ["mujoco", "drake", "pinocchio", "manual"]


def test_run_button_present_and_connected(widget):
    assert widget._run_btn.text() == "Run Full Pipeline"


def test_initial_results_text_has_instructions(widget):
    text = widget._results_text.toPlainText()
    assert "Configure swing parameters" in text
    assert "Pipeline stages" in text


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------


def test_apply_preset_updates_speed_and_loft(widget):
    widget._apply_preset(50.0, 10.5)
    assert widget._speed_spin.value() == pytest.approx(50.0)
    assert widget._loft_spin.value() == pytest.approx(10.5)


def test_apply_preset_iron(widget):
    widget._apply_preset(35.0, 34.0)
    assert widget._speed_spin.value() == pytest.approx(35.0)
    assert widget._loft_spin.value() == pytest.approx(34.0)


def test_apply_preset_pw(widget):
    widget._apply_preset(28.0, 46.0)
    assert widget._speed_spin.value() == pytest.approx(28.0)
    assert widget._loft_spin.value() == pytest.approx(46.0)


# ---------------------------------------------------------------------------
# _run_pipeline — success path with mocked pipeline
# ---------------------------------------------------------------------------


def test_run_pipeline_success_populates_result(widget):
    with _install_mock_pipeline_module():
        widget._speed_spin.setValue(45.0)
        widget._loft_spin.setValue(10.5)
        widget._mass_spin.setValue(0.200)
        widget._engine_combo.setCurrentText("manual")
        widget._run_pipeline()

    assert widget._result is not None
    assert widget._result.carry_m == pytest.approx(220.0)
    text = widget._results_text.toPlainText()
    assert "Pipeline Complete" in text
    assert "Engine: manual" in text
    assert "220.0 m" in text
    assert "Trajectory: 3 points" in text

    # issue #8823 — the headline carry/launch-speed values must be rendered
    # as ProvenanceValueLabel, each carrying a real ProvenanceRecord with the
    # correct engine/source/formula, not a plain QLabel.
    assert isinstance(widget._carry_label, ProvenanceValueLabel)
    carry_pv = widget._carry_label.provenance_value
    assert carry_pv.value == pytest.approx(220.0)
    assert carry_pv.record.engine == "manual"
    assert carry_pv.record.source == "manual:run-1"
    assert "carry_m" in carry_pv.record.formula
    assert carry_pv.record.inputs
    assert "220.0 m" in widget._carry_label.text()

    assert isinstance(widget._launch_speed_label, ProvenanceValueLabel)
    speed_pv = widget._launch_speed_label.provenance_value
    assert speed_pv.value == pytest.approx(63.0)
    assert speed_pv.record.engine == "manual"
    assert speed_pv.record.source == "manual:run-1"
    assert "LaunchConditions.velocity" in speed_pv.record.formula
    assert "63.0 m/s" in widget._launch_speed_label.text()


# ---------------------------------------------------------------------------
# Provenance labels (#8823)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_provenance_labels_absent_before_first_run(widget):
    assert widget._carry_label is None
    assert widget._launch_speed_label is None


@pytest.mark.unit
def test_provenance_run_id_increments_across_runs(widget):
    with _install_mock_pipeline_module():
        widget._run_pipeline()
        first_source = widget._carry_label.provenance_value.record.source
        widget._run_pipeline()
        second_source = widget._carry_label.provenance_value.record.source

    assert first_source == "manual:run-1"
    assert second_source == "manual:run-2"
    assert first_source != second_source


@pytest.mark.unit
def test_provenance_label_tooltip_describes_the_value(widget):
    with _install_mock_pipeline_module():
        widget._run_pipeline()

    tooltip = widget._carry_label.toolTip()
    assert "formula:" in tooltip
    assert "source: manual:run-1" in tooltip
    assert widget._carry_label.whatsThis() == tooltip


@pytest.mark.unit
def test_update_provenance_labels_requires_non_empty_engine_name(widget):
    result = _MockResult(
        swing_state=_MockSwingState(engine_name=""),
        impact_state=_MockImpactState(
            ball_velocity=np.array([60.0, 0.0, 20.0]),
            ball_angular_velocity=np.array([0.0, 300.0, 0.0]),
        ),
        launch_conditions=_MockLaunch(
            velocity=63.0, launch_angle=12.5, spin_rate=300.0
        ),
        carry_m=220.0,
        max_height_m=28.0,
        flight_time_s=6.2,
        landing_angle_deg=42.0,
        trajectory=[],
    )

    with pytest.raises(PreconditionError):
        widget._update_provenance_labels(result)


def test_run_pipeline_passes_ui_parameters_to_swing_state(widget):
    with _install_mock_pipeline_module():
        widget._speed_spin.setValue(50.0)
        widget._loft_spin.setValue(34.0)
        widget._mass_spin.setValue(0.300)
        widget._engine_combo.setCurrentText("manual")
        widget._run_pipeline()

    swing = _MockPipeline.last_swing
    assert swing.clubhead_mass == pytest.approx(0.300)
    assert swing.clubhead_loft_deg == pytest.approx(34.0)
    # engine_name reflects the provider that actually produced the state
    # (#8819) — "drake" can no longer be stamped onto manual numbers.
    assert swing.engine_name == "manual"
    np.testing.assert_array_equal(swing.clubhead_velocity, np.array([50.0, 0.0, 0.0]))
    loft_rad = math.radians(34.0)
    np.testing.assert_allclose(
        swing.clubhead_orientation,
        np.array([math.cos(loft_rad), 0.0, math.sin(loft_rad)]),
    )


def test_run_pipeline_renders_trajectory_when_glview_available(widget):
    # The render branch imports pyqtgraph.opengl, which ships in the OPTIONAL
    # `body-part-viz-gl` extra. Without this the ImportError is swallowed by
    # _run_pipeline's own handler and the test failed with a confusing
    # "Pipeline not available" message instead of skipping (#8039).
    pytest.importorskip("pyqtgraph.opengl")

    fake_view = MagicMock()
    fake_view.opts = {}
    widget._gl_view = fake_view
    widget._plot_item = None

    with _install_mock_pipeline_module():
        widget._run_pipeline()

    # First call adds line plot
    assert fake_view.addItem.call_count >= 1
    assert widget._plot_item is not None
    assert "center" in fake_view.opts


def test_run_pipeline_removes_previous_plot_item(widget):
    pytest.importorskip("pyqtgraph.opengl")

    fake_view = MagicMock()
    fake_view.opts = {}
    widget._gl_view = fake_view
    sentinel_old = object()
    widget._plot_item = sentinel_old

    with _install_mock_pipeline_module():
        widget._run_pipeline()

    fake_view.removeItem.assert_called_once_with(sentinel_old)


def test_run_pipeline_skips_visualization_when_glview_missing(widget):
    widget._gl_view = None
    with _install_mock_pipeline_module():
        widget._run_pipeline()
    # No crash and still populates text
    assert "Pipeline Complete" in widget._results_text.toPlainText()


# ---------------------------------------------------------------------------
# _run_pipeline — failure paths
# ---------------------------------------------------------------------------


def test_run_pipeline_handles_import_error(widget):
    # Force ImportError by injecting a module that raises on attribute access
    broken = types.ModuleType("src.shared.python.physics.swing_ball_flight_pipeline")
    # Don't set SwingBallFlightPipeline / SwingState -> ImportError from the
    # `from ... import ...` statement.
    with patch.dict(
        sys.modules,
        {"src.shared.python.physics.swing_ball_flight_pipeline": broken},
    ):
        widget._run_pipeline()

    text = widget._results_text.toPlainText()
    assert "Pipeline not available" in text
    # Assert what the handler actually promises. The old assertion pinned a
    # branch name ("feat/5337") that the message has not contained for a long
    # time, so this test passed its first assertion and failed its second --
    # the ImportError path was effectively unverified (#8039).
    assert "SwingBallFlightPipeline" in text
    assert "failed to import" in text


def test_run_pipeline_handles_generic_exception(widget):
    class _Boom:
        def run(self, swing):
            raise RuntimeError("kaboom")

    mod = types.ModuleType("src.shared.python.physics.swing_ball_flight_pipeline")
    mod.SwingBallFlightPipeline = _Boom
    mod.SwingState = _MockSwingState

    with patch.dict(
        sys.modules,
        {"src.shared.python.physics.swing_ball_flight_pipeline": mod},
    ):
        widget._run_pipeline()

    text = widget._results_text.toPlainText()
    assert "Pipeline error" in text
    assert "kaboom" in text


# ---------------------------------------------------------------------------
# Empty trajectory edge case
# ---------------------------------------------------------------------------


def test_run_pipeline_handles_empty_trajectory(widget):
    class _EmptyPipeline:
        def run(self, swing):
            return _MockResult(
                swing_state=swing,
                impact_state=_MockImpactState(
                    ball_velocity=np.zeros(3),
                    ball_angular_velocity=np.zeros(3),
                ),
                launch_conditions=_MockLaunch(0.1, 0.0, 0.0),
                carry_m=0.0,
                max_height_m=0.0,
                flight_time_s=0.0,
                landing_angle_deg=0.0,
                trajectory=[],
            )

    mod = types.ModuleType("src.shared.python.physics.swing_ball_flight_pipeline")
    mod.SwingBallFlightPipeline = _EmptyPipeline
    mod.SwingState = _MockSwingState

    fake_view = MagicMock()
    fake_view.opts = {}
    widget._gl_view = fake_view

    with patch.dict(
        sys.modules,
        {"src.shared.python.physics.swing_ball_flight_pipeline": mod},
    ):
        widget._run_pipeline()

    # Empty trajectory short-circuits visualization branch
    fake_view.addItem.assert_not_called()
    assert "Trajectory: 0 points" in widget._results_text.toPlainText()


# ---------------------------------------------------------------------------
# SwingFlightWindow + get_dockable_ui
# ---------------------------------------------------------------------------


def test_window_constructs_with_central_widget():
    win = SwingFlightWindow()
    try:
        assert win.windowTitle() == "Swing → Flight Pipeline"
        assert isinstance(win.centralWidget(), SwingFlightWidget)
        assert win.statusBar() is not None
    finally:
        win.close()
        win.deleteLater()


def test_window_close_event_triggers_cleanup():
    win = SwingFlightWindow()
    try:
        with patch.object(win._widget, "cleanup") as cleanup_mock:
            win.close()
            cleanup_mock.assert_called_once()
    finally:
        win.deleteLater()


def test_get_dockable_ui_returns_window():
    win = get_dockable_ui()
    try:
        assert isinstance(win, SwingFlightWindow)
        assert isinstance(win.centralWidget(), SwingFlightWidget)
    finally:
        win.close()
        win.deleteLater()


def test_widget_cleanup_is_safe(widget):
    # Multiple calls should not raise
    widget.cleanup()
    widget.cleanup()


# --- Unit System Tests (Issue #8886) -------------------------------------


def test_swing_widget_imperial_mode():
    win = SwingFlightWidget(unit_system=UnitSystem.IMPERIAL)
    try:
        assert win.unit_system == UnitSystem.IMPERIAL
        assert win._speed_spin.suffix() == " mph"
        assert win._mass_spin.suffix() == " lb"
        assert win._speed_spin.minimum() == pytest.approx(45.0)
        assert win._speed_spin.maximum() == pytest.approx(140.0)
        assert win._mass_spin.minimum() == pytest.approx(0.220)
        assert win._mass_spin.maximum() == pytest.approx(0.880)
    finally:
        win.cleanup()
        win.deleteLater()


def test_swing_widget_set_unit_system_toggle(widget):
    """Switching unit system dynamically updates spinboxes and outputs."""
    assert widget.unit_system == UnitSystem.METRIC
    assert widget._speed_spin.suffix() == " m/s"
    assert widget._mass_spin.suffix() == " kg"

    widget._speed_spin.setValue(50.0)  # 50 m/s
    widget._mass_spin.setValue(0.200)  # 0.2 kg

    widget.set_unit_system(UnitSystem.IMPERIAL)
    assert widget.unit_system == UnitSystem.IMPERIAL
    assert widget._speed_spin.suffix() == " mph"
    assert widget._mass_spin.suffix() == " lb"
    assert widget._speed_spin.value() == pytest.approx(50.0 * 2.23694, rel=1e-2)
    assert widget._mass_spin.value() == pytest.approx(0.200 * 2.20462, rel=1e-2)

    # Switch back to metric
    widget.set_unit_system(UnitSystem.METRIC)
    assert widget.unit_system == UnitSystem.METRIC
    assert widget._speed_spin.suffix() == " m/s"
    assert widget._mass_spin.suffix() == " kg"
    assert widget._speed_spin.value() == pytest.approx(50.0, rel=1e-2)
    assert widget._mass_spin.value() == pytest.approx(0.200, rel=1e-2)


def test_swing_widget_imperial_simulation_results():
    win = SwingFlightWidget(unit_system=UnitSystem.IMPERIAL)
    try:
        with _install_mock_pipeline_module():
            win._run_pipeline()

        text = win._results_text.toPlainText()
        assert "240.6 yd" in text
        assert "yd" in win._carry_label.text()
        assert "mph" in win._launch_speed_label.text()
    finally:
        win.cleanup()
        win.deleteLater()
