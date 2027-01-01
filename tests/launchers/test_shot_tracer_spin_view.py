"""PyQt Shot Tracer spin-axis readout and illustrative impact parity (#18320)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.shared.python.physics.ball_flight_spin_view import (
    build_spin_readout,
    spin_axis_unit,
)

pytestmark = pytest.mark.unit


def test_shot_tracer_shows_spin_readout_and_illustrative_impact(tracer_widget) -> None:
    assert tracer_widget.spin_readout is None
    assert tracer_widget.spin_illustrative_badge.text() == "Illustrative"
    tracer_widget.spin_spin.setValue(3000.0)
    tracer_widget.spin_axis_spin.setValue(12.0)
    result = MagicMock()
    result.carry_distance = 100.0
    result.max_height = 50.0
    result.flight_time = 5.0
    result.landing_angle = 45.0
    result.lateral_deviation = 14.2
    result.to_position_array.return_value = []
    with (
        patch("src.launchers.shot_tracer.UnifiedLaunchConditions"),
        patch(
            "src.launchers.shot_tracer.compare_models",
            return_value={"Mock Model": result},
        ),
    ):
        tracer_widget._run_comparison()

    readout = tracer_widget.spin_readout
    assert readout == build_spin_readout(3000.0, 12.0, 14.2)
    text = tracer_widget.spin_readout_label.text()
    assert "3000 RPM" in text
    assert "+12.0°" in text
    assert "Draw / hook" in text
    assert "1/60 real speed" in text
    assert tracer_widget.spin_canvas._tilt_deg == pytest.approx(12.0)
    assert tracer_widget.spin_canvas._rev_per_sec == pytest.approx(3000.0 / 60.0 / 60.0)
    peak = tracer_widget.compression_canvas.frame_at(0.41)
    assert peak["phase"] == "contact"
    assert peak["compression"] == pytest.approx(1.0)
    assert peak["illustrative"] is True


def test_shot_tracer_clear_resets_spin_view(tracer_widget) -> None:
    tracer_widget.spin_readout = {"stale": True}
    tracer_widget.spin_readout_label.setText("stale")
    tracer_widget._clear_visualization()
    assert tracer_widget.spin_readout is None
    assert "Run a comparison" in tracer_widget.spin_readout_label.text()


def test_shot_tracer_canvases_paint_without_error(tracer_widget) -> None:
    tracer_widget.spin_canvas.set_readout(12.0, list(spin_axis_unit(12.0)), 0.72)
    tracer_widget.compression_canvas.set_cycle_pos(0.41)
    for canvas in (tracer_widget.spin_canvas, tracer_widget.compression_canvas):
        image = canvas.grab().toImage()
        assert image.width() > 0 and image.height() > 0
