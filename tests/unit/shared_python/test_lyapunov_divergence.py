"""Regression tests for the two Lyapunov plot consumers (#18173)."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from src.shared.python.analysis.orchestrator import AnalysisOrchestrator
from src.shared.python.validation_pkg.statistical_analysis import StatisticalAnalyzer


pytestmark = pytest.mark.unit


@pytest.fixture
def trace() -> tuple[MagicMock, StatisticalAnalyzer]:
    times = np.arange(180) / 100
    velocity = np.random.default_rng(18173).normal(size=(len(times), 1))
    zeros = np.zeros_like(velocity)
    recorder = MagicMock()
    recorder.get_time_series.side_effect = lambda key: (
        times,
        velocity if key == "joint_velocities" else zeros,
    )
    return recorder, StatisticalAnalyzer(times, zeros, velocity, zeros)


def test_headless_curve_matches_scalar_fit(
    trace: tuple[MagicMock, StatisticalAnalyzer],
) -> None:
    recorder, analyzer = trace
    plot = AnalysisOrchestrator(recorder).get_plot_data("lyapunov_exponent")
    assert not plot.is_empty, plot.metadata
    (curve,) = plot.series
    np.testing.assert_allclose(curve.x, np.arange(50) / 100)
    expected = analyzer.estimate_lyapunov_exponent(
        analyzer.joint_velocities[:, 0], tau=5
    )
    assert plot.metadata["estimated_mle"] == pytest.approx(expected)
    assert np.polyfit(curve.x, curve.y, 1)[0] == pytest.approx(expected)


def test_desktop_plots_the_same_curve_and_fit(
    trace: tuple[MagicMock, StatisticalAnalyzer],
) -> None:
    Figure = pytest.importorskip("matplotlib.figure").Figure
    from src.shared.python.plotting import GolfSwingPlotter

    recorder, _ = trace
    figure = Figure(figsize=(3.9, 8.44), dpi=100)
    GolfSwingPlotter(recorder, enable_cache=False).plot_lyapunov_exponent(figure)
    (axes,) = figure.axes
    assert len(axes.lines) == 2, [text.get_text() for text in axes.texts]
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    title = axes.title.get_window_extent(canvas.get_renderer())
    assert title.x0 >= 0 and title.x1 <= figure.bbox.width
    points, fit = axes.lines
    plot = AnalysisOrchestrator(recorder).get_plot_data("lyapunov_exponent")
    (curve,) = plot.series
    np.testing.assert_allclose(points.get_xdata(), curve.x)
    np.testing.assert_allclose(points.get_ydata(), curve.y)
    slope, intercept = np.polyfit(curve.x, curve.y, 1)
    np.testing.assert_allclose(fit.get_ydata(), slope * np.asarray(curve.x) + intercept)


def test_excluded_rows_cannot_supply_spurious_neighbors(
    trace: tuple[MagicMock, StatisticalAnalyzer],
) -> None:
    _, analyzer = trace
    # With four rows and exclusion radius one, the nearest legal pairs
    # are 0→2, 1→3, 2→0, 3→1. Only the outer pair 0↔2 survives lag one.
    t, divergence, slope = analyzer.compute_lyapunov_divergence(
        np.array([0.0, 1.0, 3.0, 7.0]), dim=1, window=1
    )
    np.testing.assert_allclose(t, [0.0, 0.01])
    np.testing.assert_allclose(divergence, [np.log(18) / 2, np.log(6)])
    assert slope == pytest.approx(np.log(2) / 0.02)


@pytest.mark.parametrize("data", [np.ones(180), np.arange(62), np.array([])])
def test_no_fit_without_two_supported_lags(
    trace: tuple[MagicMock, StatisticalAnalyzer], data: np.ndarray
) -> None:
    _, analyzer = trace
    t, divergence, slope = analyzer.compute_lyapunov_divergence(data, tau=5)
    assert t.size == divergence.size == 0
    assert slope == 0.0


def test_only_rows_with_eligible_neighbors_contribute(
    trace: tuple[MagicMock, StatisticalAnalyzer],
) -> None:
    _, analyzer = trace
    # Row 2 has no neighbor outside radius two. It cannot default to row 0.
    # Eligible nearest pairs at lag zero are 0↔3 and 1↔4.
    data = np.array([0.0, 1.0, 2.0, 4.0, 9.0])
    _, divergence, slope = analyzer.compute_lyapunov_divergence(data, dim=1, window=2)
    np.testing.assert_allclose(divergence, [np.log(32) / 2, np.log(8)])
    assert analyzer.estimate_lyapunov_exponent(data, dim=1, window=2) == pytest.approx(
        slope
    )


@pytest.mark.parametrize("dt", [0.0, -0.01, np.nan, 0.5])
def test_invalid_or_too_slow_sampling_has_no_fit(
    trace: tuple[MagicMock, StatisticalAnalyzer], dt: float
) -> None:
    _, analyzer = trace
    analyzer.dt = dt
    times, means, slope = analyzer.compute_lyapunov_divergence(np.arange(120))
    assert times.size == means.size == 0
    assert slope == 0.0
