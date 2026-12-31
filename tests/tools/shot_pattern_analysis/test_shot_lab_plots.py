"""Headless Shot Lab comparison checks."""

import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("upstream_physics")

from src.tools.shot_pattern_analysis.shot_lab import compare

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", ["fade", "draw", "low", "high"])
def test_comparison(name: str) -> None:
    figure = compare(name, seed=42, count=6)
    assert len(figure.axes) == 4
    for ax in figure.axes:
        assert "Simulated" in ax.get_title()
        assert "distance unvalidated (#15443)" in ax.get_title()
        assert ax.get_legend_handles_labels()[1][:2] == ["Neutral", name.title()]
    labels = " ".join(t.get_text() for t in figure.texts)
    for text in (
        "Assumed variability",
        "Golfer does not adapt",
        "Face-to-Path",
        "Start",
        "Strike",
        "Seed 42",
        "Retention",
    ):
        assert text in labels
