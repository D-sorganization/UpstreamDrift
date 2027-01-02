"""Tests for the side-panel line plots."""

import numpy as np
import pytest

from src.shared.python.momentum.render.plots import Series, line_panel

pytestmark = pytest.mark.unit

TIME = np.linspace(0.0, 1.0, 11)


def test_panel_has_requested_size_and_cursor_moves() -> None:
    series = [Series("Turn (deg)", {"shoulders": np.linspace(-90, 90, 11)})]
    first = line_panel(TIME, series, cursor_s=0.2)
    second = line_panel(TIME, series, cursor_s=0.8)
    assert first.size == (672, 700)
    assert first.tobytes() != second.tobytes()


def test_at_most_three_plots() -> None:
    series = [Series("y", {"a": TIME})] * 4
    with pytest.raises(ValueError, match="three"):
        line_panel(TIME, series, cursor_s=0.0)


def test_series_length_must_match_time() -> None:
    with pytest.raises(ValueError, match="length"):
        line_panel(TIME, [Series("y", {"a": TIME[:-1]})], cursor_s=0.0)
