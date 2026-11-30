"""The side-panel title clears the stacked charts and their legends (#16082)."""

from __future__ import annotations

import numpy as np
import pytest

from src.tools.native_viewer_export.side_panel_compositor import render_panel
from tests.unit.tools.native_viewer_export.test_side_panel_compositor import _series

pytestmark = pytest.mark.unit

#: title and legend text are pure white; spines and grid are translucent
_TEXT_LEVEL = 200


def _text_rows(rgba: np.ndarray, x0: int, x1: int) -> np.ndarray:
    """Rows holding white text between columns ``x0`` and ``x1``."""
    band = rgba[:, x0:x1, :3]
    return np.flatnonzero((band >= _TEXT_LEVEL).all(axis=2).any(axis=1))


@pytest.mark.parametrize("size", [(435, 720), (240, 360), (218, 360)])
def test_title_ends_above_the_first_chart_and_its_legend(size) -> None:
    """At the export's 720p and 360p panel sizes the title never overlaps."""
    width, height = size
    panel = render_panel(_series(), width, height, title="Frame-resolved series")
    first = panel.maps[0]
    rows = _text_rows(panel.rgba, first.x0 + 2, first.x1 - 2)
    assert rows.size and rows[0] < first.y0, "the title is drawn above the charts"
    title_end = rows[0] + np.flatnonzero(np.diff(rows) > 1)[0]
    assert title_end < first.y0  # the title block stops before the top chart
    assert rows[0] > 0  # and is not clipped at the canvas edge


def test_untitled_panel_keeps_its_charts_near_the_top() -> None:
    """No title, no reserved band: the top chart starts within 3 % of the top."""
    panel = render_panel(_series(), 435, 720)
    assert panel.maps[0].y0 <= 0.03 * 720
