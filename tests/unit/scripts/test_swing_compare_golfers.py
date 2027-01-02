"""Golfer panels share cameras across swings; synthetic triangles only."""

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from scripts.swing_compare_kinetics.golfers import PANEL, GolferPanels  # noqa: E402
from src.shared.python.momentum.render.golfer import Surface  # noqa: E402

pytestmark = pytest.mark.unit


class _Stub:
    def __init__(self, shift: float) -> None:
        self.shift = shift

    def surfaces(self, row: float) -> list[Surface]:
        ball = pv.Sphere(radius=0.3, center=(self.shift, 0.0, 1.0))
        return [Surface("b", ball, (1.0, 0.0, 0.0))]


def test_identical_swings_give_identical_pictures() -> None:
    frames = [np.arange(3.0), np.arange(3.0)]
    panels = GolferPanels([_Stub(0.0), _Stub(0.0)], frames)
    first, second = panels.image(0, 0, 1), panels.image(1, 0, 1)
    assert first.shape == (PANEL[1], PANEL[0], 3)
    assert np.array_equal(first, second)
    arrow = (np.array([0, 0, 1.0]), np.array([0, 0.8, 1.6]), "#ffffff")
    assert not np.array_equal(panels.image(0, 0, 1, arrow), first)


def test_rejects_misaligned_frames() -> None:
    with pytest.raises(ValueError, match="aligned"):
        GolferPanels([_Stub(0), _Stub(0)], [np.arange(3), np.arange(2)])
