"""Tests for the neutral-stage golfer renderer."""

import numpy as np
import pytest

pytest.importorskip("pyvista")

from src.shared.python.momentum.render.stage import Limb, Stage, render_stage

pytestmark = [pytest.mark.unit, pytest.mark.requires_gl]

LIMB = Limb("trunk", (0.0, 0.0, 0.9), (0.0, 0.0, 1.5), 0.1, "#1f77b4")


def _pixels(limb: Limb) -> np.ndarray:
    return np.asarray(render_stage(Stage(limbs=(limb,)), size=(312, 270)))


def test_hidden_limb_is_absent_and_ghost_is_fainter() -> None:
    empty = np.asarray(render_stage(Stage(), size=(312, 270)))
    full = _pixels(LIMB)
    ghost = _pixels(LIMB.with_opacity(0.2))
    hidden = _pixels(LIMB.with_opacity(0.0))
    assert np.array_equal(hidden, empty)

    def delta(image: np.ndarray) -> int:
        return int(np.abs(image.astype(int) - empty.astype(int)).sum())

    assert 0 < delta(ghost) < delta(full)


def test_opacity_is_bounded() -> None:
    with pytest.raises(ValueError, match="opacity"):
        LIMB.with_opacity(1.5)
