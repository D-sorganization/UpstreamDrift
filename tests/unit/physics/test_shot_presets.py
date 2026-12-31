"""Nominal acceptance declared before selecting illustrative gains."""

from math import radians, tan

import pytest

from src.shared.python.physics.shot_lab import simulate
from src.shared.python.physics.shot_presets import preset, retention

pytestmark = pytest.mark.unit
APEX_MARGIN_M = 3.0


def test_shape_and_share() -> None:
    pytest.importorskip("upstream_physics")
    fade = simulate(preset("fade"))
    draw = simulate(preset("draw"))
    assert fade and draw
    assert fade.start_deg < 0 < draw.start_deg
    assert fade.right_m > fade.forward_m * tan(radians(fade.start_deg))
    assert draw.right_m == pytest.approx(-fade.right_m)
    assert retention("fade", [fade, draw, None]) == pytest.approx(1 / 3)


def test_height_at_fixed_speed() -> None:
    pytest.importorskip("upstream_physics")
    scenarios = [preset(k) for k in ("low", "neutral", "high")]
    assert len({s.speed_mps for s in scenarios}) == 1
    low, neutral, high = map(simulate, scenarios)
    assert low and neutral and high
    assert low.apex_m + APEX_MARGIN_M < neutral.apex_m < high.apex_m - APEX_MARGIN_M
    assert retention("high", [low, high], neutral=neutral) == 0.5
