"""Replay, source isolation and convergence on synthetic setup inputs."""

from dataclasses import replace
from statistics import mean

import pytest

from src.shared.python.physics.shot_lab import Scenario, deliver
from src.shared.python.physics.shot_sampling import Spreads, sample

pytestmark = pytest.mark.unit


def test_replay_and_source_isolation() -> None:
    s = Scenario(open_deg=9, alignment_gain=0.5)
    specs = Spreads()
    both = sample(s, specs, seed=12, count=30)
    assert both == sample(s, specs, seed=12, count=30)
    setup = sample(s, specs, seed=12, count=30, residual=False)
    residual = sample(s, specs, seed=12, count=30, setup=False)
    for a, b, c in zip(both, setup, residual, strict=True):
        assert a == replace(
            b,
            residual_face_deg=c.residual_face_deg,
            residual_path_deg=c.residual_path_deg,
            strike_toe_mm=c.strike_toe_mm,
            strike_high_mm=c.strike_high_mm,
        )
        assert deliver(a).path_deg == pytest.approx(
            deliver(b).path_deg + c.residual_path_deg
        )
        assert abs(a.open_deg) <= 10
    assert sample(s, specs, seed=42, count=1, setup=False, residual=False) == [s]
    assert all("assumed" in key.lower() for key in specs.labels())


def test_convergence() -> None:
    shots = sample(Scenario(), Spreads(), seed=321, count=10000)
    for n in (1000, 10000):
        assert abs(mean(s.aim_deg for s in shots[:n])) < 4 * Spreads().aim_deg / n**0.5
    with pytest.raises(ValueError):
        Spreads(aim_deg=-1)
