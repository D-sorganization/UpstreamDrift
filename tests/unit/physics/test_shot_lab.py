"""Synthetic geometric delivery contracts."""

from dataclasses import replace
from math import cos, radians, sin

import pytest

from src.shared.python.physics.shot_lab import Scenario, deliver, simulate

pytestmark = pytest.mark.unit


def test_zero_transfer_and_units() -> None:
    custom = Scenario(open_deg=8, strong_deg=12)
    assert deliver(custom) == deliver(Scenario())
    d = deliver(replace(custom, alignment_gain=0.5, grip_gain=0.25))
    assert d.path_deg == -4
    assert d.face_deg == -7
    assert deliver(Scenario(ball_mm=50)).attack_deg > 0
    with pytest.raises(ValueError):
        Scenario(ball_mm=76)


def test_contact_failures() -> None:
    assert (
        deliver(Scenario(ball_mm=75, clearance_mm=0, attack_deg=-5)).status == "ground"
    )
    assert deliver(Scenario(strike_toe_mm=60)).status == "miss"


def test_world_rotation_and_mirror() -> None:
    pytest.importorskip("upstream_physics")
    s = Scenario(open_deg=5, alignment_gain=1, strong_deg=-6, grip_gain=0.5)
    a, b, c = (simulate(x) for x in (s, replace(s, left=True), replace(s, aim_deg=8)))
    assert a and b and c
    assert a.right_m == pytest.approx(-b.right_m, abs=1e-7)
    angle = radians(8)
    assert c.right_m == pytest.approx(a.forward_m * sin(angle) + a.right_m * cos(angle))
    assert c.apex_m == pytest.approx(a.apex_m)
    assert c.start_deg == pytest.approx(a.start_deg + 8)
