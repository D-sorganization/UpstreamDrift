"""Swing-plane overlays driven from the exported swing, into the 3D scene (#16057).

FSP quad, ISP disc/ribbon and the MacKenzie net-force arrows reach the MuJoCo
render itself; the clubhead path, the grip point and the club mass are the
model's own, so nothing here is a plotted stand-in.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.shared.python.force_overlay.glyphs import ForceGlyphStyle
from src.shared.python.force_overlay.swing_plane_glyphs import SwingPlaneLook
from src.tools.native_viewer_export import cli
from src.tools.native_viewer_export.swing_plane_feed import (
    club_head_velocity,
    fsp_plane_of,
    isp_planes_of,
    mackenzie_net_force_n,
    plane_series,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
BASE = ["--bundle", "b.npz", "--out", "o", "--swing", "s"]

TILT = math.radians(35.0)
CENTRE = np.array([0.05, 0.4, 0.9])
IN_X = np.array([1.0, 0.0, 0.0])
IN_Y = np.array([0.0, math.cos(TILT), math.sin(TILT)])
NORMAL = np.array([0.0, -math.sin(TILT), math.cos(TILT)])
RADIUS, OMEGA, MASS = 0.55, 9.0, 0.200


def _arc(steps: int = 25, dt: float = 0.004) -> tuple[np.ndarray, np.ndarray]:
    times = np.arange(steps, dtype=float) * dt
    angle = OMEGA * times
    head = CENTRE + RADIUS * (
        np.cos(angle)[:, None] * IN_X + np.sin(angle)[:, None] * IN_Y
    )
    return times, head


def _unit(v: np.ndarray) -> np.ndarray:
    return np.asarray(v, float) / np.linalg.norm(np.asarray(v, float))


def test_the_fsp_normal_recovers_the_plane_the_arc_lies_in() -> None:
    times, head = _arc()
    fsp = fsp_plane_of(head, times)
    assert _unit(fsp.normal) == pytest.approx(NORMAL, abs=1e-9)
    assert abs(float(np.dot(np.asarray(fsp.origin_m) - CENTRE, NORMAL))) < 1e-12
    assert fsp.plane_kind == "kwon_fsp"


def test_the_clubhead_velocity_is_the_recorded_path_s_own_rate() -> None:
    times, head = _arc()
    speed = club_head_velocity(times, head)
    exact = (
        RADIUS
        * OMEGA
        * (
            -np.sin(OMEGA * times)[:, None] * IN_X
            + np.cos(OMEGA * times)[:, None] * IN_Y
        )
    )
    assert speed[2:-2] == pytest.approx(exact[2:-2], abs=2e-3)
    assert speed.shape == head.shape


def test_each_isp_plane_spans_the_shaft_and_the_head_velocity() -> None:
    times, head = _arc()
    grip = CENTRE - 0.9 * IN_X
    planes = isp_planes_of(head, np.tile(grip, (head.shape[0], 1)), times)
    assert len(planes) == head.shape[0]
    for plane, point in zip(planes, head, strict=True):
        assert np.asarray(plane.origin_m) == pytest.approx(point, abs=1e-12)
        shaft = _unit(point - grip)
        assert abs(float(np.dot(plane.normal, shaft))) == pytest.approx(0.0, abs=1e-9)


def test_the_net_force_is_mass_times_the_club_com_acceleration() -> None:
    accel = np.array([[1.0, -2.0, 3.0], [0.5, 0.0, -9.0]])
    assert mackenzie_net_force_n(MASS, accel) == pytest.approx(MASS * accel)
    with pytest.raises(ValueError):
        mackenzie_net_force_n(0.0, accel)
    with pytest.raises(ValueError):
        mackenzie_net_force_n(MASS, np.array([[np.nan, 0.0, 0.0]]))


def _style() -> ForceGlyphStyle:
    # A floor under the 0.75 N test force, so the arrow is drawn and not filtered.
    return ForceGlyphStyle(
        force_scale_m_per_n=0.01,
        max_length_m=5.0,
        min_length_m=0.001,
        magnitude_floor_n=1e-3,
    )


def test_the_series_draws_one_disc_per_state_plus_the_quad_and_ribbon() -> None:
    times, head = _arc()
    grip = np.tile(CENTRE - 0.9 * IN_X, (head.shape[0], 1))
    forces = np.tile(np.array([1.0, 2.0, 3.0]) * MASS, (head.shape[0], 1))
    series = plane_series(head, grip, forces, times, SwingPlaneLook(), _style())
    first = series.at(0)
    assert len(first.discs) == 1
    assert np.asarray(first.discs[0].centre) == pytest.approx(head[0], abs=1e-9)
    assert len(first.wires) == 4 + 4  # the FSP quad plus the ISP ribbon rail to state 1
    assert [a.label for a in first.arrows] == ["swing_plane:mackenzie_net"]
    assert first.arrows[0].magnitude == pytest.approx(MASS * math.sqrt(14.0))


def test_a_zero_net_force_draws_no_arrow_rather_than_a_stub() -> None:
    times, head = _arc()
    grip = np.tile(CENTRE - 0.9 * IN_X, (head.shape[0], 1))
    series = plane_series(
        head, grip, np.zeros((head.shape[0], 3)), times, SwingPlaneLook(), _style()
    )
    assert series.at(3).arrows == ()


def test_the_overlays_default_off_and_parse() -> None:
    parser = cli.build_parser()
    assert parser.parse_args(BASE).swing_plane_3d is False
    assert parser.parse_args(BASE).hand_nullspace == "off"
    assert parser.parse_args([*BASE, "--swing-plane-3d"]).swing_plane_3d
    assert (
        parser.parse_args([*BASE, "--hand-nullspace", "ztcf"]).hand_nullspace == "ztcf"
    )
    assert (
        parser.parse_args(
            [
                *BASE,
                "--hand-nullspace",
                "zvcf",
                "--hand-nullspace-objective",
                "min_squared_force",
            ]
        ).hand_nullspace_objective
        == "min_squared_force"
    )
    with pytest.raises(SystemExit):
        parser.parse_args([*BASE, "--hand-nullspace", "guess"])
