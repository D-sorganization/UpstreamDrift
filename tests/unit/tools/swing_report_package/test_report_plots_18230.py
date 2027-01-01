"""Advanced report plots on a made-up swing with known answers (#18230)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from src.tools.swing_report_package.report_plots import (
    PlotData,
    build_plots,
    write_plots,
)

pytestmark = pytest.mark.unit

BODIES = ("pelvis", "thorax", "lead arm", "club")


def made_up_swing(samples: int = 241) -> PlotData:
    """Smooth curves; the grip force is 100 N drift plus 50 N control along x."""
    t = np.linspace(0.0, 1.2, samples)

    def bump(centre: float, width: float) -> np.ndarray:
        return np.exp(-(((t - centre) / width) ** 2))

    peaks = zip((0.93, 0.97, 1.0, 1.05), (450, 650, 900, 2100), strict=True)
    speed = np.stack([size * bump(at, 0.09) for at, size in peaks], axis=1)
    along_x = np.array([1.0, 0.0, 0.0])
    velocity = t[:, None] * along_x
    turn = 50 * bump(0.85, 0.25)
    split = 0.5 + 0.35 * np.tanh((t - 0.9) / 0.08)
    up = 800 + 500 * bump(1.0, 0.08)
    foot = np.stack([up * split, up * (1 - split)], axis=1)[..., None]
    axis = np.stack([np.cos(t), 0 * t, np.sin(t)], axis=1)
    channels = {
        "segment_speed_deg_s": speed,
        "kinetic_energy_J": (speed / 200) ** 2,
        "joint_power_W": np.gradient(speed, t, axis=0) / 10,
        "energy_flow_W": speed - 200,
        "hands_vel": velocity,
        "grip_F": np.tile(150 * along_x, (samples, 1)),
        "grip_F_ztcf": np.tile(100 * along_x, (samples, 1)),
        "grip_F_zvcf": np.tile(50 * along_x, (samples, 1)),
        "path_force_N": np.where(t > 0.5, 150.0, np.nan),
        "path_force_ztcf_N": np.where(t > 0.5, 100.0, np.nan),
        "path_force_zvcf_N": np.where(t > 0.5, 50.0, np.nan),
        "drift_control_ratio": np.full(samples, 2.0),
        "external_F": foot * [0.1, 0.05, 1.0],
        "cop_xy_m": np.stack([0.3 * split, 0.05 * np.sin(5 * t)], axis=1),
        "com_xy_m": np.stack([0.1 + 0.1 * split, 0.02 + 0 * t], axis=1),
        "closure_deg_s": 2000 * bump(1.05, 0.06),
        "screw_pitch_m": 0.05 * np.sin(4 * t),
        "axis_direction": axis,
        "x_factor_deg": turn,
        "sway_m": 0.08 * np.sin(5 * t),
        "swing_deg": np.stack([turn, 2 * turn], axis=1),
        "tour_mean_deg": np.stack([turn + 5, 2 * turn - 8], axis=1),
    }
    labels: dict[str, tuple[str, ...]] = dict.fromkeys(
        ("segment_speed_deg_s", "kinetic_energy_J", "joint_power_W", "energy_flow_W"),
        BODIES,
    )
    labels["external_F"] = ("lead foot", "trail foot")
    labels |= dict.fromkeys(("swing_deg", "tour_mean_deg"), ("pelvis", "thorax"))
    events = {"top": 0.8, "impact": 1.05}
    classes = dict.fromkeys(channels, "estimated")
    return PlotData(t, channels, labels, events, classes, synthetic=True)


def _keep(data: PlotData, *prefixes: str) -> None:
    """Drop the other channels, so that a test draws few figures."""
    for name in [name for name in data.channels if not name.startswith(prefixes)]:
        del data.channels[name]


def _plots(data: PlotData) -> dict:
    return {plot.plot_id: plot for plot in build_plots(data)}


def _line(plot, panel: int, label: str):
    return next(line for line in plot.panels[panel].lines if line.label == label)


def test_a_complete_swing_gives_every_plot() -> None:
    plots = _plots(made_up_swing())
    assert list(plots) == [
        "kinematic_sequence",
        "energy_power",
        "work_impulse",
        "hand_path_forces",
        "ground_reaction",
        "drift_control",
        "screw_axis",
        "phase_plots",
        "reference_overlay",
    ]
    assert not [plot.unavailable for plot in plots.values() if plot.unavailable]


def test_the_sequence_names_the_peak_order_before_impact() -> None:
    note = _plots(made_up_swing())["kinematic_sequence"].note
    assert "pelvis, thorax, lead arm, club" in note
    assert "at 120, 80, 50, 0 ms before impact" in note


def test_work_and_impulse_match_the_closed_form() -> None:
    """150 N with v = t does 150 * 1.2**2 / 2 = 108 J; the parts add up."""
    plot = _plots(made_up_swing())["work_impulse"]
    ends = [_line(plot, 1, k).y[-1] for k in ("Total", "Drift", "Control")]
    assert ends == pytest.approx([108.0, 72.0, 36.0], rel=1e-9)
    # At rest the path has no direction, so the first half step of 5 ms is empty.
    assert _line(plot, 2, "Total").y[-1] == pytest.approx(150 * (1.2 - 0.0025))


def test_time_runs_from_impact_and_axis_tilt_is_from_horizontal() -> None:
    plot = _plots(made_up_swing())["screw_axis"]
    tilt = _line(plot, 2, "Axis tilt")
    assert (tilt.x[0], tilt.x[-1]) == pytest.approx((-1.05, 0.15))
    assert tilt.y[-1] == pytest.approx(np.degrees(1.2))


def test_the_phase_plot_uses_the_time_derivative() -> None:
    data = made_up_swing()
    data.channels["x_factor_deg"] = 30 * data.time_s
    line = _plots(data)["phase_plots"].panels[0].lines[0]
    assert line.y == pytest.approx(np.full(241, 30.0))


def test_a_missing_channel_is_named_and_not_drawn(tmp_path: Path) -> None:
    data = made_up_swing()
    del data.channels["grip_F_ztcf"]
    assert "grip_F_ztcf" in _plots(data)["drift_control"].unavailable
    _keep(data, "grip_F")
    index = json.loads(write_plots(data, tmp_path).read_text(encoding="utf-8"))
    entry = next(p for p in index["plots"] if p["id"] == "drift_control")
    assert entry["status"] == "unavailable" and entry["files"] == []
    assert not (tmp_path / "drift_control.svg").exists()


def test_a_reference_band_needs_spread_data() -> None:
    data = made_up_swing()
    plot = _plots(data)["reference_overlay"]
    assert "no spread data" in plot.note and plot.panels[0].band is None
    mean = data.channels["tour_mean_deg"]
    data.channels.update(tour_low_deg=mean - 4, tour_high_deg=mean + 4)
    data.labels.update(tour_low_deg=BODIES[:2], tour_high_deg=BODIES[:2])
    plot = _plots(data)["reference_overlay"]
    assert plot.panels[1].band is not None and "no spread" not in plot.note


@pytest.mark.parametrize("name", ["tour_mean_deg", "tour_low_deg"])
def test_mismatched_reference_curves_are_unavailable_with_a_reason(name: str) -> None:
    data = made_up_swing()
    _keep(data, "swing_deg", "tour_mean_deg")
    data.channels["tour_low_deg"] = data.channels["tour_mean_deg"] - 1
    data.channels["tour_high_deg"] = data.channels["tour_mean_deg"] + 1
    data.channels[name] = data.channels[name][:, :1]
    plot = _plots(data)["reference_overlay"]
    assert plot.unavailable and name in plot.unavailable
    assert not plot.panels


def test_only_the_largest_lines_are_drawn_and_the_rest_are_named() -> None:
    data = made_up_swing()
    sizes = np.arange(1.0, 10.0)
    data.channels["joint_power_W"] = np.ones((241, 1)) * sizes
    data.labels["joint_power_W"] = tuple(f"j{i}" for i in range(9))
    plot = _plots(data)["energy_power"]
    assert [x.label for x in plot.panels[0].lines] == [f"j{i}" for i in range(3, 9)]
    assert "j0, j1, j2" in plot.note


def test_files_are_repeatable_and_the_data_matches_the_picture(tmp_path: Path) -> None:
    data = made_up_swing()
    _keep(data, "path_force", "external_F", "cop", "com", "swing", "tour")
    mean = data.channels["tour_mean_deg"]
    data.channels.update(tour_low_deg=mean - 4, tour_high_deg=mean + 4)
    data.labels.update(tour_low_deg=BODIES[:2], tour_high_deg=BODIES[:2])
    for name in ("a", "b"):
        write_plots(data, tmp_path / name)
    names = sorted(p.name for p in (tmp_path / "a").iterdir())
    assert len(names) == 3 * 3 + 1
    for name in names:
        first, second = ((tmp_path / k / name).read_bytes() for k in ("a", "b"))
        assert first == second, name
    text = (tmp_path / "a" / "hand_path_forces.json").read_text(encoding="utf-8")
    line = json.loads(text)["panels"][0]["lines"][0]
    assert line["y"][0] is None and line["y"][-1] == 150.0
    assert "Made-up data" in json.loads(text)["note"]


def test_bad_time_and_shapes_are_refused() -> None:
    good = made_up_swing()
    with pytest.raises(ValueError, match="increase"):
        PlotData(good.time_s[::-1], good.channels, good.labels)
    with pytest.raises(ValueError, match="hands_vel"):
        PlotData(good.time_s, {"hands_vel": np.zeros((5, 3))})
    with pytest.raises(ValueError, match="labels"):
        PlotData(
            good.time_s,
            {"joint_power_W": np.zeros((241, 3))},
            {"joint_power_W": BODIES},
        )
