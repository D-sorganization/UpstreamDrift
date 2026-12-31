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
    }
    labels = dict.fromkeys(
        ("segment_speed_deg_s", "kinetic_energy_J", "joint_power_W", "energy_flow_W"),
        BODIES,
    )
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


def test_a_missing_channel_is_named_and_not_drawn(tmp_path: Path) -> None:
    data = made_up_swing()
    del data.channels["grip_F_ztcf"]
    plots = _plots(data)
    assert "grip_F_ztcf" in plots["work_impulse"].unavailable
    _keep(data, "grip_F")
    index = json.loads(write_plots(data, tmp_path).read_text(encoding="utf-8"))
    entry = next(p for p in index["plots"] if p["id"] == "work_impulse")
    assert entry["status"] == "unavailable" and entry["files"] == []
    assert not (tmp_path / "work_impulse.svg").exists()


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
    _keep(data, "path_force")
    for name in ("a", "b"):
        write_plots(data, tmp_path / name)
    names = sorted(p.name for p in (tmp_path / "a").iterdir())
    assert len(names) == 1 * 3 + 1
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
