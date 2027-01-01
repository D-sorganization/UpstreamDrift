"""Synthetic reference-axis regressions for the review of PR #18413."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from src.tools.swing_report_package.report_plots import (
    Plot,
    PlotData,
    build_plots,
    write_plots,
)

pytestmark = pytest.mark.unit
REFERENCE_CHANNELS = ("tour_mean_deg", "tour_low_deg", "tour_high_deg")


@pytest.fixture
def reference_data() -> PlotData:
    """Two named scalar angles with distinguishable curves and a reference band."""
    time = np.linspace(0.0, 1.0, 4)
    swing = np.column_stack((time, 2 * time))
    mean = swing + (3, 7)
    channels = dict(zip(REFERENCE_CHANNELS, (mean, mean - 1, mean + 1), strict=True))
    channels["swing_deg"] = swing
    labels: dict[str, tuple[str, ...]] = dict.fromkeys(channels, ("pelvis", "thorax"))
    return PlotData(time, channels, labels, synthetic=True)


def _reference(data: PlotData) -> Plot:
    return next(
        plot for plot in build_plots(data) if plot.plot_id == "reference_overlay"
    )


@pytest.mark.parametrize("name", REFERENCE_CHANNELS)
@pytest.mark.parametrize(
    "labels", [None, ("pelvis",), ("thorax", "pelvis"), ("pelvis", "club")]
)
def test_incompatible_reference_axes_are_unavailable(
    reference_data: PlotData, name: str, labels: tuple[str, ...] | None
) -> None:
    if labels is None:
        del reference_data.labels[name]
    else:
        reference_data.labels[name] = labels
    # These layouts satisfy PlotData's general contract, despite equal raw shapes.
    data = replace(reference_data)
    plot = _reference(data)
    assert name in plot.unavailable
    assert not plot.panels


def test_multiple_components_per_angle_are_unavailable(
    reference_data: PlotData,
) -> None:
    for name, values in reference_data.channels.items():
        reference_data.channels[name] = np.stack((values, values + 100), axis=-1)
    plot = _reference(replace(reference_data))
    assert "swing_deg" in plot.unavailable
    assert not plot.panels


def test_unlabelled_band_does_not_abort_the_report(
    reference_data: PlotData, tmp_path: Path
) -> None:
    for name in ("tour_low_deg", "tour_high_deg"):
        del reference_data.labels[name]
    for name in ("path_force_N", "path_force_ztcf_N", "path_force_zvcf_N"):
        reference_data.channels[name] = np.ones(4)
    index = json.loads(
        write_plots(replace(reference_data), tmp_path).read_text(encoding="utf-8")
    )
    entries = {entry["id"]: entry for entry in index["plots"]}
    reference = entries["reference_overlay"]
    assert reference["status"] == "unavailable"
    assert "tour_low_deg" in reference["reason"]
    assert reference["files"] == []
    assert not (tmp_path / "reference_overlay.svg").exists()
    assert entries["hand_path_forces"]["status"] == "done"
    assert (tmp_path / "hand_path_forces.svg").is_file()


def test_matching_axes_preserve_each_reference_curve_and_band(
    reference_data: PlotData, tmp_path: Path
) -> None:
    write_plots(reference_data, tmp_path)
    document = json.loads(
        (tmp_path / "reference_overlay.json").read_text(encoding="utf-8")
    )
    for i, panel in enumerate(document["panels"]):
        assert panel["title"] == reference_data.labels["swing_deg"][i].title()
        assert panel["lines"][1]["y"] == pytest.approx(
            reference_data.channels["tour_mean_deg"][:, i]
        )
        for edge in ("low", "high"):
            assert panel["band"][edge] == pytest.approx(
                reference_data.channels[f"tour_{edge}_deg"][:, i]
            )


def test_single_unlabelled_scalar_angle_remains_available() -> None:
    time = np.linspace(0.0, 1.0, 4)
    channels = {"swing_deg": time, "tour_mean_deg": time + 1}
    plot = _reference(PlotData(time, channels, synthetic=True))
    assert not plot.unavailable
    assert len(plot.panels) == 1
    assert plot.panels[0].title == "Angle"
