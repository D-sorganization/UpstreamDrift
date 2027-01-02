"""Lower-on-upper interface wrench comparison (synthetic data only, #18504)."""

import json

import numpy as np
import pytest

from src.shared.python.momentum.interface_compare import series as s

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def wire():
    return json.loads(json.dumps(s.synthetic_comparison()))


def test_extract_gives_aligned_components_for_both_swings(wire):
    loads = s.extract(wire)
    rows = len(wire["phase"])
    for quantity in ("force", "moment"):
        load = loads[quantity]
        for name in ("subject", "reference", "difference_normalised"):
            assert getattr(load, name).shape == (4, rows)
        assert np.nanmax(load.subject[3]) > 0


def test_missing_load_is_a_gap_and_never_zero(wire):
    load = s.extract(wire)["force"]
    gap = np.isnan(load.subject[3])
    assert gap.any()
    assert np.isnan(load.subject[:, gap]).all()


def test_missing_interface_is_rejected(wire):
    with pytest.raises(ValueError, match="thoracic"):
        s.extract({**wire, "traces": []})


def test_load_status_labels(wire):
    frames = wire["subject"]["frames"]
    assert s.load_status(frames[0], "thoracic") == "Not Determinable"
    assert s.load_status(frames[-1], "thoracic") == "Estimated"
    load = {**frames[-1]["interfaces"]["thoracic"], "estimated": False}
    assert s.load_status({"interfaces": {"thoracic": load}}, "thoracic") == "Determined"
    load["determinable"] = False
    assert "Combined" in s.load_status({"interfaces": {"thoracic": load}}, "thoracic")


def test_shared_reference_is_the_maximum_of_both_swings(wire):
    loads = s.extract(wire)
    force, moment = s.shared_references(loads)
    assert force == pytest.approx(
        max(
            np.nanmax(loads["force"].subject[3]), np.nanmax(loads["force"].reference[3])
        )
    )
    assert moment > 0


def test_figures_and_side_panel(wire):
    plots = pytest.importorskip("src.shared.python.momentum.interface_compare.plots")
    loads = s.extract(wire)
    figure = plots.wrench_figure(wire, loads["force"])
    assert figure.size[0] >= 1600
    assert plots.side_panel(wire, loads, 10).width == 672


def test_command_writes_plots_and_avatar_stills(tmp_path):
    pytest.importorskip("pyvista")
    from src.shared.python.momentum.interface_compare.__main__ import main

    main(["--out", str(tmp_path)])
    names = {p.name for p in tmp_path.glob("*.png")}
    assert {"force.png", "moment.png", "avatars_impact.png"} <= names
