"""Lower-on-upper interface wrench comparison (synthetic data only, #18504)."""

import json
from importlib.util import find_spec

import numpy as np
import pytest

from src.shared.python.momentum.interface_compare import series as s

pytestmark = pytest.mark.unit


def _wire_sample():
    """Independent wire contract with a gap and a known 3-4-5 vector."""
    traces = []
    for quantity, unit, scale in (
        ("force", "N", "body weight"),
        ("moment", "N m", "body weight x height"),
    ):
        for axis, value in zip(("x", "y", "z", "magnitude"), (3, 4, 0, 5), strict=True):
            traces.append(
                {
                    "key": f"thoracic.{quantity}.{axis}",
                    "unit": unit,
                    "normalised_unit": scale,
                    "estimated": True,
                    "subject": [None] + [2 * value] * 10,
                    "reference": [None] + [value] * 10,
                    "subject_normalised": [None] + [value / 50] * 10,
                    "reference_normalised": [None] + [value / 100] * 10,
                    "difference_normalised": [None] + [value / 100] * 10,
                    "uncertainty_normalised": [None] + [0.01] * 10,
                }
            )
    load = {"determinable": True, "estimated": True}
    return {
        "phase": np.linspace(0, 1, 11).tolist(),
        "events": ["address", "impact"],
        "limits": ["Synthetic data"],
        "upper_lower_interface": "thoracic",
        "subject": {"frames": [{"interfaces": {}}, {"interfaces": {"thoracic": load}}]},
        "reference": {"frames": [{"interfaces": {"thoracic": dict(load)}}]},
        "traces": traces,
    }


_providers = [_wire_sample]
if find_spec("src.shared.python.momentum.core.compare") is not None:
    _providers.append(s.synthetic_comparison)


@pytest.fixture(scope="module", params=_providers)
def wire(request):
    return json.loads(json.dumps(request.param(), allow_nan=False))


def test_wire_component_order_and_difference():
    load = s.extract(_wire_sample())["force"]
    np.testing.assert_array_equal(load.subject[:, 1], [6, 8, 0, 10])
    np.testing.assert_allclose(load.difference_normalised[:, 1], [0.03, 0.04, 0, 0.05])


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


@pytest.mark.parametrize("side", ["subject", "reference"])
def test_not_determinable_frame_status_labels_the_load(side):
    payload = _wire_sample()
    assert s.extract(payload)["force"].label == "Estimated"
    payload[side]["frames"][-1]["interfaces"]["thoracic"]["determinable"] = False
    load = s.extract(payload)["force"]
    assert load.label == "Estimated; Combined Only, Split Not Determinable"
    assert np.isfinite(load.subject[:, 1:]).all()


def test_absent_load_or_trace_flag_does_not_mark_split_not_determinable():
    payload = _wire_sample()
    for trace in payload["traces"]:
        trace["determinable"] = False
        trace["estimated"] = False
    assert s.extract(payload)["moment"].label == "Determined"


@pytest.mark.parametrize("drawing", ["wrench_figure", "side_panel"])
def test_plots_show_a_not_determinable_split(drawing):
    plots = pytest.importorskip("src.shared.python.momentum.interface_compare.plots")

    def render(determinable):
        payload = _wire_sample()
        frame = payload["subject"]["frames"][-1]
        frame["interfaces"]["thoracic"]["determinable"] = determinable
        loads = s.extract(payload)
        if drawing == "side_panel":
            return plots.side_panel(payload, loads, 5)
        return plots.wrench_figure(payload, loads["force"])

    assert render(True).tobytes() != render(False).tobytes()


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
