"""Stiffness-scale axis of the flex sweep (#15684 F5).

``src/config/feature_parity.json`` advertises the sweep as running "every flex
rating and stiffness scale", and ``club_fitting.shaft_report``/``flex_comparison``
key their bend traces, flights and shapes by one identity per row. These tests
pin that identity (the row label) and the scale axis itself.
"""

from __future__ import annotations

import csv
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from src.shared.python.club_fitting import shaft_report as sr  # noqa: E402
from src.shared.python.club_fitting.__main__ import (  # noqa: E402
    build_parser,
    write_outputs,
)
from src.shared.python.club_fitting.flex_sweep import (  # noqa: E402
    DISCLOSURES,
    EI_PROVENANCE_DEFAULT,
    _row,
    run_flex_sweep,
    stiffness_scale_label,
)
from src.shared.python.club_fitting.grip_driven_shaft import (  # noqa: E402
    HeadGeometry,
    ShaftRun,
)
from src.shared.python.club_fitting.grip_motion import (  # noqa: E402
    ClubPoseTrack,
    load_settings,
)
from src.shared.python.motion_matching import club_models as cm  # noqa: E402

pytestmark = pytest.mark.unit
HEAD = HeadGeometry(np.array([0.0, 0.0, cm.HEAD_HEIGHT_M]), np.array([0.0, 0.0, 1.0]))
FAST = dataclasses.replace(
    load_settings(),
    lead_in_s=0.06,
    post_impact_s=0.005,
    integration_dt_s=2e-4,
    record_every=1,
)


def _run(deflection_m: float) -> ShaftRun:
    """A straight-running shaft whose tip deflects by ``deflection_m``."""
    times = np.linspace(-0.1, 0.025, 6)
    defl = np.column_stack([np.full(6, deflection_m), np.zeros(6), np.zeros(6)])
    vec, rot, zero = np.zeros((6, 3)), np.tile(np.eye(3), (6, 1, 1)), np.zeros(6)
    chain = np.array([[0.0, -0.2 * i, 0.0] for i in range(5)])
    return ShaftRun(
        times, np.zeros((6, 8)), defl, vec, vec, vec, vec, rot, rot,
        zero, zero, zero, np.array([]), chain,
    )  # fmt: skip


def _row_at_scale(flex: str, scale: float):
    return _row(flex, 258.0, _run(0.1), 0.0, None, HEAD, stiffness_scale=scale)


def track() -> ClubPoseTrack:
    from scipy.spatial.transform import Rotation

    t = np.arange(-0.6, 0.05, 0.002)
    rot = Rotation.from_rotvec(np.outer(12.0 * t, [0.0, 0.0, 1.0]))
    rot = rot * Rotation.from_euler("z", -90.0, degrees=True)
    grip = np.stack([0 * t, 0 * t, 1.0 + 0 * t], axis=1)
    return ClubPoseTrack(t, grip, rot.as_matrix())


def test_the_rating_alone_labels_a_row_at_unity_scale() -> None:
    """A default sweep keeps the labels it had before the scale axis."""
    assert stiffness_scale_label("Stiff") == "Stiff"
    assert stiffness_scale_label("Stiff", 0.9) == "Stiff x0.90"
    assert _row_at_scale("Stiff", 1.0).label == "Stiff"
    assert _row_at_scale("Stiff", 0.9).label == "Stiff x0.90"
    assert _row_at_scale("Stiff", 1.0).stiffness_scale == pytest.approx(1.0)


def test_the_record_carries_the_scale_and_its_label() -> None:
    record = _row_at_scale("Stiff", 1.25).record()
    assert record["flex"] == "Stiff"
    assert record["stiffness_scale"] == pytest.approx(1.25)
    assert record["label"] == "Stiff x1.25"


def test_write_outputs_keys_every_row_by_label(tmp_path: Path) -> None:
    """Two scales of one rating are two rows; the rating alone would drop one."""
    rows = [_row_at_scale("Stiff", 1.0), _row_at_scale("Stiff", 0.9)]
    json_path, csv_path = write_outputs(rows, tmp_path)
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert set(saved["traces"]) == {"Stiff", "Stiff x0.90"}
    assert set(saved["shapes"]) == {"Stiff", "Stiff x0.90"}
    with csv_path.open(encoding="utf-8") as handle:
        table = list(csv.DictReader(handle))
    assert [r["label"] for r in table] == ["Stiff", "Stiff x0.90"]
    assert [float(r["stiffness_scale"]) for r in table] == [1.0, 0.9]


def test_the_report_reads_and_writes_rows_by_label(tmp_path: Path) -> None:
    """A label-keyed sweep must still find each row's trace and its page."""
    pytest.importorskip("matplotlib")
    rows = [
        {"flex": "Stiff", "label": "Stiff x0.90", "flex_cpm": 258.0,
         "loft_delta_deg": 6.0, "peak_tip_deflection_mm": 120.0}
    ]  # fmt: skip
    traces = {
        "Stiff x0.90": sr.BendTrace(
            np.array([-0.1, 0.0]), np.array([4.0, 9.0]), np.array([1.0, 2.0])
        ).to_dict()
    }
    sweep = tmp_path / "flex_sweep.json"
    sweep.write_text(
        json.dumps(
            {
                "rows": rows,
                "traces": traces,
                "ei_profile_provenance": EI_PROVENANCE_DEFAULT,
                "disclosures": DISCLOSURES,
            }
        ),
        encoding="utf-8",
    )
    result = sr.load_sweep_result(sweep)
    assert sr.row_key(result.rows[0]) == "Stiff x0.90"
    summary = sr.summary_rows(result, sr.load_report_settings())[0]
    assert summary["flex"] == "Stiff x0.90"
    assert summary["lead_at_impact_mm"] == pytest.approx(9.0)
    pages = [p for p in sr.write_report(result, tmp_path / "rep") if p.suffix == ".png"]
    assert [p.name for p in pages] == ["shaft_report_Stiff_x0.90.png"]


def test_a_sweep_without_labels_still_keys_on_the_rating() -> None:
    """Sweeps written before the scale axis stay readable."""
    row = {"flex": "Regular", "flex_cpm": 240.0}
    assert sr.row_key(row) == "Regular"
    assert sr.row_key({**row, "label": "Regular x0.80"}) == "Regular x0.80"


def test_bend_rate_checks_are_keyed_by_label() -> None:
    rows = ({"flex": "Stiff", "label": "Stiff x0.90", "flex_cpm": 258.0},)
    traces = {
        "Stiff x0.90": sr.BendTrace(
            np.linspace(-0.2, 0.0, 41), np.zeros(41), np.zeros(41)
        )
    }
    checks = sr.bend_rate_checks(sr.SweepResult(rows, traces))
    assert set(checks) == {"Stiff x0.90"}


def test_the_comparison_sheet_names_each_scale_variant() -> None:
    pytest.importorskip("matplotlib")
    from src.shared.python.club_fitting import flex_comparison as fc
    from src.shared.python.club_fitting.flight_trace import FlightTrace

    rows = ({"flex": "Stiff", "label": "Stiff x0.90", "flex_cpm": 258.0},)
    flights = {
        "Stiff x0.90": FlightTrace(np.array([0.0, 100.0]), np.zeros(2), np.zeros(2))
    }
    fig = fc.render_comparison(
        sr.SweepResult(rows, {}, flights), fc.load_comparison_settings()
    )
    assert [line.get_label() for line in fig.axes[0].get_lines()] == ["Stiff x0.90"]


def test_sweep_rejects_an_empty_or_colliding_scale_list() -> None:
    for bad, match in (
        ((), "non-empty"),
        ((1.0, 1.0), "collide"),
        ((0.88, 0.875), "collide"),
    ):
        with pytest.raises(ValueError, match=match):
            run_flex_sweep(
                track(), cm.DRIVER, HEAD, 0.0, ["Stiff"], FAST, stiffness_scales=bad
            )


def test_cli_parser_exposes_the_scale_axis() -> None:
    args = build_parser().parse_args(["--bundle", "b.npz", "--out", "o"])
    assert args.stiffness_scales is None
    args = build_parser().parse_args(
        ["--bundle", "b.npz", "--out", "o", "--stiffness-scales", "0.9,1.0,1.1"]
    )
    assert args.stiffness_scales == "0.9,1.0,1.1"


@pytest.fixture(scope="module")
def scale_rows():
    return run_flex_sweep(
        track(), cm.DRIVER, HEAD, 0.0, ["Stiff"], FAST, stiffness_scales=(0.8, 1.25)
    )


@pytest.mark.slow
def test_one_flex_sweeps_a_row_per_stiffness_scale(scale_rows) -> None:
    assert [r.label for r in scale_rows] == ["Stiff x0.80", "Stiff x1.25"]
    assert [r.stiffness_scale for r in scale_rows] == [
        pytest.approx(0.8),
        pytest.approx(1.25),
    ]


@pytest.mark.slow
def test_the_softened_chain_bends_more_through_the_same_motion(scale_rows) -> None:
    """The scale must reach the chain: an ignored scale gives equal rows."""
    soft, stiff = scale_rows
    assert soft.flex == stiff.flex == "Stiff"
    assert soft.peak_tip_deflection_mm > stiff.peak_tip_deflection_mm > 0.0
    assert soft.flex_cpm == pytest.approx(stiff.flex_cpm)
    assert soft.rigid_impact_head_speed_mph == pytest.approx(
        stiff.rigid_impact_head_speed_mph
    )
