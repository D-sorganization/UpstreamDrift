"""Synthetic impact-aligned record and five-raster QC gates."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.shared.python.club_fitting.replay_sweep import ShaftFitRecord
from src.shared.python.fleet_render import cli, flex_overlay as overlay
from src.shared.python.fleet_render.adapters import QcGateError

pytestmark = pytest.mark.unit


def fixture(n: int = 4) -> dict:
    rows, tracks = [], {}
    for i in range(n):
        key = ("X-Stiff", "Stiff", "Regular", "Senior")[i] if i < 4 else f"Custom {i}"
        impact = 0.2 + 0.01 * i
        t = np.arange(-3, 4)
        lead = (i - 1.5) * 0.009 + t * (0.003 + i * 0.001)
        p = np.linspace(0, 1, 10)
        xyz = np.zeros((len(t), len(p), 3))
        xyz[:, :, 0] = 1.1 * p
        xyz[:, :, 1] = lead[:, None] * p**2
        rows.append(
            ShaftFitRecord.from_dict(
                {
                    "schema_version": 2,
                    "metrics": {"flex": key, "lead_at_impact_mm": 1000 * lead[3]},
                    "delivery_model": "replay",
                    "parameters": {},
                    "strike": None,
                    "torque_feasible": None,
                    "rom_feasible": None,
                }
            ).model_dump()
        )
        tracks[key] = {
            "time_s": (impact + t * 0.01).tolist(),
            "impact_s": impact,
            "points_m": xyz.tolist(),
            "lead_mm": (lead * 1000).tolist(),
        }
    return {
        "records": rows,
        "tracks": tracks,
        "clock_ms": [-20.0, -10.0, 0.0, 10.0, 20.0],
    }


def test_impact_alignment_and_signed_records() -> None:
    view = overlay.read_overlay(fixture(6))
    assert view.clock_ms[2] == 0
    assert view.points.shape == (5, 6, 10, 3)
    np.testing.assert_array_equal(view.points[:, :, 0], 0)
    np.testing.assert_allclose(view.points[2, :, -1, 1], (np.arange(6) - 1.5) * 0.009)
    np.testing.assert_allclose(
        view.points[0, :, -1, 1],
        (np.arange(6) - 1.5) * 0.009 - 2 * (0.003 + np.arange(6) * 0.001),
    )


@pytest.mark.parametrize(
    "damage", ["sign", "clock", "butt", "coverage", "axis", "metric", "pairing"]
)
def test_reject_geometry_drift(damage: str) -> None:
    data = fixture()
    track = data["tracks"]["Regular"]
    if damage == "sign":
        track["lead_mm"][0] *= -1
    elif damage == "clock":
        data["clock_ms"][2] = 0.1
    elif damage == "butt":
        track["points_m"][1][0][1] = 0.01
    elif damage == "axis":
        track["points_m"][1][4][0] = -1
    elif damage == "metric":
        data["records"][0]["metrics"]["lead_at_impact_mm"] = 42
    elif damage == "pairing":
        data["tracks"]["wrong"] = data["tracks"].pop("Regular")
    else:
        track["impact_s"] += 2
    with pytest.raises(QcGateError):
        overlay.read_overlay(data)


def test_five_rendered_frames_and_corruption_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = fixture()
    cfg = tmp_path / "input.json"
    cfg.write_text(json.dumps(data))
    dest = tmp_path / "frames"
    cmd = ["flex", "comparison@abc1234", "--config", str(cfg), "--output", str(dest)]
    assert cli.main(cmd) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == "pass" and len(receipt["artifacts"]) == 5
    paths = [dest / name for name in receipt["artifacts"]]
    assert len({p.read_bytes() for p in paths}) == 5
    view = overlay.read_overlay(data)
    overlay.verify_frames(view, paths)
    Image.new("RGB", Image.open(paths[2]).size, "white").save(paths[2])
    with pytest.raises(QcGateError, match="frame"):
        overlay.verify_frames(view, paths)
    data["tracks"]["Senior"]["lead_mm"][1] = 100
    cfg.write_text(json.dumps(data))
    assert cli.main(cmd) == cli.EXIT_QC_FAILURE
    assert json.loads(capsys.readouterr().out)["error_kind"] == "qc_geometry"


def test_sampled_head_mount_and_pixel_scale() -> None:
    from src.shared.python.club_fitting.club_build import synthetic_build
    from src.shared.python.physics.shaft_contact import HoselDelivery

    pose = HoselDelivery(
        synthetic_build("driver"), np.eye(3), (0.03, 0, 0), (2.0, 1.0, 1.0)
    ).pose
    xyz = np.array([[[1.0, 1.0, 1.0], [2.0, 1.0, 1.0]]])
    axes = np.eye(3)[None]
    actual = overlay.points_from_poses([pose], xyz, axes)
    np.testing.assert_array_equal(actual, [[[0, 0, 0], [1, 0, 0]]])
    with pytest.raises(QcGateError):
        overlay.points_from_poses([pose], xyz + 0.01, axes)
    view = overlay.read_overlay(fixture())
    for i in range(5):
        xy = view.pixels(i)
        np.testing.assert_array_equal(xy[:, 0], np.tile([104, 384], (4, 1)))
        np.testing.assert_array_equal(xy[:, -1, 0], 932)
        np.testing.assert_allclose(
            384 - xy[:, -1, 1], view.points[i, :, -1, 1] * 7200, atol=0.5
        )


def _flex_row_records(data: dict, *, with_bend: bool) -> dict:
    from src.shared.python.club_fitting.bend_trace import BendTrace
    from src.shared.python.club_fitting.flex_sweep import FlexRow

    records = []
    for rec in data["records"]:
        key = rec["metrics"]["flex"]
        track = data["tracks"][key]
        bend = None
        if with_bend:
            rel_s = np.asarray(track["time_s"], dtype=float) - float(track["impact_s"])
            lead = np.asarray(track["lead_mm"], dtype=float)
            bend = BendTrace(rel_s, lead, np.zeros_like(lead))
        row = FlexRow(key, 250.0, 101, 100, 99, 0.1, 0.1, 0.1, 40.0, None, bend=bend)
        records.append(ShaftFitRecord.from_dict(row.record()).model_dump(mode="json"))
    return {**data, "records": records}


@pytest.mark.parametrize("mode", ["missing", "null"])
def test_reject_missing_or_null_lead_metric(mode: str) -> None:
    data = fixture()
    if mode == "missing":
        data = _flex_row_records(data, with_bend=False)
    else:
        for rec in data["records"]:
            rec["metrics"]["lead_at_impact_mm"] = None
    for track in data["tracks"].values():
        track["lead_mm"] = [-v for v in track["lead_mm"]]
        pts = np.asarray(track["points_m"], dtype=float)
        pts[..., 1] *= -1
        track["points_m"] = pts.tolist()
    with pytest.raises(QcGateError, match="lead_at_impact_mm"):
        overlay.read_overlay(data)


def test_flex_row_record_signed_lead_gate() -> None:
    data = _flex_row_records(fixture(), with_bend=True)
    view = overlay.read_overlay(data)
    assert view.points.shape == (5, 4, 10, 3)
    stiff = data["tracks"]["Stiff"]
    stiff["lead_mm"] = [-v for v in stiff["lead_mm"]]
    pts = np.asarray(stiff["points_m"], dtype=float)
    pts[..., 1] *= -1
    stiff["points_m"] = pts.tolist()
    with pytest.raises(QcGateError, match="disagrees"):
        overlay.read_overlay(data)
