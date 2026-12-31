"""Video 09 golden data flow, restricted to synthetic v2 records."""

import ast
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.shaft_overlay import load_video09_records, register_recorded_curves
from src.shared.python.club_fitting import record_comparison
from src.shared.python.club_fitting.flex_comparison import (
    FlexComparison,
    write_comparison,
)
from src.shared.python.club_fitting.replay_sweep import ShaftFitRecord

pytestmark = pytest.mark.unit

FLEXES = ("X-Stiff", "Stiff", "Regular", "Senior")


def records() -> list[ShaftFitRecord]:
    return [
        ShaftFitRecord.from_dict(
            {
                "schema_version": 2,
                "delivery_model": "replay",
                "metrics": {
                    "flex": name,
                    "impact_head_speed_mph": 100 + i,
                    "shot_carry_yd": 240 + 2 * i,
                },
                "parameters": {"flex_cpm": float(cpm)},
                "strike": None,
                "torque_feasible": None,
                "rom_feasible": None,
            }
        )
        for i, (name, cpm) in enumerate(zip(FLEXES, (272, 258, 244, 230), strict=True))
    ]


def test_pure_projection_is_frozen_and_carries_setup(tmp_path: Path) -> None:
    rows = records()
    view = FlexComparison.from_records(rows)
    assert view == FlexComparison.from_records(rows)
    rows[0].metrics.clear()
    assert [r["impact_head_speed_mph"] for r in view.rows] == [100, 101, 102, 103]
    assert [r["flex_cpm"] for r in view.rows] == [272, 258, 244, 230]
    assert view.rows[0]["address_convention"] == "square_face"
    assert view.rows[0]["delivery_model"] == "replay"
    assert view.rows[0]["adjustment_mode"] == "sleeve"
    with pytest.raises(TypeError):
        view.rows[0]["flex"] = "other"  # type: ignore[index]
    png, md = write_comparison(view, tmp_path)
    assert png.read_bytes().startswith(b"\x89PNG")
    summary = md.read_text(encoding="utf-8")
    assert "replay" in summary and "square_face" in summary and "240.0" in summary


def test_video09_golden_overlay_order_and_positions(tmp_path: Path) -> None:
    path = tmp_path / "shaft_fit_v2.json"
    path.write_text(json.dumps([r.model_dump() for r in reversed(records())]))
    view = load_video09_records(path)
    rendered = np.zeros((6, 3))
    rendered[:, 1] = np.arange(6)
    curves = np.repeat(rendered[None, :, :], 4, axis=0)
    curves[:, 2:, 0] = np.arange(4)[:, None] * 0.001
    rigid = rendered.copy()
    rigid[2:, 0] = 0.004
    golden = np.repeat(rendered[None, :, :], 5, axis=0)
    golden[:, 2:, 0] = np.array([0.003, 0.002, 0.001, 0, 0.004])[:, None]
    result = register_recorded_curves(view, rendered, curves, rigid)
    np.testing.assert_array_equal(result, golden)
    with pytest.raises(ValueError):
        register_recorded_curves(view, rendered, curves[:3], rigid)
    with pytest.raises(ValueError):
        register_recorded_curves(
            FlexComparison.from_records(records()[:3]), rendered, curves[:3], rigid
        )


def test_projection_accepts_any_flex_count_but_rejects_ambiguous_rows() -> None:
    rows = records()
    assert len(FlexComparison.from_records(rows[:2]).rows) == 2
    payload = rows[0].model_dump()
    payload["setup"]["address_convention"] = "soled"
    payload["delivery_model"] = "adaptive"
    adaptive = ShaftFitRecord.from_dict(payload)
    view = FlexComparison.from_records([adaptive])
    assert (
        view.delivery_model == "adaptive" and view.setup.address_convention == "soled"
    )
    for bad in ([], [rows[0], rows[0]], [rows[1], adaptive]):
        with pytest.raises(ValueError):
            FlexComparison.from_records(bad)
    rows[0].metrics["delivery_model"] = "adaptive"
    with pytest.raises(ValueError):
        FlexComparison.from_records(rows)


def test_downward_only_projection() -> None:
    tree = ast.parse(inspect.getsource(record_comparison))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[-1] in {
                "__future__",
                "abc",
                "types",
                "typing",
                "dataclasses",
                "club_build",
                "replay_sweep",
            }
        assert not isinstance(node, ast.Import)
        if isinstance(node, ast.Call):
            assert getattr(node.func, "attr", "") not in {"solve", "run", "assemble"}
