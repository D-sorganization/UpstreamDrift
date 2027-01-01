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
    load_comparison_settings,
    render_comparison,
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
    path.write_text(json.dumps([r.model_dump() for r in records()]))
    view = load_video09_records(path)
    rendered = np.zeros((6, 3))
    rendered[:, 1] = np.arange(6)
    step = 2.0**-10  # exactly representable, so the golden values are exact
    curves = np.repeat(rendered[None, :, :], 4, axis=0)
    curves[:, 2:, 0] = np.arange(4)[:, None] * step
    rigid = rendered.copy()
    rigid[2:, 0] = 4 * step
    golden = np.repeat(rendered[None, :, :], 5, axis=0)
    golden[:, 2:, 0] = np.array([-3, -2, -1, 0, 1])[:, None] * step
    result = register_recorded_curves(view, rendered, curves, rigid)
    np.testing.assert_array_equal(result, golden)
    with pytest.raises(ValueError):
        register_recorded_curves(view, rendered, curves[:3], rigid)
    with pytest.raises(ValueError):
        register_recorded_curves(
            FlexComparison.from_records(records()[:3]), rendered, curves[:3], rigid
        )
    # Saved curves carry no names, so any other record order would mislabel them.
    for order in ((3, 2, 1, 0), (1, 0, 2, 3)):
        shuffled = FlexComparison.from_records([records()[i] for i in order])
        with pytest.raises(ValueError, match="order"):
            register_recorded_curves(shuffled, rendered, curves, rigid)


def _changed(row: ShaftFitRecord, **updates: object) -> ShaftFitRecord:
    return ShaftFitRecord.from_dict({**row.model_dump(), **updates})


@pytest.mark.parametrize(
    "updates",
    [
        {"strike": {"toe_m": 0.03, "high_m": -0.02}},
        {"torque_limit_nm": 10.0},
        {"rom_limit_deg": 90.0},
        {
            "setup": {
                **ShaftFitRecord.from_dict(
                    {
                        "schema_version": 2,
                        "delivery_model": "replay",
                        "metrics": {"flex": "Stiff"},
                        "parameters": {},
                        "strike": None,
                        "torque_feasible": None,
                        "rom_feasible": None,
                    }
                ).model_dump()["setup"],
                "address_convention": "soled",
            }
        },
    ],
)
def test_rejects_rows_replayed_under_different_conditions(
    updates: dict[str, object],
) -> None:
    rows = records()
    with pytest.raises(ValueError, match="common"):
        FlexComparison.from_records([rows[0], _changed(rows[1], **updates)])


def test_rejects_conflicting_cpm_and_mutated_source_record() -> None:
    row = records()[0]
    row.metrics["flex_cpm"] = 1.0
    with pytest.raises(ValueError, match="CPM"):
        FlexComparison.from_records([row])
    row = records()[0]
    row.metrics.clear()  # the model is frozen, its mapping is not
    with pytest.raises(ValueError):
        FlexComparison.from_records([row])


def test_video09_loader_rejects_legacy_rows(tmp_path: Path) -> None:
    path = tmp_path / "shaft_fit_v2.json"
    path.write_text(json.dumps([{"flex": "Stiff", "impact_head_speed_mph": 100}]))
    with pytest.raises(ValueError, match="v2"):
        load_video09_records(path)


def test_record_sheet_does_not_claim_same_hand_motion() -> None:
    settings = load_comparison_settings()
    view = FlexComparison.from_records(records())
    title = render_comparison(view, settings).get_suptitle()
    assert "Same Hand Motion" not in title
    assert title == f"{settings.record_title} — {view.caption}"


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
