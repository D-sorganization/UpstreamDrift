"""Headless Club Fitting panel view model (#15684 F4).

The panel shows head speed, dynamic loft, launch, spin and carry for every
flex of one sweep, with the owner's limits beside the table. This module is the
pure-data half: no PyQt6 (the GUI is frozen by #16492), so a widget, REST or
MCP can bind to it later.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from src.shared.python.club_fitting.fitting_panel import (
    SETTINGS_PATH,
    PanelColumn,
    PanelSettings,
    build_fitting_panel,
    load_panel_settings,
)
from src.shared.python.club_fitting.flex_sweep import (
    DISCLOSURES,
    EI_PROVENANCE_DEFAULT,
    FlexRow,
)

pytestmark = pytest.mark.unit

REQUIRED_KEYS = (
    "head_speed_mph",
    "dynamic_loft_deg",
    "launch_deg",
    "spin_rpm",
    "carry_yd",
)


def _row(
    flex: str,
    head_mph: float,
    shot: dict[str, float | None] | None,
    scale: float = 1.0,
) -> FlexRow:
    return FlexRow(
        flex=flex,
        flex_cpm=250.0,
        peak_head_speed_mph=head_mph + 1.0,
        impact_head_speed_mph=head_mph,
        rigid_impact_head_speed_mph=head_mph - 0.5,
        loft_delta_deg=2.0,
        face_delta_deg=0.1,
        lie_delta_deg=0.2,
        peak_tip_deflection_mm=60.0,
        shot=shot,
        stiffness_scale=scale,
    )


def _shot(loft: float, launch: float, spin: float, carry: float) -> dict:
    return {
        "dynamic_loft_deg": loft,
        "launch_deg": launch,
        "spin_rpm": spin,
        "carry_yd": carry,
        "ball_speed_mph": 150.0,
    }


def _rows() -> list[FlexRow]:
    return [
        _row("Regular", 101.24, _shot(14.26, 12.04, 2650.4, 241.26)),
        _row("Stiff", 100.86, _shot(13.51, 11.49, 2580.6, 238.94)),
    ]


def test_settings_file_names_the_five_required_columns_in_order() -> None:
    settings = load_panel_settings()
    assert SETTINGS_PATH.name == "club_fitting_panel.json"
    assert tuple(c.key for c in settings.columns) == REQUIRED_KEYS
    raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    assert [c["decimals"] for c in raw["columns"]] == [
        c.decimals for c in settings.columns
    ]


def test_panel_has_one_row_per_flex_with_every_required_value() -> None:
    panel = build_fitting_panel(_rows())
    assert [c["key"] for c in panel["columns"]] == list(REQUIRED_KEYS)
    assert [r["label"] for r in panel["rows"]] == ["Regular", "Stiff"]
    regular = panel["rows"][0]["values"]
    assert regular == {
        "head_speed_mph": 101.24,
        "dynamic_loft_deg": 14.26,
        "launch_deg": 12.04,
        "spin_rpm": 2650.4,
        "carry_yd": 241.26,
    }


def test_display_text_uses_the_configured_decimals() -> None:
    panel = build_fitting_panel(_rows())
    assert panel["rows"][1]["display"] == {
        "head_speed_mph": "100.9",
        "dynamic_loft_deg": "13.5",
        "launch_deg": "11.5",
        "spin_rpm": "2581",
        "carry_yd": "238.9",
    }


def test_decimals_and_missing_text_are_settings_not_constants() -> None:
    settings = PanelSettings(
        columns=(
            PanelColumn(
                "head_speed_mph", "Head Speed", "mph", "row", 3, "impact_head_speed_mph"
            ),
        ),
        missing_text="--",
    )
    rows = [_row("Stiff", 100.86, None)]
    panel = build_fitting_panel(rows, settings)
    assert panel["rows"][0]["display"] == {"head_speed_mph": "100.860"}
    settings = PanelSettings(
        columns=(PanelColumn("carry_yd", "Carry", "yd", "shot", 1),),
        missing_text="--",
    )
    panel = build_fitting_panel(rows, settings)
    assert panel["rows"][0]["values"] == {"carry_yd": None}
    assert panel["rows"][0]["display"] == {"carry_yd": "--"}


def test_a_sweep_without_a_shot_model_keeps_head_speed_and_blanks_ball_flight() -> None:
    panel = build_fitting_panel([_row("Stiff", 100.0, None)])
    values = panel["rows"][0]["values"]
    assert values["head_speed_mph"] == 100.0
    assert all(values[k] is None for k in REQUIRED_KEYS[1:])
    assert panel["rows"][0]["display"]["carry_yd"] == load_panel_settings().missing_text


def test_scaled_rows_keep_distinct_labels_and_report_their_scale() -> None:
    rows = [
        _row("Stiff", 100.0, None),
        _row("Stiff", 99.5, None, scale=1.25),
    ]
    panel = build_fitting_panel(rows)
    assert [r["label"] for r in panel["rows"]] == ["Stiff", "Stiff x1.25"]
    assert [r["stiffness_scale"] for r in panel["rows"]] == [1.0, 1.25]
    assert [r["flex"] for r in panel["rows"]] == ["Stiff", "Stiff"]


def test_every_owner_limit_is_shown_beside_the_table() -> None:
    panel = build_fitting_panel(_rows())
    assert panel["answer_mode"] == "open_loop_same_motion"
    for key, text in DISCLOSURES.items():
        assert panel["disclosures"][key] == text
    assert panel["ei_profile_provenance"] == EI_PROVENANCE_DEFAULT
    assert EI_PROVENANCE_DEFAULT in panel["disclosures"]["ei_profile"]


def test_mixed_ei_provenance_is_refused() -> None:
    import dataclasses

    rows = _rows()
    rows[1] = dataclasses.replace(rows[1], ei_profile_provenance="measured_bench_ei_v1")
    with pytest.raises(ValueError, match="EI provenance"):
        build_fitting_panel(rows)


def test_panel_is_strict_json_serialisable() -> None:
    panel = build_fitting_panel(_rows())
    assert json.loads(json.dumps(panel, allow_nan=False)) == panel


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        (math.nan, "finite"),
        (math.inf, "finite"),
        (True, "number"),
        ("12", "number"),
    ],
)
def test_non_finite_or_non_numeric_shot_values_are_refused(bad, match) -> None:
    shot = _shot(13.5, 11.5, 2580.0, 238.9)
    shot["launch_deg"] = bad
    with pytest.raises(ValueError, match=match):
        build_fitting_panel([_row("Stiff", 100.0, shot)])


def test_non_finite_head_speed_is_refused() -> None:
    with pytest.raises(ValueError, match="finite"):
        build_fitting_panel([_row("Stiff", math.nan, None)])


def test_empty_rows_duplicate_labels_and_wrong_types_are_refused() -> None:
    with pytest.raises(ValueError, match="at least one"):
        build_fitting_panel([])
    with pytest.raises(ValueError, match="duplicate"):
        build_fitting_panel([_row("Stiff", 100.0, None), _row("Stiff", 99.0, None)])
    with pytest.raises(TypeError, match="FlexRow"):
        build_fitting_panel([{"flex": "Stiff"}])  # type: ignore[list-item]


@pytest.mark.parametrize(
    ("args", "match"),
    [
        (("x", "X", "mph", "shot", -1), "decimals"),
        (("x", "X", "mph", "shot", 1.5), "decimals"),
        (("x", "X", "mph", "shot", True), "decimals"),
        (("x", "X", "mph", "elsewhere", 1), "source"),
        (("", "X", "mph", "shot", 1), "key"),
        (("x", "X", "mph", "row", 1, "no_such_field"), "field"),
    ],
)
def test_bad_column_settings_are_refused(args, match) -> None:
    with pytest.raises(ValueError, match=match):
        PanelColumn(*args)


def test_settings_reject_duplicate_keys_no_columns_and_bad_files(
    tmp_path: Path,
) -> None:
    col = PanelColumn("carry_yd", "Carry", "yd", "shot", 1)
    with pytest.raises(ValueError, match="duplicate"):
        PanelSettings(columns=(col, col), missing_text="-")
    with pytest.raises(ValueError, match="column"):
        PanelSettings(columns=(), missing_text="-")
    bad = tmp_path / "panel.json"
    bad.write_text(json.dumps({"columns": [], "missing_text": "-"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_panel_settings(bad)


def test_module_imports_without_pyqt6() -> None:
    code = (
        "import sys\n"
        "import src.shared.python.club_fitting.fitting_panel\n"
        "sys.exit(1 if 'PyQt6' in sys.modules else 0)\n"
    )
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
