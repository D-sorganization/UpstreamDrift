"""Regression tests for DataSourcesPanel club .xlsx and body .c3d loading (#17464)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import openpyxl
import pytest

from src.shared.python.motion_matching.club_target import AlignOptions
from src.shared.python.motion_matching.load_body_target import load_body_target
from src.shared.python.motion_matching.loaders.body_json import load_body_target_json
from src.shared.python.motion_matching.loaders.c3d_body import (
    default_anatomical_marker_set,
    load_body_target_c3d,
)
from src.tools.starting_pose_matcher.session_schema import resolve_body_marker_set
from tests.unit.motion_matching._fixtures import make_target

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytestmark = pytest.mark.unit
DRIVER_C3D = Path(__file__).resolve().parents[4] / "data" / "C3D_TA_Driver.c3d"
_WARN = "src.tools.starting_pose_matcher.gui_source_panel.QMessageBox.warning"
_EXCEL = "src.shared.python.motion_matching.load_club_target.load_club_target_excel"
_C3D = "src.shared.python.motion_matching.load_club_target.load_club_target_c3d"


@pytest.fixture(scope="module")
def qapp():
    if "PySide6" in sys.modules:
        pytest.skip("PySide6 already loaded")
    try:
        from PyQt6.QtWidgets import QApplication
    except Exception:  # noqa: BLE001
        pytest.skip("PyQt6.QtWidgets unavailable")
    return QApplication.instance() or QApplication([])


def _write_xlsx(path: Path, sheets: tuple[str, ...]) -> Path:
    wb = openpyxl.Workbook()
    assert wb.active is not None
    wb.active.title = sheets[0]
    for name in sheets[1:]:
        wb.create_sheet(title=name)
    wb.save(path)
    wb.close()
    return path


def _write_body_json(path: Path) -> Path:
    xyz = [[0.1, 0.0, 0.9], [-0.1, 0.0, 0.9], [0.0, 0.0, 1.7]]
    payload = {
        "schema": "body_target_json_v1",
        "time_s": [0.0, 0.01, 0.02],
        "marker_names": ["WaistLeft", "WaistRight", "HeadTop"],
        "marker_xyz": [xyz, xyz, xyz],
        "impact_idx": 1,
        "events": [],
        "source": {
            "filename": path.name,
            "format": "synthetic",
            "subject_id": "s",
            "trial_id": "t",
        },
        "coordinate_frame": "z_up_right_handed",
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("sheets", "expected"),
    [
        (("TW_ProV1", "TW_wiffle"), {"TW_ProV1", "TW_wiffle"}),
        (("Definitions", "GW_wiffle"), {"GW_wiffle"}),
    ],
)
def test_load_club_xlsx_passes_sheet_to_loader(
    qapp, tmp_path: Path, sheets: tuple[str, ...], expected: set[str]
) -> None:
    """DataSourcesPanel._load_club resolves and supplies sheet= for .xlsx files."""
    from src.tools.starting_pose_matcher.gui_source_panel import DataSourcesPanel

    xlsx = _write_xlsx(tmp_path / "club.xlsx", sheets)
    captured: dict[str, object] = {}

    def _fake_excel(path: Path, sheet: str, opts: AlignOptions):
        captured["sheet"] = sheet
        return make_target(n=301)

    panel = DataSourcesPanel()
    with patch(_EXCEL, side_effect=_fake_excel), patch(_WARN) as warn:
        panel._load_club(str(xlsx))

    assert not warn.called, f"Unexpected warning: {warn.call_args}"
    assert captured.get("sheet") in expected
    assert panel.combo_club_sheet.currentText() == captured["sheet"]
    mst = panel.current_targets()
    assert mst is not None and mst.has_club() and panel.cb_club.isChecked()


def test_load_club_xlsx_rejects_workbook_without_allowed_sheets(
    qapp, tmp_path: Path
) -> None:
    """A workbook with no allowed sheets fails cleanly with a warning."""
    from src.tools.starting_pose_matcher.gui_source_panel import DataSourcesPanel

    xlsx = _write_xlsx(tmp_path / "bad.xlsx", ("Sheet1", "Other"))
    panel = DataSourcesPanel()
    with patch(_WARN) as warn:
        panel._load_club(str(xlsx))
    assert warn.called and panel.current_targets() is None


def test_load_club_c3d_does_not_require_sheet(qapp, tmp_path: Path) -> None:
    """Non-Excel club files (.c3d) dispatch without requiring sheet=."""
    from src.tools.starting_pose_matcher.gui_source_panel import DataSourcesPanel

    c3d_path = tmp_path / "club.c3d"
    c3d_path.write_bytes(b"")
    panel = DataSourcesPanel()
    with patch(_C3D, return_value=make_target(n=301)) as mock_c3d, patch(_WARN) as warn:
        panel._load_club(str(c3d_path))
    assert not warn.called
    mock_c3d.assert_called_once()


@pytest.mark.skipif(not DRIVER_C3D.exists(), reason="reference C3D fixture absent")
@pytest.mark.parametrize(
    ("label", "expected_count"),
    [
        ("Anatomical 28", len(default_anatomical_marker_set())),
        ("Lower body only", 12),
        ("Upper body only", 15),
        ("All markers", 38),
    ],
)
def test_load_body_c3d_all_marker_set_labels(
    qapp, label: str, expected_count: int
) -> None:
    """Every combo marker-set label loads C3D_TA_Driver.c3d without warning."""
    from src.tools.starting_pose_matcher.gui_source_panel import DataSourcesPanel

    panel = DataSourcesPanel()
    panel.combo_marker_set.setCurrentText(label)
    with patch(_WARN) as warn:
        panel._load_body(str(DRIVER_C3D))

    assert not warn.called, f"Unexpected warning for {label!r}: {warn.call_args}"
    mst = panel.current_targets()
    assert mst is not None and mst.has_body() and panel.cb_body.isChecked()
    assert len(mst.body.marker_names) == expected_count
    assert np.isfinite(mst.body.marker_xyz).any()


@pytest.mark.skipif(not DRIVER_C3D.exists(), reason="reference C3D fixture absent")
def test_body_loaders_reject_string_marker_set(tmp_path: Path) -> None:
    """Bare string marker_set raises TypeError across C3D, JSON, and top-level loaders."""
    opts = AlignOptions()
    with pytest.raises(TypeError, match="not a string"):
        load_body_target_c3d(DRIVER_C3D, opts, marker_set="Anatomical 28")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="not a string"):
        load_body_target(DRIVER_C3D, opts=opts, marker_set="Anatomical 28")  # type: ignore[arg-type]
    json_path = _write_body_json(tmp_path / "body.json")
    with pytest.raises(TypeError, match="not a string"):
        load_body_target_json(json_path, marker_set="Anatomical 28")  # type: ignore[arg-type]


@pytest.mark.skipif(not DRIVER_C3D.exists(), reason="reference C3D fixture absent")
@pytest.mark.parametrize("bad_value", [True, False, 42, float("nan"), float("inf")])
def test_body_loaders_reject_invalid_marker_set_types(
    tmp_path: Path, bad_value: object
) -> None:
    """DbC: bool/numeric/NaN/inf marker_set values raise TypeError."""
    with pytest.raises(TypeError):
        load_body_target_c3d(DRIVER_C3D, AlignOptions(), marker_set=bad_value)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        load_body_target_json(
            _write_body_json(tmp_path / "b.json"),
            marker_set=bad_value,  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        resolve_body_marker_set(bad_value)  # type: ignore[arg-type]


def test_resolve_body_marker_set_unknown_label_raises() -> None:
    """Unknown UI marker-set labels fail closed with ValueError."""
    with pytest.raises(ValueError, match="Unknown body marker set label"):
        resolve_body_marker_set("Nonexistent Set")
