"""Panel contracts for the shared converter and batch report export."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from src.tools.motion_capture_converter import core

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("target", [None, "csv"])
@pytest.mark.parametrize("preview", [True, False])
def test_run_conversion_maps_batch_report(target: str | None, preview: bool) -> None:
    with patch.object(core.converter, "convert_batch") as batch:
        report = core.run_conversion(
            "a", "b", target=target, allow_lossy=True, dry_run=preview
        )
        batch.assert_called_once_with(
            Path("a"), Path("b"), to=target, allow_lossy=True, dry_run=preview
        )
        assert report is batch.return_value


def test_validation_rejects_bad_flags_paths_and_targets() -> None:
    bad: Any
    for bad in (1, 0, "yes", None):
        with pytest.raises(ValueError, match="boolean"):
            core.run_conversion("in", "out", allow_lossy=bad)
        with pytest.raises(ValueError, match="boolean"):
            core.run_conversion("in", "out", dry_run=bad)
    for bad in ("", "   ", None, 42):
        with pytest.raises(ValueError, match="nonempty"):
            core.run_conversion(bad, "out")
        with pytest.raises(ValueError, match="nonempty"):
            core.run_conversion("in", bad)
    for bad in ("nope", "", True, 3):
        with pytest.raises(ValueError, match="target"):
            core.run_conversion("in", "out", target=bad)


def test_export_report_writes_json_and_rejects_bad_reports(tmp_path: Path) -> None:
    report = {"files": [{"source": "a.trc", "status": "ok"}], "summary": {"ok": 1}}
    path = tmp_path / "report.json"
    bad: Any
    for bad in (
        [],
        "x",
        1,
        {},
        {"files": "nope"},
        {"files": [1]},
        {**report, "x": float("nan")},
    ):
        with pytest.raises(ValueError):
            core.export_report(bad, path)
        assert not path.exists()
    with pytest.raises(ValueError):
        core.export_report(report, " ")
    core.export_report(report, path)
    assert json.loads(path.read_text()) == report
    with pytest.raises(FileExistsError):
        core.export_report({"files": []}, path)
    assert json.loads(path.read_text()) == report


def test_panel_has_zero_format_logic() -> None:
    root = Path(core.__file__).parent
    forbidden = "detect_format load_checked load_any ezc3d inspect_conversion write_any"
    for name in ("core.py", "gui.py"):
        text = (root / name).read_text(encoding="utf-8")
        assert all(token not in text for token in forbidden.split())
