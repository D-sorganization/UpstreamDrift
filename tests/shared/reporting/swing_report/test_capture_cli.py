"""The ``swing-report INPUT [--compare INPUT]`` command (#17825)."""

from __future__ import annotations

import json
from pathlib import Path
import tomllib
from typing import Any

import numpy as np
import pytest

from src.shared.python.reporting.swing_report.capture_cli import main
from src.shared.python.reporting.swing_report.capture_comparison import (
    compare_reports,
)
from src.shared.python.reporting.swing_report.capture_report import capture_report
from tests.shared.reporting.swing_report import _synthetic_swing as syn

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

REPO_ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture(scope="module")
def swing() -> dict[str, Any]:
    return capture_report(syn.make_capture(), label="Before")


def _write(path: Path, doc: Any) -> str:
    path.write_text(json.dumps(doc), encoding="utf-8")
    return str(path)


def _declaration(source: str) -> dict[str, Any]:
    names = list(syn.make_swing().rotations)
    return {
        "kind": "capture",
        "label": "Driver",
        "source": source,
        "landmarks": {
            "segments": {
                name: {
                    "up": [f"{name}_origin", f"{name}_up"],
                    "right": [f"{name}_origin", f"{name}_right"],
                }
                for name in names
            },
            "clubhead": "clubhead",
            "up_axis": "+Z",
        },
        "context": {
            "handedness": "right",
            "address_s": 0.0,
            "impact_s": 1.1,
            "finish_s": 1.4,
            "plane_window_s": [0.9, 1.1],
            "rotation_limit_rad": 0.01,
            "shaft": {
                "lead_mm": 12.0,
                "droop_mm": -7.0,
                "limit_mm": 1.5,
                "residual_mm": 0.4,
            },
        },
    }


def _write_trc(path: Path) -> None:
    points = syn.landmark_points(syn.make_swing())
    count = len(syn.TIMES)
    head = [
        f"PathFileType\t4\t(X/Y/Z)\t{path.name}",
        "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate"
        "\tOrigDataStartFrame\tOrigNumFrames",
        f"250\t250\t{count}\t{len(points)}\tm\t250\t1\t{count}",
        "Frame#\tTime\t" + "\t\t\t".join(points),
        "\t\t" + "\t".join(f"X{i}\tY{i}\tZ{i}" for i in range(1, len(points) + 1)),
        "",
    ]
    table = np.hstack(list(points.values()))
    rows = [
        f"{i + 1}\t{i * syn.DT:.6f}\t" + "\t".join(f"{v:.9f}" for v in row)
        for i, row in enumerate(table)
    ]
    path.write_text("\n".join(head + rows) + "\n", encoding="utf-8")


def test_console_script_is_registered_and_its_schemas_ship() -> None:
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text("utf-8"))
    assert project["project"]["scripts"]["swing-report"] == (
        "src.shared.python.reporting.swing_report.capture_cli:main"
    )
    wheel = project["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    for name in ("swing-report-manifest-v1.json", "swing-report-v1.json"):
        assert wheel[f"schemas/{name}"] == f"schemas/{name}"


def test_single_report_from_a_saved_report(tmp_path: Path, capsys, swing) -> None:
    out = tmp_path / "report.json"
    assert main([_write(tmp_path / "a.json", swing), "--out", str(out)]) == 0
    assert json.loads(out.read_text("utf-8")) == swing
    text = capsys.readouterr().out
    assert "Before" in text
    assert "lead_flexion_impact" in text
    assert "No flexible-shaft fit was supplied" in text


def test_capture_declaration_runs_the_whole_pipeline(tmp_path: Path, capsys) -> None:
    (tmp_path / "data").mkdir()
    _write_trc(tmp_path / "data" / "swing.trc")
    out = tmp_path / "report.json"
    source = _write(tmp_path / "swing.json", _declaration("data/swing.trc"))
    code = main([source, "--out", str(out)])
    assert code == 0, capsys.readouterr().err
    report = json.loads(out.read_text("utf-8"))
    assert report["label"] == "Driver"
    assert report["manifest"]["shaft"]["lead_lag"]["value"] == 12.0
    direct = capture_report(syn.make_capture(), label="x")["manifest"]["metrics"]
    name = "lead_flexion_impact"
    assert report["manifest"]["metrics"][name]["value"] == pytest.approx(
        direct[name]["value"], abs=0.05
    )


def test_compare_writes_the_service_result(tmp_path: Path, capsys, swing) -> None:
    other = {**swing, "label": "After"}
    out = tmp_path / "comparison.json"
    argv = [_write(tmp_path / "a.json", swing)]
    argv += ["--compare", _write(tmp_path / "b.json", other)]
    argv += ["--pairing", "shot_type", "--out", str(out)]
    assert main(argv) == 0
    assert json.loads(out.read_text("utf-8")) == compare_reports(
        swing, other, pairing="shot_type"
    )
    text = capsys.readouterr().out
    assert "After minus Before" in text
    assert "within uncertainty" in text


def test_average_needs_a_swing_to_compare_with(tmp_path: Path, capsys, swing) -> None:
    average = _write(tmp_path / "avg.json", syn.averaged_reference())
    assert main([average]) == 2
    assert "--compare" in capsys.readouterr().err
    assert main([average, "--compare", _write(tmp_path / "a.json", swing)]) == 0


def test_rw3_stays_fenced(tmp_path: Path, capsys) -> None:
    (tmp_path / "swing.rw3").write_bytes(b"synthetic")
    declaration = _write(tmp_path / "swing.json", _declaration("swing.rw3"))
    assert main([declaration]) == 1
    assert "rw3" in capsys.readouterr().err.lower()


@pytest.mark.parametrize("name", ["swing.c3d", "swing.rw3", "swing.trc"])
def test_a_raw_capture_asks_for_its_declaration(
    tmp_path: Path, capsys, name: str
) -> None:
    (tmp_path / name).write_bytes(b"synthetic")
    assert main([str(tmp_path / name)]) == 2
    assert "declaration" in capsys.readouterr().err


@pytest.mark.parametrize(
    "change",
    [
        {"landmarks": {}},
        {"landmarks": []},
        {"context": {"handedness": "right"}},
        {"source": 3},
        {"extra": 1},
    ],
)
def test_incomplete_declaration_is_a_usage_error(
    tmp_path: Path, capsys, change: dict[str, Any]
) -> None:
    doc = {**_declaration("swing.trc"), **change}
    assert main([_write(tmp_path / "swing.json", doc)]) == 2
    assert capsys.readouterr().err


def test_bad_input_and_existing_output_are_refused(
    tmp_path: Path, capsys, swing
) -> None:
    assert main([str(tmp_path / "absent.json")]) == 2
    assert main([_write(tmp_path / "bad.json", {"kind": "swing"})]) == 1
    source = _write(tmp_path / "a.json", swing)
    assert main([source, "--out", source]) == 2
    assert json.loads(Path(source).read_text("utf-8")) == swing
    assert main([source, "--pairing", "shot_type"]) == 2
    assert capsys.readouterr().err
