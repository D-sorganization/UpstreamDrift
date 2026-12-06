"""Swing report charts and summary on the package CLI (#15724).

The package command builds those two catalog items from a swing-report
results document (the existing ``reporting/swing_report`` input). A chart
job is ``done`` only when that report has a renderable plot. One engine
has no cross-engine spread, so its chart job stays ``unavailable``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.shared.python.reporting.swing_report import plot_render
from src.tools.swing_report_package import cli, runner

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

HASH = "a" * 64
TIME = [0.0, 0.01, 0.02]
STAMP = "2026-10-11T12:00:00Z"


def _speed(values: list[float]) -> dict[str, object]:
    return {
        "units": "m/s",
        "frame": "world_Zup",
        "time_s": TIME,
        "values": values,
    }


def _engine(name: str, values: list[float]) -> dict[str, object]:
    return {
        "engine": name,
        "run_id": f"run-{name}",
        "engine_version": "1.0.0",
        "model_file_hash": HASH,
        "run_class": "forward_dynamics",
        "quantities": {"clubhead_speed": _speed(values)},
    }


def _results(*engines: dict[str, object]) -> dict[str, object]:
    return {
        "capture": {
            "capture_id": "cap-1",
            "visibility": "public",
            "capture_sha256": HASH,
        },
        "scope": "full",
        "results": list(engines),
    }


def _write_case(tmp_path: Path, doc: dict[str, object]) -> tuple[Path, Path, Path]:
    bundle = tmp_path / "swing.npz"
    bundle.write_bytes(b"bundle-bytes")
    results = tmp_path / "results.json"
    results.write_text(json.dumps(doc), encoding="utf-8")
    config = tmp_path / "request.json"
    config.write_text(
        json.dumps(
            {
                "default": False,
                "include": ["report_charts", "swing_summary"],
                "views": ["face_on"],
            }
        ),
        encoding="utf-8",
    )
    return bundle, results, config


def _argv(bundle: Path, results: Path, config: Path, out: Path) -> list[str]:
    return [
        "--bundle",
        str(bundle),
        "--out",
        str(out),
        "--config",
        str(config),
        "--results",
        str(results),
        "--timestamp-utc",
        STAMP,
    ]


def _manifest(out: Path) -> dict[str, object]:
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))


def _by_item(out: Path) -> dict[str, dict[str, object]]:
    jobs = _manifest(out)["jobs"]
    assert isinstance(jobs, list)
    return {str(job["item"]): job for job in jobs}


def test_two_engines_write_charts_and_summary(tmp_path: Path) -> None:
    """A results file with two engines becomes chart PNGs and a summary."""
    bundle, results, config = _write_case(
        tmp_path,
        _results(
            _engine("mujoco", [10.0, 20.0, 30.0]),
            _engine("drake", [11.0, 19.0, 31.0]),
        ),
    )
    out = tmp_path / "package"
    assert cli.main(_argv(bundle, results, config, out)) == 0
    by = _by_item(out)
    charts, summary = by["report_charts"], by["swing_summary"]
    assert charts["status"] == "done" and summary["status"] == "done"
    assert charts["inputs_hash"] == runner.content_hash(results)
    assert summary["inputs_hash"] == charts["inputs_hash"]
    assert charts["settings"] == summary["settings"]
    chart_file = out / str(charts["outputs"][0])
    summary_file = out / str(summary["outputs"][0])
    assert chart_file.read_bytes().startswith(b"\x89PNG")
    text = summary_file.read_text(encoding="utf-8")
    assert "Swing Report" in text and "mujoco" in text and "drake" in text


def test_one_engine_leaves_the_chart_unavailable(tmp_path: Path) -> None:
    """One engine has no spread, so the chart is not marked done."""
    bundle, results, config = _write_case(
        tmp_path, _results(_engine("mujoco", [10.0, 20.0, 30.0]))
    )
    out = tmp_path / "package"
    assert cli.main(_argv(bundle, results, config, out)) == 0
    by = _by_item(out)
    assert by["report_charts"]["status"] == "unavailable"
    assert by["report_charts"]["outputs"] == []
    assert "single engine" in str(by["report_charts"]["error"])
    assert not (out / "report_charts").exists()
    summary = by["swing_summary"]
    assert summary["status"] == "done"
    text = (out / str(summary["outputs"][0])).read_text(encoding="utf-8")
    assert "no quantity has comparable data from two engines" in text


def test_a_rerun_skips_charts_until_the_results_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same results file is not drawn twice; a changed file is."""
    bundle, results, config = _write_case(
        tmp_path,
        _results(
            _engine("mujoco", [10.0, 20.0, 30.0]),
            _engine("drake", [11.0, 19.0, 31.0]),
        ),
    )
    out = tmp_path / "package"
    calls = {"n": 0}
    real = plot_render.render_plot_png

    def _count(plot: object, quantity: object) -> bytes:
        calls["n"] += 1
        return real(plot, quantity)  # type: ignore[arg-type]

    monkeypatch.setattr(plot_render, "render_plot_png", _count)
    argv = _argv(bundle, results, config, out)
    assert cli.main(argv) == 0
    assert calls["n"] == 1
    assert cli.main(argv) == 0
    assert calls["n"] == 1
    results.write_text(
        json.dumps(
            _results(
                _engine("mujoco", [10.0, 20.0, 40.0]),
                _engine("drake", [12.0, 18.0, 33.0]),
            )
        ),
        encoding="utf-8",
    )
    assert cli.main(argv) == 0
    assert calls["n"] == 2


def test_a_missing_results_file_is_an_argument_error(tmp_path: Path, capsys) -> None:
    bundle, results, config = _write_case(
        tmp_path, _results(_engine("mujoco", [1.0, 2.0, 3.0]))
    )
    results.unlink()
    with pytest.raises(SystemExit) as stop:
        cli.main(_argv(bundle, results, config, tmp_path / "package"))
    assert stop.value.code == 2
    assert "no results file" in capsys.readouterr().err
