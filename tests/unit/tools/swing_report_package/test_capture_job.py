"""Synthetic capture job with real subprocess boundaries."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.tools.swing_report_package.cli import main

pytestmark = pytest.mark.unit


def test_capture_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.kinetics_showcase import render

    source = tmp_path / "source.npz"
    np.savez(source, t=[0, 1], sway_m=[0, 1])
    job = tmp_path / "job.json"
    root = tmp_path / "out"
    args = ["--capture", str(source), "--job", str(job), "--out", str(root)]
    copy = ["-c", "import shutil,sys; shutil.copyfile(*sys.argv[1:])"]

    def verdict(value: str) -> list[str]:
        return ["-c", f"print('{json.dumps({'verdict': value})}')"]

    config = {
        "ingest": copy,
        "fit": copy,
        "gates": verdict("inconclusive"),
        "dynamics": copy,
        "checks": verdict("pass"),
    }
    job.write_text(json.dumps(config))

    def result() -> dict:
        return json.loads((root / "manifest.json").read_text())

    assert main(args) == 1
    assert result()["steps"]["dynamics"]["status"] == "unavailable"
    assert "inconclusive" in result()["items"]["sway"]["reason"]
    config["gates"] = verdict("pass")
    job.write_text(json.dumps(config))
    writes = []

    def fake(title, t, panels, path, slowdown):
        writes.append(title)
        path.write_bytes(b"movie")
        return 2

    monkeypatch.setattr(render, "render", fake)
    monkeypatch.setattr(
        render, "frames", lambda *a: iter([np.zeros((2, 2, 3), dtype="uint8")])
    )
    assert main(args) == 1
    items = result()["items"]
    assert items["sway"]["status"] == "rendered"
    assert "inertia" in items["grip-impulse"]["reason"]
    assert "stretch" in items["x-factor"]["reason"]
    assert main(args) == 1
    assert len(writes) == 1
    (root / items["sway"]["video"]).write_bytes(b"corrupt")
    assert main(args) == 1
    assert len(writes) == 2
    config["fit"] = ["-c", "raise SystemExit(3)"]
    job.write_text(json.dumps(config))
    assert main(args) == 1
    assert result()["steps"]["fit"]["status"] == "failed"
    assert result()["items"]["sway"]["status"] == "unavailable"
    config["fit"] = copy
    config["checks"] = ["-c", """print('{"inertia":"pass","force_balance":"pass"}')"""]
    job.write_text(json.dumps(config))
    assert main([*args, "--include", "sway"]) == 0
    old = result()["capture_job"]
    np.savez(
        source, t=[0, 1], sway_m=[2, 3], axis_direction=[1, 1], axis_point_m=[1, 2]
    )
    assert main(args) == 1
    assert result()["capture_job"]["input"] != old["input"]
    assert "invalid axis_direction" in result()["items"]["screw-axes"]["reason"]
    assert "grip_F" in result()["items"]["grip-impulse"]["reason"]
    assert result()["steps"]["report"]["status"] == "ok"

    def fail(*args):
        raise RuntimeError("encoder failed")

    monkeypatch.setattr(render, "render", fail)
    (root / "sway.mp4").unlink()
    assert main(args) == 1
    assert result()["items"]["sway"]["status"] == "failed"
    assert "encoder failed" in (root / "report.html").read_text()
