"""Synthetic capture job with real subprocess boundaries."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from src.tools.swing_report_package.cli import main

pytestmark = pytest.mark.unit


COPY = ["-c", "import shutil,sys; shutil.copyfile(*sys.argv[1:])"]


@pytest.fixture
def writes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    from scripts.kinetics_showcase import render

    writes = []

    def fake(title, t, panels, path, slowdown):
        writes.append(title)
        path.write_bytes(b"movie")
        return 2

    monkeypatch.setattr(render, "render", fake)
    monkeypatch.setattr(
        render, "frames", lambda *a: iter([np.zeros((2, 2, 3), dtype="uint8")])
    )
    return writes


def test_capture_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writes: list[str]
) -> None:
    from scripts.kinetics_showcase import render

    source = tmp_path / "source.npz"
    np.savez(source, t=[0, 1], sway_m=[0, 1])
    job = tmp_path / "job.json"
    root = tmp_path / "out"
    args = ["--capture", str(source), "--job", str(job), "--out", str(root)]
    copy = COPY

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


PASSING = dict.fromkeys(("verdict", "inertia", "force_balance"), "pass")


def _joint_power_job(stage: str, command: list[str]) -> list[str]:
    np.savez("source.npz", t=[0, 1], joint_power_W=[1, 2])
    passing = f"print('{json.dumps(PASSING)}')"
    config = dict.fromkeys(("ingest", "fit", "dynamics"), COPY)
    config.update(dict.fromkeys(("gates", "checks"), ["-c", passing]))
    config[stage] = command
    Path("job.json").write_text(json.dumps(config))
    return [
        "--capture",
        "source.npz",
        "--job",
        "job.json",
        "--out",
        "out",
        "--include",
        "joint-power",
    ]


@pytest.mark.parametrize(
    "command, edit_helper",
    [
        (["-u", "local/evaluate.py"], False),
        (["local/evaluate.py"], True),
        (["-u", "local/evaluate.py"], True),
        (["-m", "local.evaluate"], True),
        (["-um", "local.evaluate"], False),
        (["-Bm", "local.evaluate"], False),
        (["-m", "local.evaluate"], False),
        (
            [
                "-c",
                "import runpy,sys; runpy.run_path(sys.argv[1])",
                "local/evaluate.py",
            ],
            False,
        ),
    ],
)
@pytest.mark.parametrize(
    "stage, key", [("gates", "verdict"), ("checks", "force_balance")]
)
def test_resume_rechecks_edited_evaluator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    writes: list[str],
    command: list[str],
    edit_helper: bool,
    stage: str,
    key: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    evaluator = Path("local/evaluate.py")
    evaluator.parent.mkdir()
    evaluator.with_name("__init__.py").touch()
    evidence = PASSING.copy()
    passing = f"print('{json.dumps(evidence)}')"
    edited = evaluator
    if edit_helper:
        evaluator.write_text(
            "from . import helper" if "-m" in command else "import helper"
        )
        edited = evaluator.with_name("helper.py")
    edited.write_text(passing)
    args = _joint_power_job(stage, command)
    assert main(args) == 0
    assert len(writes) == 1
    timestamp = edited.stat().st_mtime_ns
    evidence[key] = "fail"
    edited.write_text(f"print('{json.dumps(evidence)}')")
    os.utime(edited, ns=(timestamp, timestamp))
    assert main(args) == 1
    result = json.loads(Path("out/manifest.json").read_text())
    assert result["steps"][stage]["reason"] == f"{stage}: {key}: fail"
    assert result["items"]["joint-power"]["status"] == "unavailable"
    assert ".mp4" not in Path("out/report.html").read_text()


def test_adapter_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.tools.swing_report_package import capture_job

    monkeypatch.setattr(capture_job, "ADAPTER_TIMEOUT", 0.05)
    monkeypatch.chdir(tmp_path)
    Path("source").touch()
    config = dict.fromkeys(capture_job.STAGES, ["-c", "import time; time.sleep(1)"])
    Path("job.json").write_text(json.dumps(config))
    assert main(["--capture", "source", "--job", "job.json", "--out", "out"]) == 1
    result = json.loads(Path("out/manifest.json").read_text())
    assert "timed out" in result["steps"]["ingest"]["reason"]
    assert result["items"]["sway"]["status"] == "unavailable"


@pytest.mark.parametrize("stage", ["gates", "checks"])
def test_resume_requires_matching_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writes: list[str], stage: str
) -> None:
    monkeypatch.chdir(tmp_path)
    evidence = PASSING.copy()
    args = _joint_power_job(stage, ["-c", "print(open('evidence.json').read())"])
    Path("evidence.json").write_text(json.dumps(evidence))
    assert main(args) == 0
    assert main(args) == 0
    assert len(writes) == 1
    Path("evidence.json").write_text(json.dumps({**evidence, "revision": 2}))
    assert main(args) == 0
    assert len(writes) == 2
