"""Exercise the scheduled smoke offline, including real raster measurements."""

import hashlib
import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts import render_preset_smoke as smoke

pytestmark = pytest.mark.unit
COMMIT = "a" * 40
TODAY = date(2026, 12, 31)


def test_pinned_smoke(tmp_path: Path) -> None:
    workflow = smoke.ROOT / ".github/workflows/render-preset-smoke.yml"
    spec = yaml.load(workflow.read_text(), Loader=yaml.BaseLoader)
    assert spec["on"] == {"schedule": [{"cron": "17 4 * * *"}]}
    assert spec["permissions"] == {"contents": "read"}
    job = spec["jobs"]["smoke"]
    assert job["runs-on"] == "d-sorg-fleet-docker"
    assert (
        job["env"]["PROFILE_SHA256"]
        == hashlib.sha256(smoke.PROFILE.read_bytes()).hexdigest()
    )
    assert smoke.run(tmp_path, COMMIT, TODAY)
    (receipt,) = tmp_path.glob("*.json")
    data = json.loads(receipt.read_text())
    assert data["status"] == "pass" and data["commit"] == COMMIT
    assert len(data["attempts"]) == 1


def test_job_materializes_pinned_tools_before_import() -> None:
    """The smoke imports ``src``, which needs the pinned Tools tree (#17992)."""
    workflow = smoke.ROOT / ".github/workflows/render-preset-smoke.yml"
    steps = yaml.safe_load(workflow.read_text())["jobs"]["smoke"]["steps"]
    uses = [step.get("uses", "") for step in steps]
    (smoke_step,) = [
        index
        for index, step in enumerate(steps)
        if "scripts.render_preset_smoke " in step.get("run", "")
    ]
    assert "./.github/actions/fetch-pinned-tools" in uses[:smoke_step]


def test_smoke_runs_without_installed_packages(tmp_path: Path) -> None:
    """The job installs no dependencies, so the import path stays stdlib-only."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, "-S", "-m", "scripts.render_preset_smoke", tmp_path, COMMIT],
        cwd=smoke.ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=50,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_only_nightly_replays_and_retains_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = smoke.observe
    calls = []

    def broken(*args: Any) -> dict[str, Any]:
        attempt = original(*args)
        calls.append(attempt["run_id"])
        attempt["keyframes"]["impact"]["ball_pos_m"][0] += 1
        return attempt

    monkeypatch.setattr(smoke, "observe", broken)
    assert not smoke.run(tmp_path, COMMIT, TODAY)
    (path,) = tmp_path.glob("*.json")
    assert json.loads(path.read_text())["quarantine_until"] is None
    assert len(calls) == 1
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    monkeypatch.setenv("GITHUB_WORKFLOW_REF", smoke.WORKFLOW)
    monkeypatch.setenv("GITHUB_SHA", COMMIT)
    assert not smoke.run(tmp_path, COMMIT, TODAY)
    state = json.loads(path.read_text())
    assert state["effective_status"] == "glitchy"
    assert len(calls) == 3 and calls[-1] != calls[-2]
    deadline = state["quarantine_until"]
    monkeypatch.setattr(smoke, "observe", original)
    assert not smoke.run(tmp_path, COMMIT, date(2027, 1, 10))
    expired = json.loads(path.read_text())
    assert expired["expired"] and expired["quarantine_until"] == deadline


def test_stale_scene_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "scene.json"
    source.write_bytes(smoke.SCENE.read_bytes() + b" ")
    monkeypatch.setattr(smoke, "SCENE", source)
    assert not smoke.run(tmp_path / "results", COMMIT, TODAY)
    (receipt,) = (tmp_path / "results").glob("*.json")
    assert "stale_lock" in json.loads(receipt.read_text())["failures"]
