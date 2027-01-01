"""Turnkey launcher tests (#16847 part 2): doctor first, GUI only when it passes."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from src.motion_capture.rig import __main__ as rig_main
from src.motion_capture.rig import launcher
from src.motion_capture.rig.doctor import CheckResult, Status
from src.motion_capture.rig.launcher import (
    SETTINGS_PATH,
    LauncherSettings,
    cmd_launch,
    decide_launch,
)
from src.shared.python.core.contracts import PreconditionError

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
PS1 = REPO_ROOT / "scripts" / "launch_capture_rig.ps1"
BAT = REPO_ROOT / "scripts" / "launch_capture_rig.bat"

OK = CheckResult("interpreter", Status.OK, "python is usable")
WARN = CheckResult(
    "port:FO", Status.WARN, "FO is behind the 750ex", "Move FO to a laptop port"
)
FAIL = CheckResult(
    "output-path", Status.FAIL, "output is OneDrive-synced", "Pick C:\\Captures"
)


def _settings_doc() -> dict[str, Any]:
    return dict(json.loads(SETTINGS_PATH.read_text(encoding="utf-8")))


class _Recorder:
    """Records the order in which the doctor and the GUI run."""

    def __init__(self, results: list[CheckResult], gui_code: int) -> None:
        self.results = results
        self.gui_code = gui_code
        self.calls: list[str] = []
        self.gui_cmd: list[str] = []
        self.gui_env: dict[str, str] = {}

    def checks(self, _args: Any) -> list[CheckResult]:
        self.calls.append("doctor")
        return self.results

    def run_gui(self, cmd: list[str], env: dict[str, str]) -> int:
        self.calls.append("gui")
        self.gui_cmd, self.gui_env = cmd, env
        return self.gui_code


def _launch(rec: _Recorder, tmp_path: Path) -> int:
    args = rig_main._parser().parse_args(["launch", "--out", str(tmp_path)])
    return cmd_launch(args, checks=rec.checks, gui_runner=rec.run_gui)


def test_failed_preflight_refuses_to_start_gui(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rec = _Recorder([OK, WARN, FAIL], gui_code=0)
    assert _launch(rec, tmp_path) == 2
    assert rec.calls == ["doctor"]
    out = capsys.readouterr().out
    assert "NOT started" in out
    assert "Pick C:\\Captures" in out  # the physical action is in the report
    assert "1 failure" in out


@pytest.mark.parametrize("results", [[OK], [OK, WARN]])
def test_passing_preflight_starts_gui_in_settings_mode(
    results: list[CheckResult], tmp_path: Path
) -> None:
    rec = _Recorder(results, gui_code=0)
    settings = LauncherSettings.load()
    assert _launch(rec, tmp_path) == 0
    assert rec.calls == ["doctor", "gui"]
    assert rec.gui_cmd == [sys.executable, "-m", settings.gui_module]
    assert rec.gui_env[settings.start_mode_env_var] == settings.start_mode
    assert settings.start_mode == "simple"


def test_gui_exit_code_is_returned(tmp_path: Path) -> None:
    assert _launch(_Recorder([OK], gui_code=3), tmp_path) == 3


def test_decision_reports_warnings_without_blocking() -> None:
    decision = decide_launch([OK, WARN], LauncherSettings.load())
    assert decision.start_gui is True
    assert decision.doctor_exit == 1
    assert "1 warning" in decision.summary


def test_settings_must_block_on_failure() -> None:
    doc = _settings_doc()
    doc["block_on_exit_codes"] = [1]
    with pytest.raises(PreconditionError, match="exit code 2"):
        LauncherSettings.from_mapping(doc)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("start_mode", "expert"),
        ("gui_module", ""),
        ("start_mode_env_var", "bad name"),
        ("block_on_exit_codes", [2, 7]),
    ],
)
def test_settings_contract_rejects_bad_values(key: str, value: object) -> None:
    doc = _settings_doc()
    doc[key] = value
    with pytest.raises(PreconditionError):
        LauncherSettings.from_mapping(doc)


def test_cli_dispatches_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rec = _Recorder([FAIL], gui_code=0)
    monkeypatch.setattr(launcher, "gather_checks", rec.checks)
    monkeypatch.setattr(launcher, "run_gui", rec.run_gui)
    assert rig_main.main(["launch", "--out", str(tmp_path)]) == 2
    assert rec.calls == ["doctor"]


def test_windows_scripts_only_start_gui_through_the_launcher() -> None:
    ps1 = PS1.read_text(encoding="utf-8")
    assert "-m src.motion_capture.rig launch" in ps1
    assert "src.tools.capture_rig" not in ps1  # no path around the preflight
    assert "capture_rig_launcher.json" in ps1  # Python candidates come from settings
    assert "exit $LASTEXITCODE" in ps1
    assert "launch_capture_rig.ps1" in BAT.read_text(encoding="utf-8")
