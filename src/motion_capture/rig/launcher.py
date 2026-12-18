"""Turnkey capture-rig launcher: run the ``doctor`` preflight, then the GUI (#16847).

``python -m src.motion_capture.rig launch --out DIR [--plan P]`` runs every
doctor check first and prints the report, one physical action per problem.
The Capture Rig window starts only when the doctor's exit code is not one the
settings block on; exit code 2 (a failure) always blocks. The requested start
mode is handed to the GUI process in the environment variable the settings name.

Behaviour lives in ``src/config/capture_rig_launcher.json``; the Windows entry
points ``scripts/launch_capture_rig.ps1`` / ``.bat`` only find a working Python
and call this command, so there is no path to the GUI that skips the preflight.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.shared.python.core.contracts import require
from src.shared.python.core.process_safety import managed_popen

from .doctor import CheckResult, Status, exit_code, gather_checks, render_text

SETTINGS_PATH = (
    Path(__file__).resolve().parents[2] / "config" / "capture_rig_launcher.json"
)
START_MODES = ("simple", "advanced")


def _exit_for(status: Status) -> int:
    """The doctor's exit code for a report whose worst result is ``status``."""
    return exit_code([CheckResult(status.value, status, status.value, status.value)])


_FAIL_EXIT = _exit_for(Status.FAIL)
_DOCTOR_EXITS = frozenset(_exit_for(s) for s in Status)
_MODULE_RE = re.compile(r"\A[A-Za-z_]\w*(\.[A-Za-z_]\w*)*\Z")
_ENV_RE = re.compile(r"\A[A-Z_][A-Z0-9_]*\Z")

Checks = Callable[[argparse.Namespace], Sequence[CheckResult]]
GuiRunner = Callable[[list[str], dict[str, str]], int]


@dataclass(frozen=True)
class LauncherSettings:
    """Validated launcher behaviour. Invariant: a doctor failure always blocks."""

    gui_module: str
    start_mode: str
    start_mode_env_var: str
    block_on_exit_codes: frozenset[int]

    def __post_init__(self) -> None:
        require(
            bool(_MODULE_RE.match(self.gui_module)), "bad gui_module", self.gui_module
        )
        require(self.start_mode in START_MODES, "unknown start_mode", self.start_mode)
        require(
            bool(_ENV_RE.match(self.start_mode_env_var)),
            "bad start_mode_env_var",
            self.start_mode_env_var,
        )
        require(
            self.block_on_exit_codes <= _DOCTOR_EXITS,
            "block_on_exit_codes must be doctor exit codes",
            sorted(self.block_on_exit_codes),
        )
        require(
            _FAIL_EXIT in self.block_on_exit_codes,
            f"block_on_exit_codes must include exit code {_FAIL_EXIT}",
            sorted(self.block_on_exit_codes),
        )

    @classmethod
    def from_mapping(cls, doc: Mapping[str, Any]) -> LauncherSettings:
        """Build settings from the parsed JSON document."""
        codes = doc["block_on_exit_codes"]
        require(isinstance(codes, list), "block_on_exit_codes must be a list", codes)
        return cls(
            gui_module=str(doc["gui_module"]),
            start_mode=str(doc["start_mode"]),
            start_mode_env_var=str(doc["start_mode_env_var"]),
            block_on_exit_codes=frozenset(int(c) for c in codes),
        )

    @classmethod
    def load(cls, path: Path = SETTINGS_PATH) -> LauncherSettings:
        """Read and validate the launcher settings file."""
        return cls.from_mapping(json.loads(path.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class LaunchDecision:
    """Whether to start the GUI, the doctor's exit code and a one-line summary."""

    start_gui: bool
    doctor_exit: int
    summary: str


def _tally(results: Sequence[CheckResult], status: Status, noun: str) -> str:
    n = sum(1 for r in results if r.status is status)
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def decide_launch(
    results: Sequence[CheckResult], settings: LauncherSettings
) -> LaunchDecision:
    """Decide from the doctor results whether the capture rig may start."""
    code = exit_code(results)
    tally = f"{_tally(results, Status.FAIL, 'failure')}, {_tally(results, Status.WARN, 'warning')}"
    if code in settings.block_on_exit_codes:
        summary = (
            f"Capture rig NOT started: preflight exit {code} ({tally}). "
            "Do each action marked -> above, then run the launcher again."
        )
        return LaunchDecision(False, code, summary)
    summary = f"Preflight exit {code} ({tally}); starting capture rig in {settings.start_mode} mode."
    return LaunchDecision(True, code, summary)


def gui_command(settings: LauncherSettings, python: str) -> list[str]:
    """The command that starts the Capture Rig window with ``python``."""
    return [python, "-m", settings.gui_module]


def gui_environment(
    settings: LauncherSettings, base: Mapping[str, str]
) -> dict[str, str]:
    """``base`` plus the start-mode hand-off variable for the GUI process."""
    return {**base, settings.start_mode_env_var: settings.start_mode}


def run_gui(cmd: list[str], env: dict[str, str]) -> int:
    """Run the GUI to completion and return its exit code."""
    with managed_popen(cmd, env=env) as proc:
        pass
    return int(proc.returncode)


def add_launch_parser(sub: Any) -> None:
    """Declare the ``launch`` subcommand on the rig CLI."""
    launch = sub.add_parser(
        "launch", help="run the doctor, then start the GUI if it passes"
    )
    launch.add_argument("--out", type=Path, required=True, help="capture output folder")
    launch.add_argument("--plan", type=Path, default=None)
    launch.add_argument("--settings", type=Path, default=SETTINGS_PATH)


def cmd_launch(
    args: argparse.Namespace,
    *,
    checks: Checks | None = None,
    gui_runner: GuiRunner | None = None,
) -> int:
    """Preflight, print the report and start the GUI only when allowed."""
    settings = LauncherSettings.load(args.settings)
    results = list((checks or gather_checks)(args))
    decision = decide_launch(results, settings)
    sys.stdout.write(f"{render_text(results)}\n{decision.summary}\n")
    sys.stdout.flush()
    if not decision.start_gui:
        return decision.doctor_exit
    # Module globals are looked up at call time, so the CLI path can be patched in tests.
    runner = gui_runner or run_gui
    return runner(
        gui_command(settings, sys.executable), gui_environment(settings, os.environ)
    )
