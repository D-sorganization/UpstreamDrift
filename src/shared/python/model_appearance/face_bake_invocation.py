"""Out-of-process headless Blender albedo bake (#16719 NecroMatcher Phase 1).

The albedo bake runs in Blender, which is GPL. UpstreamDrift never imports
``bpy`` (or MPFB2/MakeHuman): it starts Blender as a separate process,
headless (``--background``) and with factory settings (``--factory-startup``),
hands it a reviewed bake script file and the paths, and reads back one PNG.
Arguments are passed as a list, never through a shell. Every number comes
from ``face_bake_invocation_settings.json`` beside this module.

The failure path is closed: a nonzero exit, a timeout, a missing or empty
output, or ``bpy`` found loaded in this process raises :class:`BlenderBakeError`.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SETTINGS_PATH = Path(__file__).with_name("face_bake_invocation_settings.json")
HEADLESS_FLAG = "--background"
FACTORY_FLAG = "--factory-startup"
ARGUMENT_SEPARATOR = "--"
_IN_PROCESS_GPL_MODULES = ("bpy", "mpfb", "makehuman")

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


class BlenderBakeError(RuntimeError):
    """The out-of-process bake failed; no albedo is returned."""


def _flags(values: object, name: str) -> tuple[str, ...]:
    if isinstance(values, str) or not isinstance(values, (list, tuple)):
        raise ValueError(f"{name} must be a list of option strings")
    flags = tuple(values)
    if not all(isinstance(v, str) and v.startswith("--") for v in flags):
        raise ValueError(f"{name} must hold options that start with '--'")
    return flags


@dataclass(frozen=True)
class BakeInvocationSettings:
    """Validated ``face_bake_invocation_settings.json`` (``ValueError`` when invalid)."""

    timeout_s: float
    required_flags: tuple[str, ...]
    script_flag: str
    forbidden_flags: tuple[str, ...]
    min_output_bytes: int
    stderr_tail_chars: int

    def __post_init__(self) -> None:
        if isinstance(self.timeout_s, bool) or not isinstance(
            self.timeout_s, (int, float)
        ):
            raise ValueError(f"timeout_s must be a real number, got {self.timeout_s!r}")
        try:
            timeout = float(self.timeout_s)
        except OverflowError as exc:
            raise ValueError("timeout_s is too large for a float") from exc
        if not math.isfinite(timeout) or timeout <= 0.0:
            raise ValueError("timeout_s must be positive and finite")
        required = _flags(self.required_flags, "required_flags")
        forbidden = _flags(self.forbidden_flags, "forbidden_flags")
        for flag in (HEADLESS_FLAG, FACTORY_FLAG):
            if flag not in required:
                raise ValueError(f"required_flags must include {flag}")
        if self.script_flag in forbidden or set(required) & set(forbidden):
            raise ValueError("a forbidden flag cannot be required or the script flag")
        if self.script_flag != "--python":
            raise ValueError(
                "script_flag must be --python (a reviewed file, not an expression)"
            )
        for name in ("min_output_bytes", "stderr_tail_chars"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        object.__setattr__(self, "timeout_s", timeout)
        object.__setattr__(self, "required_flags", required)
        object.__setattr__(self, "forbidden_flags", forbidden)


def load_bake_invocation_settings(path: Path | None = None) -> BakeInvocationSettings:
    """Read the settings file; ``KeyError`` for a missing key, else as the class."""
    raw: dict[str, Any] = json.loads(
        (path or SETTINGS_PATH).read_text(encoding="utf-8")
    )
    return BakeInvocationSettings(
        timeout_s=raw["timeout_s"],
        required_flags=tuple(raw["required_flags"]),
        script_flag=raw["script_flag"],
        forbidden_flags=tuple(raw["forbidden_flags"]),
        min_output_bytes=raw["min_output_bytes"],
        stderr_tail_chars=raw["stderr_tail_chars"],
    )


def _absolute(path: Path, name: str) -> Path:
    if not isinstance(path, Path) or not path.is_absolute():
        raise ValueError(f"{name} must be an absolute path, got {path!r}")
    return path


@dataclass(frozen=True)
class BlenderBakeRequest:
    """Paths for one bake; every precondition is checked on construction."""

    blender_executable: Path
    bake_script: Path
    mesh_path: Path
    output_path: Path

    def __post_init__(self) -> None:
        exe = _absolute(self.blender_executable, "blender_executable")
        if not exe.is_file() or not os.access(exe, os.X_OK):
            raise ValueError(f"blender_executable is not an executable file: {exe}")
        script = _absolute(self.bake_script, "bake_script")
        if script.suffix != ".py" or not script.is_file():
            raise ValueError(f"bake_script must be an existing .py file: {script}")
        mesh = _absolute(self.mesh_path, "mesh_path")
        if not mesh.is_file():
            raise ValueError(f"mesh_path does not exist: {mesh}")
        out = _absolute(self.output_path, "output_path")
        if out.suffix.lower() != ".png":
            raise ValueError(f"output_path must be a .png file: {out}")
        if not out.parent.is_dir():
            raise ValueError(f"output_path directory does not exist: {out.parent}")


def build_bake_command(
    request: BlenderBakeRequest, settings: BakeInvocationSettings
) -> tuple[str, ...]:
    """The argv for one headless, factory-clean bake (no shell, no inline code).

    Postcondition: the required flags precede the script flag, the bake
    arguments follow ``--``, and no forbidden flag appears.
    """
    command = (
        str(request.blender_executable),
        *settings.required_flags,
        settings.script_flag,
        str(request.bake_script),
        ARGUMENT_SEPARATOR,
        "--mesh",
        str(request.mesh_path),
        "--out",
        str(request.output_path),
    )
    if set(command) & set(settings.forbidden_flags):
        raise BlenderBakeError("built command carries a forbidden flag")
    return command


def _refuse_in_process_gpl(stage: str) -> None:
    loaded = [name for name in _IN_PROCESS_GPL_MODULES if name in sys.modules]
    if loaded:
        raise BlenderBakeError(
            f"{stage}: {', '.join(loaded)} loaded in-process; bpy must not be"
        )


def _stderr_tail(text: str | bytes | None, limit: int) -> str:
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    return text[-limit:].strip()


def run_blender_bake(
    request: BlenderBakeRequest,
    settings: BakeInvocationSettings | None = None,
    runner: Runner = subprocess.run,
) -> Path:
    """Run the bake in a separate Blender process and return the albedo PNG.

    Raises :class:`BlenderBakeError` when ``bpy`` is loaded in this process
    (before or after), the process times out or exits nonzero, or the output
    is missing or smaller than ``min_output_bytes``.
    """
    active = settings or load_bake_invocation_settings()
    _refuse_in_process_gpl("before bake")
    command = build_bake_command(request, active)
    try:
        completed = runner(
            list(command),
            capture_output=True,
            text=True,
            timeout=active.timeout_s,
            check=False,
            shell=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise BlenderBakeError(
            f"Blender bake timed out after {active.timeout_s} s: "
            f"{_stderr_tail(exc.stderr, active.stderr_tail_chars)}"
        ) from exc
    _refuse_in_process_gpl("after bake")
    if completed.returncode != 0:
        raise BlenderBakeError(
            f"Blender bake exited {completed.returncode}: "
            f"{_stderr_tail(completed.stderr, active.stderr_tail_chars)}"
        )
    out = request.output_path
    if not out.is_file() or out.stat().st_size < active.min_output_bytes:
        raise BlenderBakeError(f"Blender bake wrote no output albedo at {out}")
    return out
