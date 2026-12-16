"""Out-of-process headless Blender bake invocation (#16719 NecroMatcher Phase 1).

Acceptance: "Out-of-process headless Blender invocation verified with zero GPL
imports in UpstreamDrift." Blender is not needed here: a stand-in executable
records its argv and process id, so the tests prove the bake runs in another
process, headless, with factory settings, and that ``bpy`` never loads
in-process.
"""

from __future__ import annotations

import json
import os
import stat
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from src.shared.python.model_appearance import face_bake_invocation as fbi
from src.shared.python.model_appearance.face_provenance import copyleft_imports

pytestmark = pytest.mark.unit

_FAKE_BLENDER = """#!{python}
import json, os, sys, time
argv = sys.argv[1:]
record = {{"pid": os.getpid(), "argv": argv}}
with open({record!r}, "w", encoding="utf-8") as fh:
    json.dump(record, fh)
mode = {mode!r}
if mode == "fail":
    sys.stderr.write("bake script raised: no UV layer\\n")
    sys.exit(3)
if mode == "sleep":
    time.sleep(30)
out = argv[argv.index("--out") + 1]
if mode == "ok":
    with open(out, "wb") as fh:
        fh.write(b"\\x89PNG\\r\\n\\x1a\\n" + b"\\0" * 64)
"""


def _executable(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _request(tmp_path: Path, mode: str = "ok") -> tuple[fbi.BlenderBakeRequest, Path]:
    record = tmp_path / "record.json"
    blender = _executable(
        tmp_path / "blender",
        _FAKE_BLENDER.format(python=sys.executable, record=str(record), mode=mode),
    )
    script = tmp_path / "bake_albedo.py"
    script.write_text("# runs inside Blender only\n", encoding="utf-8")
    mesh = tmp_path / "head_uv.obj"
    mesh.write_text("v 0 0 0\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    request = fbi.BlenderBakeRequest(
        blender_executable=blender,
        bake_script=script,
        mesh_path=mesh,
        output_path=out_dir / "albedo.png",
    )
    return request, record


# ---- Settings -------------------------------------------------------------


def test_shipped_settings_are_headless_and_factory_clean() -> None:
    settings = fbi.load_bake_invocation_settings()
    assert settings.timeout_s > 0.0
    assert "--background" in settings.required_flags
    assert "--factory-startup" in settings.required_flags
    assert "--python-expr" in settings.forbidden_flags
    assert settings.min_output_bytes > 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"timeout_s": 0.0},
        {"timeout_s": float("nan")},
        {"timeout_s": float("inf")},
        {"timeout_s": True},
        {"timeout_s": False},
        {"timeout_s": "10.0"},
        {"timeout_s": None},
        {"timeout_s": 10**400},
        {"min_output_bytes": 0},
        {"required_flags": ("--factory-startup",)},
        {"required_flags": ("--background", "--python-expr")},
        {"script_flag": "--python-expr"},
    ],
)
def test_settings_reject_unsafe_values(overrides: dict[str, object]) -> None:
    base = fbi.load_bake_invocation_settings()
    with pytest.raises(ValueError):
        replace(base, **overrides)  # type: ignore[arg-type]


# ---- Request preconditions --------------------------------------------------


def test_request_rejects_relative_paths(tmp_path: Path) -> None:
    request, _ = _request(tmp_path)
    with pytest.raises(ValueError, match="absolute"):
        replace(request, mesh_path=Path("head_uv.obj"))


def test_request_rejects_a_non_executable_blender(tmp_path: Path) -> None:
    request, _ = _request(tmp_path)
    plain = tmp_path / "not_blender"
    plain.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="executable"):
        replace(request, blender_executable=plain)


def test_request_rejects_a_non_python_script(tmp_path: Path) -> None:
    request, _ = _request(tmp_path)
    other = tmp_path / "bake.txt"
    other.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match=r"\.py"):
        replace(request, bake_script=other)


@pytest.mark.parametrize("name", ["albedo.jpg", "missing_dir/albedo.png"])
def test_request_rejects_bad_output_paths(tmp_path: Path, name: str) -> None:
    request, _ = _request(tmp_path)
    with pytest.raises(ValueError, match="output"):
        replace(request, output_path=tmp_path / name)


# ---- Command -----------------------------------------------------------------


def test_command_is_headless_factory_clean_and_shell_free(tmp_path: Path) -> None:
    request, _ = _request(tmp_path)
    settings = fbi.load_bake_invocation_settings()
    command = fbi.build_bake_command(request, settings)

    assert all(isinstance(part, str) for part in command)
    assert command[0] == str(request.blender_executable)
    script_at = command.index(settings.script_flag)
    for flag in settings.required_flags:
        assert command.index(flag) < script_at
    assert command[script_at + 1] == str(request.bake_script)
    separator = command.index("--")
    assert command[separator + 1 :] == (
        "--mesh",
        str(request.mesh_path),
        "--out",
        str(request.output_path),
    )
    assert not set(command) & set(settings.forbidden_flags)


# ---- Running out of process ---------------------------------------------------


def test_bake_runs_in_a_separate_process_without_loading_bpy(tmp_path: Path) -> None:
    request, record = _request(tmp_path)
    settings = fbi.load_bake_invocation_settings()

    result = fbi.run_blender_bake(request, settings)

    seen = json.loads(record.read_text(encoding="utf-8"))
    assert seen["pid"] != os.getpid()
    assert tuple(seen["argv"]) == fbi.build_bake_command(request, settings)[1:]
    assert result == request.output_path
    assert result.stat().st_size >= settings.min_output_bytes
    assert "bpy" not in sys.modules


def test_failed_bake_raises_with_the_stderr_tail(tmp_path: Path) -> None:
    request, _ = _request(tmp_path, mode="fail")
    with pytest.raises(fbi.BlenderBakeError, match="no UV layer"):
        fbi.run_blender_bake(request)


def test_bake_without_an_output_file_fails_closed(tmp_path: Path) -> None:
    request, _ = _request(tmp_path, mode="silent")
    with pytest.raises(fbi.BlenderBakeError, match="output"):
        fbi.run_blender_bake(request)


def test_bake_that_overruns_the_timeout_fails_closed(tmp_path: Path) -> None:
    request, _ = _request(tmp_path, mode="sleep")
    quick = replace(fbi.load_bake_invocation_settings(), timeout_s=0.5)
    with pytest.raises(fbi.BlenderBakeError, match="timed out"):
        fbi.run_blender_bake(request, quick)


def test_bake_refuses_to_run_when_bpy_is_loaded_in_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, record = _request(tmp_path)
    monkeypatch.setitem(sys.modules, "bpy", object())
    with pytest.raises(fbi.BlenderBakeError, match="bpy"):
        fbi.run_blender_bake(request)
    assert not record.exists()


def test_invocation_module_has_no_copyleft_imports() -> None:
    assert copyleft_imports(Path(fbi.__file__)) == []
