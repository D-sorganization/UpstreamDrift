"""Failing-first TDD suite for OpenSim 4.6 plugin discovery & ABI matrix.

Offline, deterministic, zero mocks: no network, no ``opensim`` import.

Refs #16346
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.engines.physics_engines.opensim.plugin_discovery_abi_matrix_16346 import (
    CpythonAbiMismatchError,
    DuplicatePluginIdError,
    HostAbiEnvironmentV1,
    OpenSimHostVersionMismatchError as OsimVersionMismatch,
    PluginAbiMajorMinorError,
    PluginDescriptorSchemaError,
    PluginPathSecurityError,
    SimbodyVersionMismatchError,
    ToolchainStdlibAbiError,
    discover_and_verify_plugins,
)

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[4]
_BAD_RELPATHS = [
    "../escape.so",
    "/abs/libud.so",
    "${LD_LIBRARY_PATH}/libud.so",
    "%LD_LIBRARY_PATH%\\libud.so",
    "sub/../../libud.so",
]


def _check(cond: bool, msg: str) -> None:
    if not cond:
        pytest.fail(msg)


def _host() -> HostAbiEnvironmentV1:
    # OpenSim 4.6 host, simbody-post38 tag, gcc c++11, cp312-64, ABI 1..[0,2].
    return HostAbiEnvironmentV1(
        4, 6, "simbody-post38-osim46", "libstdc++_cxx11", "cp312-64", 1, 0, 2
    )


def _write_plugin(
    root: Path,
    filename: str = "libud_golf.so",
    plugin_id: str = "ud_osim46_golf",
    overrides: dict[str, object] | None = None,
) -> None:
    (root / filename).write_bytes(b"\x7fELF_STUB")
    meta: dict[str, object] = {
        "schema_version": "ud_osim46_plugin_desc_v1",
        "plugin_id": plugin_id,
        "library_relpath": filename,
        "opensim_major": 4,
        "opensim_minor": 6,
        "abi_major": 1,
        "abi_minor": 1,
        "sizeof_real": 8,
        "uses_cpython_c_api": False,
        "simbody_abi_tag": "simbody-post38-osim46",
        "stdlib_abi_tag": "libstdc++_cxx11",
        "cpython_abi_tag": "cp312-64",
    }
    if overrides:
        meta.update(overrides)
    (root / f"{filename}.abi.json").write_text(json.dumps(meta), encoding="utf-8")


def test_ac01_zero_opensim_import_under_python_o() -> None:
    """AC-01: Importing the module under python -O never imports opensim."""
    probe = (
        "import sys; sys.modules['opensim'] = None; "
        "import src.engines.physics_engines.opensim."
        "plugin_discovery_abi_matrix_16346; "
        "raise SystemExit(0 if sys.modules['opensim'] is None else 1)"
    )
    cmd = [sys.executable, "-O", "-c", probe]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=_ROOT)
    _check(res.returncode == 0, f"Import failed or touched opensim: {res.stderr}")


def test_ac02_deterministic_multi_ext_discovery_and_digest(tmp_path: Path) -> None:
    """AC-02: Discovers .so/.dylib/.dll deterministically; ignores non-libs."""
    (tmp_path / "README.txt").write_text("ignore me", encoding="utf-8")
    _write_plugin(tmp_path, "b_win.dll", plugin_id="z_plugin_win")
    _write_plugin(tmp_path, "a_lin.so", plugin_id="a_plugin_lin")
    _write_plugin(tmp_path, "c_mac.dylib", plugin_id="m_plugin_mac")
    r1 = discover_and_verify_plugins(tmp_path, _host())
    r2 = discover_and_verify_plugins(tmp_path, _host())
    ids = tuple(p.plugin_id for p in r1.admitted_plugins)
    _check(ids == ("a_plugin_lin", "m_plugin_mac", "z_plugin_win"), f"Bad: {ids}")
    _check(r1.scanned_count == 3, f"Expected 3 scanned, got {r1.scanned_count}")
    ok = len(r1.report_sha256) == 64 and r1.report_sha256 == r2.report_sha256
    _check(ok, "Digest missing or drifting across runs")
    with pytest.raises(dataclasses.FrozenInstanceError):
        r1.scanned_count = 9  # INV-02: the report DTO is frozen


@pytest.mark.parametrize("bad_relpath", _BAD_RELPATHS)
def test_ac03_path_traversal_and_env_tokens_rejected(tmp_path, bad_relpath) -> None:
    """AC-03: Traversal, absolute and env-token paths fail closed."""
    _write_plugin(tmp_path, "libud_bad.so", overrides={"library_relpath": bad_relpath})
    with pytest.raises(PluginPathSecurityError) as exc_info:
        discover_and_verify_plugins(tmp_path, _host())
    code = exc_info.value.code
    _check(code == "PATH_SECURITY_VIOLATION", f"Wrong code: {code}")


def test_ac03_symlink_binary_rejected(tmp_path: Path) -> None:
    """AC-03: A symlinked shared library fails closed before admission."""
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"\x7fELF")
    plug_dir = tmp_path / "plugins"
    plug_dir.mkdir()
    try:
        os.symlink(outside, plug_dir / "libud_link.so")
    except OSError:  # pragma: no cover - Windows without developer mode
        pytest.skip("symlink privilege unavailable")
    (plug_dir / "libud_link.so.abi.json").write_text("{}", encoding="utf-8")
    with pytest.raises(PluginPathSecurityError):
        discover_and_verify_plugins(plug_dir, _host())


def test_ac04_duplicate_plugin_id_rejected(tmp_path: Path) -> None:
    """AC-04: Two descriptors claiming one plugin_id fail closed."""
    _write_plugin(tmp_path, "lib_first.so", plugin_id="dup_golf")
    _write_plugin(tmp_path, "lib_second.dylib", plugin_id="dup_golf")
    with pytest.raises(DuplicatePluginIdError) as exc_info:
        discover_and_verify_plugins(tmp_path, _host())
    _check(exc_info.value.plugin_id == "dup_golf", "Missing duplicate plugin_id")
    _check(exc_info.value.expected == "unique", "Duplicate expected sentinel")


@pytest.mark.parametrize(
    ("overrides", "expected_exc", "expected_field"),
    [
        ({"opensim_minor": 5}, OsimVersionMismatch, "opensim_version"),
        ({"simbody_abi_tag": "3.8"}, SimbodyVersionMismatchError, "simbody_abi_tag"),
        ({"stdlib_abi_tag": "libc++"}, ToolchainStdlibAbiError, "stdlib_abi_tag"),
        ({"cpython_abi_tag": "cp310-64"}, CpythonAbiMismatchError, "cpython_abi_tag"),
        ({"uses_cpython_c_api": True}, CpythonAbiMismatchError, "uses_cpython_c_api"),
        ({"abi_major": 2}, PluginAbiMajorMinorError, "abi_major"),
        ({"abi_minor": 5}, PluginAbiMajorMinorError, "abi_minor"),
        ({"sizeof_real": 4}, PluginAbiMajorMinorError, "sizeof_real"),
    ],
)
def test_ac05_abi_mismatch_matrix_explicit_errors(
    tmp_path, overrides, expected_exc, expected_field
) -> None:
    """AC-05: Each ABI incompatibility raises its exact typed exception."""
    _write_plugin(tmp_path, "libud_fault.so", "fault_plug", overrides)
    with pytest.raises(expected_exc) as exc_info:
        discover_and_verify_plugins(tmp_path, _host())
    _check(exc_info.value.plugin_id == "fault_plug", "Wrong plugin_id")
    _check(exc_info.value.field == expected_field, "Wrong field")


@pytest.mark.parametrize(
    "overrides", [{"abi_major": True}, {"abi_minor": float("nan")}]
)
def test_ac06_pre_coercion_bool_and_nan_rejected(tmp_path, overrides) -> None:
    """AC-06: Bools in int fields and NaN/Infinity fail closed pre-coercion."""
    _write_plugin(tmp_path, "libud_bad.so", "bad_plug", overrides)
    with pytest.raises(PluginDescriptorSchemaError):
        discover_and_verify_plugins(tmp_path, _host())
