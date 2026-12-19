"""Failing-first TDD suite for OpenSim 4.6 plugin discovery & ABI matrix.

Offline, deterministic, zero mocks: no network, no ``opensim`` import.

Refs #16346
"""

from __future__ import annotations

import ast
import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

from src.engines.physics_engines.opensim.python import osim46_plugin_discovery as disc
from src.engines.physics_engines.opensim.python.osim46_plugin_contract import (
    OpenSim46ContractError,
)
from src.engines.physics_engines.opensim.python.osim46_plugin_discovery import (
    CpythonAbiMismatchError,
    DuplicatePluginIdError,
    HostAbiEnvironmentV1,
    OpenSimHostVersionMismatchError as OsimVersionMismatch,
    PluginAbiMajorMinorError,
    PluginDescriptorSchemaError,
    PluginDiscoveryAbiError,
    PluginHostEnvironmentError,
    PluginPathSecurityError,
    SimbodyVersionMismatchError,
    ToolchainStdlibAbiError,
    UnpairedPluginLibraryError,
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
        "import src.engines.physics_engines.opensim.python."
        "osim46_plugin_discovery; "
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
        cast(Any, r1).scanned_count = 9  # INV-02: the report DTO is frozen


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


def test_ac01_module_source_imports_neither_ctypes_nor_opensim() -> None:
    """AC-01: the module never imports ``ctypes`` or ``opensim`` at all."""
    tree = ast.parse(Path(disc.__file__).read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    _check(not roots & {"ctypes", "opensim"}, f"Forbidden imports: {roots}")


@pytest.mark.parametrize(
    "payload",
    [b"\xff\xfe{", b"[" * 100000 + b"]" * 100000],
    ids=["non_utf8", "deeply_nested"],
)
def test_ac06_unreadable_descriptor_raises_schema_error(
    tmp_path: Path, payload: bytes
) -> None:
    """AC-06: undecodable or pathologically nested descriptors stay typed."""
    _write_plugin(tmp_path, "libud_bad.so", "bad_plug")
    (tmp_path / "libud_bad.so.abi.json").write_bytes(payload)
    with pytest.raises(PluginDescriptorSchemaError):
        discover_and_verify_plugins(tmp_path, _host())


_BAD_HOSTS: list[tuple[str, Any]] = [
    ("none", None),
    ("list_tag", dataclasses.replace(_host(), stdlib_abi_tag=cast(Any, ["x"]))),
    ("int_simbody_tag", dataclasses.replace(_host(), simbody_abi_tag=cast(Any, 5))),
    ("empty_simbody_tag", dataclasses.replace(_host(), simbody_abi_tag="")),
    ("bool_major", dataclasses.replace(_host(), opensim_major=cast(Any, True))),
    ("opensim_47", dataclasses.replace(_host(), opensim_minor=7)),
    ("inverted_window", dataclasses.replace(_host(), min_abi_minor=3)),
    ("unlisted_cpython", dataclasses.replace(_host(), cpython_abi_tag="cp310-64")),
]


@pytest.mark.parametrize(
    "host", [h for _, h in _BAD_HOSTS], ids=[i for i, _ in _BAD_HOSTS]
)
def test_host_env_violations_raise_typed_discovery_error(
    tmp_path: Path, host: Any
) -> None:
    """PRE: every host-env violation is a PluginDiscoveryAbiError, as documented."""
    _write_plugin(tmp_path)
    with pytest.raises(PluginHostEnvironmentError) as exc_info:
        discover_and_verify_plugins(tmp_path, host)
    _check(isinstance(exc_info.value, PluginDiscoveryAbiError), "Untyped host error")


@pytest.mark.parametrize("orphan", ["evil.so", "EVIL.DLL", "Lib.Dylib"])
def test_library_without_descriptor_fails_closed(tmp_path: Path, orphan: str) -> None:
    """A supported library with no descriptor is refused, not silently skipped."""
    _write_plugin(tmp_path, "a.so", "a_plug")
    (tmp_path / orphan).write_bytes(b"\x7fELF_STUB")
    with pytest.raises(UnpairedPluginLibraryError) as exc_info:
        discover_and_verify_plugins(tmp_path, _host())
    _check(exc_info.value.plugin_id == orphan, "Orphan not named")


def test_uppercase_extension_is_discovered(tmp_path: Path) -> None:
    """Extensions match case-insensitively (Windows-typical ``.DLL``)."""
    _write_plugin(tmp_path, "UD_GOLF.DLL", "ud_golf_win")
    report = discover_and_verify_plugins(tmp_path, _host())
    ids = tuple(p.plugin_id for p in report.admitted_plugins)
    _check(ids == ("ud_golf_win",) and report.scanned_count == 1, f"Bad: {ids}")


def test_dangling_symlinked_descriptor_fails_closed(tmp_path: Path) -> None:
    """A dangling symlinked descriptor is a security failure, not a skip."""
    (tmp_path / "libud.so").write_bytes(b"\x7fELF_STUB")
    try:
        os.symlink(tmp_path / "missing.json", tmp_path / "libud.so.abi.json")
    except OSError:  # pragma: no cover - Windows without developer mode
        pytest.skip("symlink privilege unavailable")
    with pytest.raises(PluginPathSecurityError):
        discover_and_verify_plugins(tmp_path, _host())


def test_errors_join_the_osim46_contract_family_and_share_constants() -> None:
    """DRY: one error family and one set of OpenSim 4.6 ABI constants."""
    from src.engines.physics_engines.opensim.python import osim46_plugin_contract

    _check(issubclass(PluginDiscoveryAbiError, OpenSim46ContractError), "Family")
    for name in ("OPENSIM_46_MAJOR", "OPENSIM_46_MINOR", "REAL_SIZEOF_BYTES"):
        same = getattr(disc, name) is getattr(osim46_plugin_contract, name)
        _check(same, f"{name} is not the shared constant")


def test_unknown_rule_kind_fails_closed() -> None:
    """A mistyped rule kind raises instead of silently acting as the 'no' rule."""
    with pytest.raises(PluginDiscoveryAbiError):
        disc._rule_ok("typo", {"uses_cpython_c_api": False}, _host(), "x")


@pytest.mark.parametrize("plugin_id", ["   ", "\t\n"])
def test_whitespace_only_plugin_id_rejected(tmp_path: Path, plugin_id: str) -> None:
    """A whitespace-only plugin_id is empty for contract purposes."""
    _write_plugin(tmp_path, "libud.so", plugin_id=plugin_id)
    with pytest.raises(PluginDescriptorSchemaError):
        discover_and_verify_plugins(tmp_path, _host())


def test_nul_byte_in_library_relpath_raises_path_security_error(
    tmp_path: Path,
) -> None:
    """A NUL byte in library_relpath stays inside the typed path contract."""
    _write_plugin(tmp_path, "libud.so", overrides={"library_relpath": "libud\x00.so"})
    with pytest.raises(PluginPathSecurityError):
        discover_and_verify_plugins(tmp_path, _host())


def test_non_path_plugin_dir_raises_path_security_error(tmp_path: Path) -> None:
    """A non-Path plugin_dir fails closed typed, not as a raw TypeError."""
    with pytest.raises(PluginPathSecurityError):
        discover_and_verify_plugins(cast(Any, None), _host())
