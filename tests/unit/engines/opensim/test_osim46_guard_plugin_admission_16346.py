"""Failing-first TDD & DbC tests for UpstreamDrift#16346 (OpenSim 4.6 slice 1).

Covers the fail-closed runtime guard and the zero-fork plugin ABI / SHA-256
admission gate. Runs offline: no network, no ``unittest.mock``, no native runtime.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.machinery
import sys
import types
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.engines.physics_engines.opensim.python import (
    opensim_guard,
    osim46_plugin_contract,
)
from src.engines.physics_engines.opensim.python.opensim_guard import (
    OpenSimUnavailableError,
    OpenSimVersionError,
    is_opensim_available,
    require_opensim_46,
)
from src.engines.physics_engines.opensim.python.osim46_plugin_contract import (
    UD_OSIM_ABI_MAJOR,
    OpenSim46ContractError,
    OpenSim46PluginIsolationError,
    OpenSimAbiMismatchError,
    OpenSimAssetAdmissionError,
    OpenSimRemovedApiError,
    PluginAbiInfo,
    PluginManifestV1,
    reject_removed_46_apis,
    verify_zero_fork_plugin_admission,
)

pytestmark = pytest.mark.unit
_PLUGIN_BYTES = b"\x7fELF_UD_OSIM46_PLUGIN_BINARY"
_PLUGIN_NAME = "libud_osim46_plugin.so"


def _abi(**overrides: Any) -> PluginAbiInfo:
    fields: dict[str, Any] = {
        "opensim_major": 4,
        "opensim_minor": 6,
        "sizeof_real": 8,
        "abi_major": UD_OSIM_ABI_MAJOR,
        "stdlib_abi_tag": "libstdc++_cxx11",
        "uses_upstream_unpatched_core": True,
    }
    fields.update(overrides)
    return PluginAbiInfo(**fields)


def _manifest(plugin_path: Path, digest: str) -> PluginManifestV1:
    return PluginManifestV1(
        plugin_name="ud_osim46_golf",
        exact_path=str(plugin_path),
        sha256=digest,
        expected_abi_major=UD_OSIM_ABI_MAJOR,
        expected_stdlib_abi_tag="libstdc++_cxx11",
    )


def _plugin(tmp_path: Path) -> tuple[Path, str]:
    path = tmp_path / _PLUGIN_NAME
    path.write_bytes(_PLUGIN_BYTES)
    return path, hashlib.sha256(_PLUGIN_BYTES).hexdigest()


def _fake_runtime(monkeypatch: pytest.MonkeyPatch, version: str) -> types.ModuleType:
    """Install a hand-written opensim module so the version gate is reachable."""
    module = types.ModuleType("opensim")
    module.__spec__ = importlib.machinery.ModuleSpec("opensim", loader=None)
    module.GetVersion = lambda: version  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "opensim", module)
    return module


def test_tv00_slice_never_eagerly_imports_opensim() -> None:
    """DBC-16346-PRE-03: neither slice-1 module runs a top-level import opensim."""
    for candidate in (opensim_guard, osim46_plugin_contract):
        assert candidate.__file__ is not None
        tree = ast.parse(Path(candidate.__file__).read_text(encoding="utf-8"))
        names = [
            alias.name if isinstance(node, ast.Import) else str(node.module or "")
            for node in tree.body
            if isinstance(node, ast.Import | ast.ImportFrom)
            for alias in node.names
        ]
        assert [name for name in names if name.split(".")[0] == "opensim"] == []
        assert getattr(candidate, "opensim", None) is None


def test_tv01_fail_closed_on_missing_opensim_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TV-01: a missing runtime fails closed; the guard never returns a stub."""
    monkeypatch.setitem(sys.modules, "opensim", None)
    assert is_opensim_available() is False
    with pytest.raises(OpenSimUnavailableError, match="opensim"):
        require_opensim_46()


def test_tv02_require_opensim_46_admits_only_the_46_series(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TV-02: 4.6.x binds the runtime; a foreign series raises, never degrades."""
    module = _fake_runtime(monkeypatch, "4.6.1")
    assert is_opensim_available() is True
    assert opensim_guard.opensim_version() == "4.6.1"
    assert require_opensim_46() is module
    for version in ("4.5.1", "4.7.0", "5.0"):
        _fake_runtime(monkeypatch, version)
        with pytest.raises(OpenSimVersionError, match=version):
            require_opensim_46()


def test_tv03_admitted_plugin_returns_a_digest_receipt(tmp_path: Path) -> None:
    """TV-03: a byte- and ABI-matching binary is admitted with an auditable receipt."""
    plugin_path, digest = _plugin(tmp_path)
    receipt = verify_zero_fork_plugin_admission(_manifest(plugin_path, digest), _abi())
    assert receipt.admitted is True
    assert receipt.sha256 == digest
    assert receipt.plugin_name == "ud_osim46_golf"
    assert Path(receipt.library_path) == plugin_path


@pytest.mark.parametrize(
    ("overrides", "expected", "pattern"),
    [
        ({"opensim_minor": 5}, OpenSimAbiMismatchError, "4.6"),
        ({"opensim_major": 3}, OpenSimAbiMismatchError, "OpenSim version"),
        ({"sizeof_real": 4}, OpenSimAbiMismatchError, "sizeof_real"),
        ({"abi_major": UD_OSIM_ABI_MAJOR + 1}, OpenSimAbiMismatchError, "ABI major"),
        ({"stdlib_abi_tag": "libc++"}, OpenSimAbiMismatchError, "stdlib"),
        (
            {"uses_upstream_unpatched_core": False},
            OpenSim46PluginIsolationError,
            "patched",
        ),
    ],
)
def test_tv04_abi_gates_fail_closed(
    tmp_path: Path, overrides: dict[str, Any], expected: type[Exception], pattern: str
) -> None:
    """TV-04: every ABI dimension is checked before any type is registered."""
    plugin_path, digest = _plugin(tmp_path)
    with pytest.raises(expected, match=pattern):
        verify_zero_fork_plugin_admission(
            _manifest(plugin_path, digest), _abi(**overrides)
        )


def test_tv05_asset_admission_gate(tmp_path: Path) -> None:
    """DBC-16346-PRE-02: digest, presence, exact-path and format gates fail closed."""
    plugin_path, digest = _plugin(tmp_path)
    wrong = hashlib.sha256(b"other-bytes").hexdigest()
    with pytest.raises(OpenSimAssetAdmissionError, match="sha256 mismatch"):
        verify_zero_fork_plugin_admission(_manifest(plugin_path, wrong), _abi())
    with pytest.raises(OpenSimAssetAdmissionError, match="missing"):
        verify_zero_fork_plugin_admission(
            _manifest(tmp_path / "absent.so", digest), _abi()
        )
    with pytest.raises(OpenSimAssetAdmissionError, match="absolute"):
        _manifest(Path(_PLUGIN_NAME), digest)
    with pytest.raises(OpenSimAssetAdmissionError, match="hex"):
        _manifest(plugin_path, "DEADBEEF")
    with pytest.raises(OpenSimAssetAdmissionError, match="PluginManifestV1"):
        verify_zero_fork_plugin_admission(plugin_path, _abi())  # type: ignore[arg-type]


def test_tv06_admission_never_loads_the_runtime(tmp_path: Path) -> None:
    """DBC-16346-POST-02: neither a rejected nor an admitted plugin imports opensim."""
    plugin_path, digest = _plugin(tmp_path)
    rejected = _manifest(plugin_path, hashlib.sha256(b"tampered").hexdigest())
    imported_before = "opensim" in sys.modules

    with pytest.raises(OpenSimAssetAdmissionError):
        verify_zero_fork_plugin_admission(rejected, _abi())
    assert verify_zero_fork_plugin_admission(
        _manifest(plugin_path, digest), _abi()
    ).admitted
    assert ("opensim" in sys.modules) is imported_before


@pytest.mark.parametrize(
    ("names", "pattern"),
    [
        (("MocoTropterSolver",), "MocoTropterSolver"),
        (("tropter",), "tropter"),
        (("",), "non-empty"),
        ((4,), "non-empty"),
    ],
)
def test_tv07_removed_46_api_guard(names: tuple[Any, ...], pattern: str) -> None:
    """TV-07: symbols OpenSim 4.6 removed are rejected before they are referenced."""
    with pytest.raises(OpenSimRemovedApiError, match=pattern):
        reject_removed_46_apis(names)


def test_tv08_surviving_46_apis_and_error_hierarchy() -> None:
    """TV-08: the 4.6 replacements pass, and breaches stay inside the DbC hierarchy."""
    reject_removed_46_apis(
        ("MocoCasADiSolver", "FunctionBasedPath", "SynergyController")
    )
    reject_removed_46_apis([])
    assert issubclass(OpenSim46PluginIsolationError, OpenSim46ContractError)
    with pytest.raises(ValueError):
        reject_removed_46_apis(["tropter"])


@pytest.mark.parametrize("version", ["4.6", "4.6.0", "4.6-2026-06-22-85aaf64"])
def test_host_accepts_upstream_series_and_dated_builds(
    monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    module = _fake_runtime(monkeypatch, version)
    assert require_opensim_46() is module


@pytest.mark.parametrize(
    "version", ["4.60", "4.61.0", "4.6.1.0", "4.6beta", "4.6.", " "]
)
def test_host_checks_numeric_major_minor_not_a_text_prefix(
    monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    _fake_runtime(monkeypatch, version)
    with pytest.raises(OpenSimVersionError):
        require_opensim_46()


@pytest.mark.parametrize("broken", [None, lambda: None, lambda: 4.6, lambda: True])
def test_unusable_version_api_is_a_typed_failure(
    monkeypatch: pytest.MonkeyPatch, broken: object
) -> None:
    module = _fake_runtime(monkeypatch, "4.6")
    monkeypatch.setattr(module, "GetVersion", broken)
    with pytest.raises(OpenSimVersionError):
        require_opensim_46()


def test_resolution_returns_only_the_host_it_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _fake_runtime(monkeypatch, "4.6")

    def version() -> str:
        _fake_runtime(monkeypatch, "4.7")
        return "4.6"

    monkeypatch.setattr(module, "GetVersion", version)
    assert require_opensim_46() is module


@pytest.mark.parametrize(
    "overrides",
    [
        {"opensim_major": "4"},
        {"opensim_minor": "6"},
        {"sizeof_real": 8.0},
        {"abi_major": True},
        {"abi_major": 1.0},
        {"abi_major": float("nan")},
        {"abi_major": float("inf")},
        {"abi_major": 10**500},
    ],
)
def test_plugin_abi_pins_require_plain_integers(
    tmp_path: Path, overrides: dict[str, Any]
) -> None:
    manifest = _manifest(*_plugin(tmp_path))
    with pytest.raises(OpenSimAbiMismatchError):
        verify_zero_fork_plugin_admission(manifest, _abi(**overrides))


@pytest.mark.parametrize("major", [True, 1.0, 2])
def test_agreement_between_plugin_and_manifest_cannot_change_the_abi(
    tmp_path: Path, major: Any
) -> None:
    with pytest.raises(OpenSimAbiMismatchError, match="ABI major"):
        manifest = replace(_manifest(*_plugin(tmp_path)), expected_abi_major=major)
        verify_zero_fork_plugin_admission(manifest, _abi(abi_major=major))


@pytest.mark.parametrize("tag", ["", "  ", None])
def test_shared_missing_stdlib_tag_cannot_qualify(tmp_path: Path, tag: Any) -> None:
    with pytest.raises(OpenSimAbiMismatchError, match="stdlib"):
        manifest = replace(_manifest(*_plugin(tmp_path)), expected_stdlib_abi_tag=tag)
        verify_zero_fork_plugin_admission(manifest, _abi(stdlib_abi_tag=tag))


@pytest.mark.parametrize("flag", [1, "false", "true", [True]])
def test_unpatched_core_needs_an_explicit_boolean(tmp_path: Path, flag: object) -> None:
    with pytest.raises(OpenSim46PluginIsolationError):
        verify_zero_fork_plugin_admission(
            _manifest(*_plugin(tmp_path)), _abi(uses_upstream_unpatched_core=flag)
        )


def test_invalid_abi_data_cannot_break_diagnostics(tmp_path: Path) -> None:
    manifest = _manifest(*_plugin(tmp_path))
    deep: list[Any] = []
    for _ in range(sys.getrecursionlimit() + 1):
        deep = [deep]
    cycle: list[Any] = []
    cycle.append(cycle)
    for bad in (deep, cycle, 10**10000):
        with pytest.raises(OpenSimAbiMismatchError, match="ABI major"):
            verify_zero_fork_plugin_admission(manifest, _abi(abi_major=bad))
