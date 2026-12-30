"""Failing-first TDD & DbC tests for pyproject.toml force-include guard (#17965)."""

from __future__ import annotations

import ast
from collections import UserDict
import inspect
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from src.shared.python.packaging import force_include_guard as guard

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]


def _wheel_config(entries: object) -> dict[str, Any]:
    targets = {"wheel": {"force-include": entries}}
    return {"tool": {"hatch": {"build": {"targets": targets}}}}


def _package_data(patterns: object) -> dict[str, Any]:
    return {"tool": {"setuptools": {"package-data": {"pkg": patterns}}}}


def _repo(tmp_path: Path, *names: str) -> Path:
    for name in names:
        (tmp_path / "repo" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "repo" / name).write_text("{}\n", encoding="utf-8")
    return tmp_path / "repo"


def _write_pyproject(root: Path, body: str) -> Path:
    path = root / "pyproject.toml"
    path.write_text(body, encoding="utf-8")
    return path


def test_live_pyproject_force_include_sources_exist_and_preserve_schema() -> None:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    report = guard.validate_pyproject_packaging(pyproject_path, REPO_ROOT)
    assert report.pyproject_path == pyproject_path.resolve()
    for entry in report.entries:
        assert entry.resolved_path.is_file()
        assert entry.resolved_path.is_relative_to(REPO_ROOT.resolve())
    if (REPO_ROOT / "schemas/swing-report-manifest-v1.json").is_file():
        assert any(
            e.source_relpath == "schemas/swing-report-manifest-v1.json"
            for e in report.entries
        )


def test_dangling_force_include_entry_fails_closed(tmp_path: Path) -> None:
    forged = _write_pyproject(
        _repo(tmp_path, "schemas/a.json"),
        "[tool.hatch.build.targets.wheel.force-include]\n"
        '"schemas/a.json" = "pkg/a.json"\n'
        '"schemas/gone.json" = "pkg/gone.json"\n',
    )
    with pytest.raises(guard.MissingForceIncludeError, match="gone.json"):
        guard.validate_pyproject_packaging(forged, forged.parent)


@pytest.mark.parametrize(
    "bad_source",
    [
        "../outside.json",
        "schemas\\swing-report-manifest-v1.json",
        "/etc/passwd",
        "C:/schemas/manifest.json",
        "schemas/bad\x00name.json",
    ],
)
def test_invalid_source_refused(tmp_path: Path, bad_source: str) -> None:
    config = _wheel_config({bad_source: "pkg/manifest.json"})
    with pytest.raises(guard.PathTraversalError):
        guard.validate_pyproject_dict(config, tmp_path)


@pytest.mark.parametrize("linked", ["file", "parent"])
@pytest.mark.parametrize(
    "config",
    [
        _wheel_config({"pkg/ext/a.json": "pkg/a.json"}),
        _package_data(["pkg/ext/*.json"]),
        _package_data(["pkg/ext/a.json"]),
    ],
)
def test_symlinked_source_refused(
    tmp_path: Path, linked: str, config: dict[str, Any]
) -> None:
    repo = _repo(tmp_path, "pkg/__init__.py")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "a.json").write_text("{}\n", encoding="utf-8")
    try:
        if linked == "parent":
            os.symlink(outside, repo / "pkg/ext", target_is_directory=True)
        else:
            (repo / "pkg/ext").mkdir()
            os.symlink(outside / "a.json", repo / "pkg/ext/a.json")
    except OSError as exc:
        pytest.skip(f"Symlinks unavailable on host OS: {exc}")
    with pytest.raises(guard.PathTraversalError):
        guard.validate_pyproject_dict(config, repo)


def test_symlinked_ancestor_check_needs_no_os_support(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path, "pkg/ext/a.json")
    monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "ext")
    for config in (
        _wheel_config({"pkg/ext/a.json": "pkg/a.json"}),
        _package_data(["pkg/ext/*.json"]),
    ):
        with pytest.raises(guard.PathTraversalError, match="symlink"):
            guard.validate_pyproject_dict(config, repo)


@pytest.mark.parametrize("other", ["./pkg/shared.json", "PKG/Shared.json"])
def test_colliding_destination_refused(tmp_path: Path, other: str) -> None:
    repo = _repo(tmp_path, "a.json", "b.json")
    config = _wheel_config({"a.json": "pkg/shared.json", "b.json": other})
    with pytest.raises(guard.DuplicateDestinationError, match="shared.json"):
        guard.validate_pyproject_dict(config, repo)


@pytest.mark.parametrize(
    "bad", ["CON", "s/NUL.json", "s/a.json.", "s /a.json", "s/a?.json", "s/a\x01.json"]
)
def test_unportable_path_refused(tmp_path: Path, bad: str) -> None:
    repo = _repo(tmp_path, "ok.json")
    for entries in ({bad: "pkg/ok.json"}, {"ok.json": bad}):
        with pytest.raises(guard.PackagingManifestError, match="portable"):
            guard.validate_pyproject_dict(_wheel_config(entries), repo)


@pytest.mark.parametrize("patterns", ["*.json", True, [True], ["pkg/**.json/["], {}])
def test_malformed_package_data_refused(tmp_path: Path, patterns: object) -> None:
    repo = _repo(tmp_path, "pkg/a.json")
    with pytest.raises(guard.PackagingManifestError):
        guard.validate_pyproject_dict(_package_data(patterns), repo)


def test_dict_audit_reads_only_its_payload(tmp_path: Path) -> None:
    repo = _repo(tmp_path, "a.json", "pkg/b.json")
    _write_pyproject(repo, "[[[ broken toml")
    config = _wheel_config({"a.json": "pkg/a.json"}) | {"project": {"name": "x"}}
    with patch.object(guard, "_smoke_keys", side_effect=AssertionError):
        report = guard.validate_pyproject_dict(config, repo)
        globbed = guard.validate_pyproject_dict(_package_data(["pkg/*.json"]), repo)
    assert [e.source_relpath for e in report.entries] == ["a.json"]
    assert [e.source_relpath for e in globbed.entries] == ["pkg/b.json"]
    assert guard.validate_pyproject_dict(_wheel_config({}), repo).entries == ()
    for broken in ({"tool": "bad"}, {"tool": {"hatch": {"build": []}}}):
        with pytest.raises(guard.PackagingManifestError):
            guard.validate_pyproject_dict(broken, repo)


def test_bool_empty_string_and_cyclic_dict_rejected(tmp_path: Path) -> None:
    with pytest.raises(guard.PackagingManifestError):
        guard.validate_config_tree({}, max_depth=True)  # type: ignore[arg-type]
    for bad_float in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(guard.PackagingManifestError):
            guard.validate_config_tree({"x": bad_float})

    for bad_map in (
        {"": "pkg/a.json"},
        {"   ": "pkg/a.json"},
        {"schemas/a.json": ""},
        {"schemas/a.json": True},
        {"schemas/a.json": 42},
    ):
        cfg = _wheel_config(bad_map)
        with pytest.raises(guard.PackagingManifestError):
            guard.validate_pyproject_dict(cfg, tmp_path)

    for cyclic in ({}, UserDict()):
        cyclic["self"] = cyclic
        with pytest.raises(guard.ConfigCycleError):
            guard.validate_config_tree(cyclic)

    deep: dict[str, Any] = {}
    cursor = deep
    for _ in range(24):
        nxt: dict[str, Any] = {}
        cursor["nested"] = nxt
        cursor = nxt
    with pytest.raises(guard.ConfigCycleError):
        guard.validate_config_tree(deep)


def test_hatchling_metadata_smoke_and_ast_hygiene() -> None:
    nodes = list(ast.walk(ast.parse(inspect.getsource(guard))))
    assert not any(isinstance(n, ast.Assert) for n in nodes)
    assert not any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "print"
        for n in nodes
    )
    # test_build_hooks installs fake Hatchling modules during collection.
    with patch.dict(sys.modules):
        for name in tuple(sys.modules):
            if name == "hatchling" or name.startswith("hatchling."):
                del sys.modules[name]
        pytest.importorskip("hatchling")
        packaged = guard.run_hatchling_metadata_smoke(REPO_ROOT)
    assert isinstance(packaged, tuple)
