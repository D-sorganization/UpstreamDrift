"""Failing-first TDD & DbC tests for pyproject.toml force-include guard (#17965)."""

from __future__ import annotations

import ast
import inspect
import os
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.packaging import force_include_guard as guard
from src.shared.python.packaging.force_include_guard import (
    ConfigCycleError,
    DuplicateDestinationError,
    MissingForceIncludeError,
    PackagingManifestError,
    PathTraversalError,
    run_hatchling_metadata_smoke,
    validate_config_tree,
    validate_pyproject_dict,
    validate_pyproject_packaging,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _write_pyproject(root: Path, body: str) -> Path:
    path = root / "pyproject.toml"
    path.write_text(body, encoding="utf-8")
    return path


def test_live_pyproject_force_include_sources_exist_and_preserve_schema() -> None:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    report = validate_pyproject_packaging(pyproject_path, REPO_ROOT)
    assert report.pyproject_path == pyproject_path.resolve()
    for entry in report.entries:
        assert entry.resolved_path.is_file()
        assert entry.resolved_path.is_relative_to(REPO_ROOT.resolve())
    schema_rel = "schemas/swing-report-manifest-v1.json"
    if (REPO_ROOT / schema_rel).is_file():
        assert any(e.source_relpath == schema_rel for e in report.entries)


def test_forged_report_does_not_pass_revalidation(tmp_path: Path) -> None:
    # Verifier recomputes from disk: a dangling entry cannot hide behind a
    # hand-built/fake report -- validate_* must re-read the real files.
    (tmp_path / "schemas").mkdir()
    (tmp_path / "schemas" / "a.json").write_text("{}\n", encoding="utf-8")
    pyproject = _write_pyproject(
        tmp_path,
        "[tool.hatch.build.targets.wheel.force-include]\n"
        '"schemas/a.json" = "pkg/a.json"\n'
        '"schemas/gone.json" = "pkg/gone.json"\n',
    )
    with pytest.raises(MissingForceIncludeError):
        validate_pyproject_packaging(pyproject, tmp_path)


def test_dangling_force_include_entry_fails_closed(tmp_path: Path) -> None:
    pyproject = _write_pyproject(
        tmp_path,
        "[tool.hatch.build.targets.wheel.force-include]\n"
        '"schemas/missing-manifest-v1.json" = "pkg/schemas/missing-manifest-v1.json"\n',
    )
    with pytest.raises(MissingForceIncludeError):
        validate_pyproject_packaging(pyproject, tmp_path)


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
def test_path_traversal_and_bad_separators_refused(
    tmp_path: Path, bad_source: str
) -> None:
    payload: dict[str, Any] = {
        "tool": {
            "hatch": {
                "build": {
                    "targets": {
                        "wheel": {"force-include": {bad_source: "pkg/manifest.json"}}
                    }
                }
            }
        }
    }
    with pytest.raises(PathTraversalError):
        validate_pyproject_dict(payload, tmp_path)


def test_symlink_escape_outside_repo_root_refused(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "schemas").mkdir(parents=True)
    outside = tmp_path / "secret.json"
    outside.write_text('{"secret": true}\n', encoding="utf-8")
    link = repo / "schemas" / "escape.json"
    try:
        os.symlink(outside, link)
    except OSError as exc:
        pytest.skip(f"Symlinks unavailable on host OS: {exc}")

    pyproject = _write_pyproject(
        repo,
        "[tool.hatch.build.targets.wheel.force-include]\n"
        '"schemas/escape.json" = "pkg/escape.json"\n',
    )
    with pytest.raises(PathTraversalError):
        validate_pyproject_packaging(pyproject, repo)


def test_duplicate_force_include_destination_refused(tmp_path: Path) -> None:
    (tmp_path / "schemas").mkdir()
    (tmp_path / "schemas" / "a.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "schemas" / "b.json").write_text("{}\n", encoding="utf-8")
    pyproject = _write_pyproject(
        tmp_path,
        "[tool.hatch.build.targets.wheel.force-include]\n"
        '"schemas/a.json" = "pkg/shared.json"\n'
        '"schemas/b.json" = "./pkg/shared.json"\n',
    )
    with pytest.raises(DuplicateDestinationError):
        validate_pyproject_packaging(pyproject, tmp_path)


def test_bool_empty_string_and_cyclic_dict_rejected(tmp_path: Path) -> None:
    with pytest.raises(PackagingManifestError):
        validate_config_tree({}, max_depth=True)  # type: ignore[arg-type]

    for bad_map in (
        {"": "pkg/a.json"},
        {"   ": "pkg/a.json"},
        {"schemas/a.json": ""},
        {"schemas/a.json": True},
        {"schemas/a.json": 42},
    ):
        cfg = {
            "tool": {
                "hatch": {"build": {"targets": {"wheel": {"force-include": bad_map}}}}
            }
        }
        with pytest.raises(PackagingManifestError):
            validate_pyproject_dict(cfg, tmp_path)

    cyclic: dict[str, Any] = {}
    cyclic["self"] = cyclic
    with pytest.raises(ConfigCycleError):
        validate_config_tree(cyclic)

    deep: dict[str, Any] = {}
    cursor = deep
    for _ in range(24):
        nxt: dict[str, Any] = {}
        cursor["nested"] = nxt
        cursor = nxt
    with pytest.raises(ConfigCycleError):
        validate_config_tree(deep)


def test_nan_and_inf_rejected(tmp_path: Path) -> None:
    with pytest.raises(PackagingManifestError):
        validate_config_tree({"x": float("nan")})
    with pytest.raises(PackagingManifestError):
        validate_config_tree({"x": float("inf")})


def test_hatchling_metadata_smoke_and_ast_hygiene() -> None:
    packaged = run_hatchling_metadata_smoke(REPO_ROOT)
    assert isinstance(packaged, tuple)
    tree = ast.parse(inspect.getsource(guard))
    for node in ast.walk(tree):
        assert not isinstance(node, ast.Assert), "Bare assert forbidden in src/"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "print", "print() forbidden in src/"
