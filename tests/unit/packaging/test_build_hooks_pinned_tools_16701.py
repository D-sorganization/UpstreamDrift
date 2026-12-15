"""TDD & DbC contract for the pinned Tools roots (#16701).

The weekly Heavy Integration lane died at ``build_hooks.py`` on
``RuntimeError: Pinned Tools package roots are required for release/CI
builds`` because a CI checkout has no ``vendor/ud-tools``.  The workflow
materialisation landed with #16703; this module pins the build-hook side:
deterministic POSIX missing-root diagnostics with submodule remediation,
python -O-safe preconditions, and POSIX wheel destinations.
"""

from __future__ import annotations

import os
from pathlib import Path, PureWindowsPath
import sys
from unittest.mock import MagicMock

import pytest

# Hatchling is a build-time dependency only; stub it exactly like
# tests/unit/test_build_hooks.py so this module imports the hook directly.
for _module_name in (
    "hatchling",
    "hatchling.builders",
    "hatchling.builders.hooks",
    "hatchling.builders.hooks.plugin",
):
    sys.modules.setdefault(_module_name, MagicMock())


class _DummyHookInterface:
    def __init__(self, root, config, *args, **kwargs):
        self.root = root
        self.config = config


sys.modules["hatchling.builders.hooks.plugin.interface"] = MagicMock()
sys.modules[
    "hatchling.builders.hooks.plugin.interface"
].BuildHookInterface = _DummyHookInterface

import build_hooks  # noqa: E402

pytestmark = pytest.mark.unit

_OWNERSHIP_MANIFEST = (
    "schema_version: 1\n"
    "paths:\n"
    "  sidekick/fixture_extension.py:\n"
    "    owner: UpstreamDrift\n"
    "    rationale: test fixture\n"
    "    tracking_issue: 1\n"
    '    review_date: "2099-01-01"\n'
)


@pytest.fixture(autouse=True)
def _isolate_build_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strip CI/build flags so hook decisions never depend on the host."""
    for key in list(os.environ):
        if key in {"CI", "SKIP_UI_BUILD"} or key.startswith(("GITHUB_", "UD_")):
            monkeypatch.delenv(key, raising=False)


def _make_hook(repo_root: Path) -> build_hooks.UIBuildHook:
    return build_hooks.UIBuildHook(str(repo_root), {})


def _scaffold_minimal_checkout(repo_root: Path) -> None:
    """Create the non-Tools inputs ``initialize`` touches before the guard."""
    (repo_root / "src" / "bunkershot3d").mkdir(parents=True, exist_ok=True)
    manifest = (
        repo_root / "scripts" / "config" / "shared_python_ownership_exceptions.yaml"
    )
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(_OWNERSHIP_MANIFEST, encoding="utf-8")


def _populate_pinned_tools(repo_root: Path) -> Path:
    canonical_src = repo_root / "vendor" / "ud-tools" / "src"
    for relative_dir in build_hooks._TOOLS_DIRECTORY_DESTINATIONS:
        target = canonical_src / relative_dir
        target.mkdir(parents=True, exist_ok=True)
        (target / "__init__.py").write_text("# pinned\n", encoding="utf-8")
    for relative_file in build_hooks._TOOLS_FILE_DESTINATIONS:
        target = canonical_src / relative_file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("# pinned file\n", encoding="utf-8")
    return canonical_src


def test_missing_pinned_tools_root_in_ci_raises_actionable_runtime_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing roots in CI name every absent entry, sorted, plus remediation."""
    (tmp_path / "vendor" / "ud-tools").mkdir(parents=True)
    _scaffold_minimal_checkout(tmp_path)
    monkeypatch.setenv("CI", "true")
    hook = _make_hook(tmp_path)

    with pytest.raises(RuntimeError) as exc_info:
        hook.initialize("editable", {})

    message = str(exc_info.value)
    assert (
        "Pinned Tools package roots are required for release/CI builds; missing:"
        in message
    )
    assert "git submodule update --init --recursive vendor/ud-tools" in message
    assert "\\" not in message
    expected = sorted(
        [
            *build_hooks._TOOLS_DIRECTORY_DESTINATIONS,
            *build_hooks._TOOLS_FILE_DESTINATIONS,
        ]
    )
    assert f"missing: {', '.join(expected)}" in message


def test_missing_pinned_tools_root_editable_local_warns_and_skips(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A local editable install stays tolerant but still logs the remediation."""
    (tmp_path / "vendor" / "ud-tools").mkdir(parents=True)
    (tmp_path / "ui" / "dist").mkdir(parents=True)
    _scaffold_minimal_checkout(tmp_path)
    hook = _make_hook(tmp_path)
    build_data: dict[str, object] = {}

    with caplog.at_level("WARNING", logger="build_hooks"):
        hook.initialize("editable", build_data)

    assert build_data.get("force_include", {}) == {}
    assert "git submodule update --init --recursive vendor/ud-tools" in caplog.text


def test_populated_pinned_tools_root_succeeds_and_emits_posix_force_include(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Populated roots pass in CI and every destination is POSIX-relative."""
    _populate_pinned_tools(tmp_path)
    (tmp_path / "ui" / "dist").mkdir(parents=True)
    _scaffold_minimal_checkout(tmp_path)
    monkeypatch.setenv("CI", "1")
    hook = _make_hook(tmp_path)
    monkeypatch.setattr(hook, "_validate_pinned_tools_checkout", lambda version: True)
    build_data: dict[str, object] = {}

    hook.initialize("3.0.0", build_data)

    force_include = build_data["force_include"]
    assert isinstance(force_include, dict)
    assert force_include
    for source_path, destination in force_include.items():
        assert isinstance(destination, str)
        assert "\\" not in destination
        assert not destination.startswith("/")
        assert ".." not in destination.split("/")
        assert Path(source_path).exists()


def test_windows_style_path_normalization_invariant() -> None:
    """Windows separators normalize to POSIX even when os.sep is not '\\\\'."""
    normalize = build_hooks._normalize_wheel_relpath
    windows_relative = str(PureWindowsPath("shared\\python\\contracts.py"))

    assert normalize(windows_relative) == "shared/python/contracts.py"
    assert normalize("shared/python/contracts.py") == "shared/python/contracts.py"
    assert normalize("shared//python/./contracts.py") == "shared/python/contracts.py"


@pytest.mark.parametrize(
    "unsafe",
    [r"/absolute/path", r"C:\absolute\path", r"shared/../escape.py", "   "],
    ids=["posix-absolute", "windows-drive", "parent-segment", "blank"],
)
def test_normalize_wheel_relpath_rejects_non_portable_destinations(
    unsafe: str,
) -> None:
    with pytest.raises(ValueError):
        build_hooks._normalize_wheel_relpath(unsafe)


def test_dbc_preconditions_reject_invalid_version_or_build_data(
    tmp_path: Path,
) -> None:
    """Explicit guards survive python -O; bare asserts would not."""
    _populate_pinned_tools(tmp_path)
    hook = _make_hook(tmp_path)

    with pytest.raises(ValueError, match="non-empty version"):
        hook.initialize("   ", {})
    with pytest.raises(ValueError, match="non-empty version"):
        hook.initialize("", {})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="mutable dict"):
        hook.initialize("3.0.0", None)  # type: ignore[arg-type]

    missing_root = _make_hook(tmp_path / "does-not-exist")
    with pytest.raises(FileNotFoundError, match="Project root does not exist"):
        missing_root.initialize("3.0.0", {})
