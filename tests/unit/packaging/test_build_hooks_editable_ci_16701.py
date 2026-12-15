"""TDD contract tests for the editable/CI Tools gate in build_hooks.py (#16701).

The weekly Heavy Integration Tests lane ran ``pip install -e .`` in a
single-repo CI checkout where ``vendor/ud-tools`` was never materialised while
GitHub Actions forces ``CI=true``. The hook treated every CI build like a
distributable one and raised ``Pinned Tools package roots are required`` before
any pytest step ran. An editable PEP 660 install never bundles the
force-include payloads, so only distributable builds (``wheel``/``sdist``/
``standard``) or an explicit ``UPSTREAM_DRIFT_REQUIRE_TOOLS`` opt-in may fail
closed; plain editable installs must warn and skip.

Closes #16701
"""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest


class _StubHookInterface:
    """Minimal stand-in for Hatchling's BuildHookInterface (host may lack it)."""

    def __init__(self, root: str, config: dict, **kwargs: Any) -> None:
        self.root = root
        self.config = config


sys.modules.setdefault("hatchling", MagicMock())
sys.modules.setdefault("hatchling.builders", MagicMock())
sys.modules.setdefault("hatchling.builders.hooks", MagicMock())
sys.modules.setdefault("hatchling.builders.hooks.plugin", MagicMock())
_interface_module = sys.modules.setdefault(
    "hatchling.builders.hooks.plugin.interface", MagicMock()
)
_interface_module.BuildHookInterface = _StubHookInterface  # type: ignore[attr-defined]

import build_hooks  # noqa: E402

pytestmark = pytest.mark.unit

_PINNED_TOOLS_SHA = "a" * 40
_TOOLS_GATE_MESSAGE = "Pinned Tools package roots are required"


@pytest.fixture(autouse=True)
def _neutral_build_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate the gate under test from ambient CI/UI-build environment flags."""
    for name in ("CI", "SKIP_UI_BUILD", "UPSTREAM_DRIFT_REQUIRE_TOOLS"):
        monkeypatch.delenv(name, raising=False)


def _write_file(path: Path, content: str = "canonical") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _hook_for_checkout_without_tools(tmp_path: Path) -> Any:
    """Return a hook rooted at a checkout lacking vendor/ud-tools (#16701 shape)."""
    root = tmp_path / "checkout"
    _write_file(root / "src" / "bunkershot3d" / "__init__.py")
    return build_hooks.UIBuildHook(str(root), {})


def _matching_tools_git_results() -> list[subprocess.CompletedProcess[str]]:
    """Git probe results for a clean Tools checkout at the superproject pin."""
    status_args = [
        "git",
        "-C",
        "vendor/ud-tools",
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
    ]
    return [
        subprocess.CompletedProcess(
            ["git", "ls-tree", "HEAD", "--", "vendor/ud-tools"],
            0,
            stdout=f"160000 commit {_PINNED_TOOLS_SHA}\tvendor/ud-tools\n",
            stderr="",
        ),
        subprocess.CompletedProcess(
            ["git", "-C", "vendor/ud-tools", "rev-parse", "HEAD"],
            0,
            stdout=f"{_PINNED_TOOLS_SHA}\n",
            stderr="",
        ),
        subprocess.CompletedProcess(status_args, 0, stdout="", stderr=""),
    ]


def _write_minimal_tools_checkout(root: Path) -> Path:
    """Materialise every required Tools package root plus the ownership manifest."""
    tools_src = root / "vendor" / "ud-tools" / "src"
    for package_root in (
        "shared/python/sidekick",
        "shared/python/chat",
        "sidekick",
        "chat",
        "python/src/utils",
    ):
        (tools_src / package_root).mkdir(parents=True, exist_ok=True)
    _write_file(tools_src / "contracts.py")
    _write_file(tools_src / "sidekick" / "__init__.py")
    manifest = root / "scripts" / "config" / "shared_python_ownership_exceptions.yaml"
    _write_file(
        manifest,
        "schema_version: 1\n"
        "paths:\n"
        "  sidekick/fixture_extension.py:\n"
        "    owner: UpstreamDrift\n",
    )
    return tools_src


def test_editable_install_in_ci_skips_missing_tools_with_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """RED on main: CI=true + version="editable" raised instead of skipping.

    The heavy lane is the exact reproducer: single-repo checkout, CI=true,
    ``pip install -e .``. The editable wheel carries no force-include payload,
    so the build must warn, leave ``force_include`` untouched, and continue.
    """
    monkeypatch.setenv("CI", "true")
    hook = _hook_for_checkout_without_tools(tmp_path)
    build_data: dict[str, Any] = {"force_include": {}}

    with caplog.at_level(logging.WARNING, logger="build_hooks"):
        hook.initialize(version="editable", build_data=build_data)

    # The Upstream-owned bunkershot3d registration still runs; no Tools payload
    # may enter the map while the pin is absent.
    assert sorted(build_data["force_include"].values()) == ["bunkershot3d/__init__.py"]
    assert any(
        "skipping editable force-includes" in record.getMessage()
        for record in caplog.records
    ), caplog.text


@pytest.mark.parametrize("build_version", ["wheel", "sdist", "standard", "1.0.0"])
@pytest.mark.parametrize("ci_value", ["", "false", "true"])
def test_non_editable_builds_always_fail_closed_when_tools_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    build_version: str,
    ci_value: str,
) -> None:
    """DBC-PKG-16701-01: distributable builds fail closed regardless of CI."""
    if ci_value:
        monkeypatch.setenv("CI", ci_value)
    # UI-bundle enforcement is an orthogonal contract; skip it so the build
    # reaches the Tools gate (it would otherwise die on the missing bundle).
    monkeypatch.setenv("SKIP_UI_BUILD", "1")
    hook = _hook_for_checkout_without_tools(tmp_path)

    with pytest.raises(RuntimeError, match=_TOOLS_GATE_MESSAGE):
        hook.initialize(version=build_version, build_data={"force_include": {}})


def test_editable_install_with_explicit_require_tools_flag_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DBC-PKG-16701-02 opt-in: UPSTREAM_DRIFT_REQUIRE_TOOLS keeps editable strict."""
    monkeypatch.setenv("CI", "true")
    monkeypatch.setenv("UPSTREAM_DRIFT_REQUIRE_TOOLS", "1")
    hook = _hook_for_checkout_without_tools(tmp_path)

    with pytest.raises(RuntimeError, match=_TOOLS_GATE_MESSAGE):
        hook.initialize(version="editable", build_data={"force_include": {}})


def test_editable_install_with_tools_present_still_force_includes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DBC-PKG-16701-03: a materialised pin must keep registering Tools payloads."""
    monkeypatch.setenv("CI", "true")
    root = tmp_path / "checkout"
    _write_file(root / "src" / "bunkershot3d" / "__init__.py")
    tools_src = _write_minimal_tools_checkout(root)
    hook = build_hooks.UIBuildHook(str(root), {})
    build_data: dict[str, Any] = {"force_include": {}}

    with patch(
        "build_hooks.subprocess.run",
        side_effect=_matching_tools_git_results(),
    ):
        hook.initialize(version="editable", build_data=build_data)

    registered = build_data["force_include"]
    assert registered[str(tools_src / "contracts.py")] == "contracts.py"
    assert registered[str(tools_src / "sidekick" / "__init__.py")] == (
        "sidekick/__init__.py"
    )


def test_editable_skip_names_every_missing_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The warning must list every absent root so a broken fetch stays visible."""
    monkeypatch.setenv("CI", "true")
    hook = _hook_for_checkout_without_tools(tmp_path)

    with caplog.at_level(logging.WARNING, logger="build_hooks"):
        hook.initialize(version="editable", build_data={"force_include": {}})

    warning = next(
        record.getMessage()
        for record in caplog.records
        if "skipping editable force-includes" in record.getMessage()
    )
    for name in ("shared", "sidekick", "chat", "python/src/utils", "contracts.py"):
        assert name in warning
