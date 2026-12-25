"""#6524: the assistant's file tools read only inside the allowed roots."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.shared.python.ai.tool_registry import ToolRegistry
from src.shared.python.ai.tools.file_ops import FILE_TOOLS_ROOT_ENV, register_file_tools

pytestmark = pytest.mark.unit

DENIED = "Error: Access denied"


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    (root / "sub").mkdir(parents=True)
    (root / "notes.txt").write_text("inside", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("outside", encoding="utf-8")
    return root


def _call(registry: ToolRegistry, name: str, **arguments: str) -> str:
    return str(registry.execute(name, arguments=arguments).result)


@pytest.fixture
def registry(workspace: Path) -> ToolRegistry:
    tools = ToolRegistry()
    register_file_tools(tools, allowed_roots=[workspace])
    return tools


def test_reads_a_file_inside_the_root(registry: ToolRegistry, workspace: Path) -> None:
    assert _call(registry, "read_file", file_path=str(workspace / "notes.txt")) == (
        "inside"
    )


def test_refuses_an_absolute_path_outside_the_root(
    registry: ToolRegistry, workspace: Path
) -> None:
    outside = workspace.parent / "secret.txt"

    result = _call(registry, "read_file", file_path=str(outside))

    assert result.startswith(DENIED)
    assert result != "outside"


def test_refuses_dot_dot_traversal(registry: ToolRegistry, workspace: Path) -> None:
    sneaky = workspace / "sub" / ".." / ".." / "secret.txt"

    assert _call(registry, "read_file", file_path=str(sneaky)).startswith(DENIED)


def test_refuses_a_symlink_that_escapes_the_root(
    registry: ToolRegistry, workspace: Path
) -> None:
    link = workspace / "link.txt"
    try:
        os.symlink(workspace.parent / "secret.txt", link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available on this platform")

    assert _call(registry, "read_file", file_path=str(link)).startswith(DENIED)


def test_list_directory_is_confined_too(
    registry: ToolRegistry, workspace: Path
) -> None:
    assert "notes.txt" in _call(
        registry, "list_directory", directory_path=str(workspace)
    )
    assert _call(
        registry, "list_directory", directory_path=str(workspace.parent)
    ).startswith(DENIED)


def test_relative_paths_resolve_against_the_first_root(
    registry: ToolRegistry, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(workspace.parent)

    assert _call(registry, "read_file", file_path="notes.txt") == "inside"
    assert _call(registry, "read_file", file_path="../secret.txt").startswith(DENIED)


def test_roots_come_from_the_environment_when_not_given(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(FILE_TOOLS_ROOT_ENV, str(workspace))
    tools = ToolRegistry()
    register_file_tools(tools)

    assert _call(tools, "read_file", file_path=str(workspace / "notes.txt")) == (
        "inside"
    )
    assert _call(
        tools, "read_file", file_path=str(workspace.parent / "secret.txt")
    ).startswith(DENIED)


def test_default_root_is_the_working_directory(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(FILE_TOOLS_ROOT_ENV, raising=False)
    monkeypatch.chdir(workspace)
    tools = ToolRegistry()
    register_file_tools(tools)

    assert _call(tools, "read_file", file_path="notes.txt") == "inside"
    assert _call(
        tools, "read_file", file_path=str(workspace.parent / "secret.txt")
    ).startswith(DENIED)
