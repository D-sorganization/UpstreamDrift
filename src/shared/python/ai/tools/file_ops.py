"""File system operations for AI agents (read-only, confined to project roots).

The tools resolve every path, symlinks included, and refuse anything outside
the allowed roots. Without that a model, or text injected into its context,
could read any file the process can (#6524, UpstreamDrift finding F-UD-007).
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

from src.shared.python.ai.tool_registry import ToolCategory, ToolRegistry

#: Environment variable listing the allowed roots, separated by ``os.pathsep``.
FILE_TOOLS_ROOT_ENV = "SIDEKICK_FILE_TOOLS_ROOT"

_ACCESS_DENIED = "Error: Access denied: path is outside the allowed project root."


def _configured_roots(allowed_roots: Iterable[str | Path] | None) -> list[Path]:
    """Resolve the allowed roots: explicit, else environment, else the cwd."""
    if allowed_roots is None:
        raw = os.environ.get(FILE_TOOLS_ROOT_ENV, "")
        allowed_roots = [part for part in raw.split(os.pathsep) if part.strip()]
    roots = [Path(root).expanduser().resolve() for root in allowed_roots]
    return roots or [Path.cwd().resolve()]


def _confined(raw_path: str, roots: list[Path]) -> Path | None:
    """Return the resolved path when it lies inside a root, else ``None``.

    Relative paths are taken from the first root. Resolution follows
    symlinks, so a link inside a root that points outside it is refused.
    """
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = roots[0] / candidate
    try:
        resolved = candidate.resolve()
    except (OSError, RuntimeError):
        return None
    if any(resolved == root or root in resolved.parents for root in roots):
        return resolved
    return None


def _read_text(path: Path) -> str:
    if not path.exists():
        return f"Error: File not found: {path}"
    if not path.is_file():
        return f"Error: Not a file: {path}"
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return "Error: File appears to be binary."
    except OSError as e:
        return f"Error reading file: {e}"


def _list_entries(path: Path) -> str:
    if not path.exists():
        return f"Error: Path not found: {path}"
    if not path.is_dir():
        return f"Error: Not a directory: {path}"
    try:
        items = [
            f"{'<DIR>' if item.is_dir() else '<FILE>':6} {item.name}"
            for item in path.iterdir()
        ]
    except OSError as e:
        return f"Error listing directory: {e}"
    return "\n".join(sorted(items))


def register_file_tools(
    registry: ToolRegistry,
    allowed_roots: Iterable[str | Path] | None = None,
) -> None:
    """Register the read-only file tools, confined to ``allowed_roots``.

    Args:
        registry: Registry to add ``read_file`` and ``list_directory`` to.
        allowed_roots: Directories the tools may read. Defaults to the
            ``SIDEKICK_FILE_TOOLS_ROOT`` environment variable, and to the
            working directory at registration time when that is unset.
    """
    roots = _configured_roots(allowed_roots)

    @registry.register(
        name="read_file",
        description="Read the contents of a text file inside the project.",
        category=ToolCategory.CONFIGURATION,
        expertise_level=1,
    )
    def read_file(file_path: str) -> str:
        """Read a file from disk.

        Args:
            file_path: Path to the file, absolute or relative to the project root.
        """
        path = _confined(file_path, roots)
        return _ACCESS_DENIED if path is None else _read_text(path)

    @registry.register(
        name="list_directory",
        description="List files and directories in a path inside the project.",
        category=ToolCategory.CONFIGURATION,
        expertise_level=1,
    )
    def list_directory(directory_path: str = ".") -> str:
        """List contents of a directory.

        Args:
            directory_path: Directory to list, absolute or relative to the project root.
        """
        path = _confined(directory_path, roots)
        return _ACCESS_DENIED if path is None else _list_entries(path)
