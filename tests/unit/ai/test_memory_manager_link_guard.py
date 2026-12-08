"""Regression coverage for the RM#3193 Phase 0 memory-path link guard.

The guard has to hold on every platform. Windows ships no ``os.O_NOFOLLOW`` and
``Path.is_symlink`` reports a directory junction as a plain folder, so a link
rejection built on either of those protects nothing there.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from src.shared.python import ai as ai_package
from src.shared.python.ai.memory_manager import (
    MemoryManager,
    MemoryPathError,
)

pytestmark = pytest.mark.unit

MEMORY_FILE_NAME = "user_memory.json"


def _plant_directory_link(store: Path, name: str, target: Path) -> None:
    """Point ``store/name`` at ``target`` with the platform's directory link.

    A junction is used on Windows because creating one needs no privilege, while
    ``os.symlink`` there requires ``SeCreateSymbolicLinkPrivilege``.
    """
    link = store / name
    if os.name == "nt":
        completed = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode:
            pytest.skip(f"junction creation unavailable: {completed.stderr.strip()}")
        return
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError as error:  # pragma: no cover - non-Windows has no winerror
        if getattr(error, "winerror", None) != 1314:
            raise
        pytest.skip("local account lacks Windows symlink privilege")


@pytest.fixture()
def store(tmp_path: Path) -> Path:
    """Return an empty, canonical AI memory storage directory."""
    storage = tmp_path / "store"
    storage.mkdir()
    return storage


def test_link_inside_root_at_memory_file_is_refused(store: Path) -> None:
    """Reject a link whose target stays inside the root: containment is not enough.

    Regression guard for Repository_Management#3193 Phase 0. The resolved parent
    remains under the storage root, so only the regular-file rule can reject it.
    """
    linked = store / "linked"
    linked.mkdir()
    (linked / MEMORY_FILE_NAME).write_text("{}", encoding="utf-8")
    _plant_directory_link(store, MEMORY_FILE_NAME, linked)

    with pytest.raises(MemoryPathError):
        MemoryManager(store)


def test_directory_at_memory_file_is_refused(store: Path) -> None:
    """A directory in place of the memory file must fail closed, not read as absent."""
    (store / MEMORY_FILE_NAME).mkdir()

    with pytest.raises(MemoryPathError):
        MemoryManager(store)


def test_save_refuses_link_planted_after_load(store: Path) -> None:
    """Replacing the memory file must refuse a link swapped in after construction."""
    manager = MemoryManager(store)
    linked = store / "linked"
    linked.mkdir()
    _plant_directory_link(store, MEMORY_FILE_NAME, linked)

    with pytest.raises(MemoryPathError):
        manager.save()

    assert not (linked / MEMORY_FILE_NAME).exists()


def test_memory_path_error_is_exported_from_ai_package() -> None:
    """Consumers must be able to catch the guard error through the public API."""
    assert "MemoryPathError" in ai_package.__all__
    assert ai_package.MemoryPathError is MemoryPathError
