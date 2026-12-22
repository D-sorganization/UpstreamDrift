"""What one test process has solved, for the others of the same test run.

Each pytest-xdist worker has its own module caches, so a pair of hands that
several tests judge would be solved again in every worker, and a test that
needs two pairs could have to solve both within the per-test timeout.
"""

from __future__ import annotations

import os
import pickle
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")

#: The run's own directory, set by this folder's ``conftest.py``.
_DIRECTORY: list[Path] = []


def share_in(directory: Path) -> None:
    """Keep what is solved from now on in ``directory``, new for each run."""
    directory.mkdir(parents=True, exist_ok=True)
    _DIRECTORY[:] = [directory]


def run_shared(name: str, solve: Callable[[], T]) -> T:
    """``solve()``, or what another process of this run got from it.

    ``name`` must stand for exactly one ``solve``. Nobody waits for anybody:
    two processes that need it at the same moment both solve it, so a worker
    that dies cannot hold up the others.
    """
    if not _DIRECTORY:
        return solve()
    path = _DIRECTORY[0] / f"{name}.pickle"
    # Only this test run writes these files, in its own temporary directory.
    if path.is_file():
        # nosemgrep: python.lang.security.deserialization.pickle.avoid-pickle
        return pickle.loads(path.read_bytes())  # noqa: S301 - this run's own file
    solved = solve()
    part = path.with_suffix(f".{os.getpid()}")
    # nosemgrep: python.lang.security.deserialization.pickle.avoid-pickle
    part.write_bytes(pickle.dumps(solved))
    part.replace(path)  # whole or not there, for whoever looks
    return solved
