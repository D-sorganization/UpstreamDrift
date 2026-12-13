"""Keep repository-hygiene tests independent of other directories' path surgery.

Directory conftests elsewhere in the suite rewrite ``sys.path`` process-wide at
import time.  ``tests/unit/sidekick/standalone/conftest.py``, for example, drops
this repository's ``src/shared/python`` entry to pin canonical Tools paths.
These tests assert facts about the repository layout, so they must not depend
on which other directories pytest collected first.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
_REPOSITORY_PYTHONPATH = (
    _REPO_ROOT / "src",
    _REPO_ROOT / "src" / "shared" / "python",
    _REPO_ROOT / "src" / "tools",
)


def restore_repository_pythonpath() -> None:
    """Append any missing repository import roots to ``sys.path``."""
    for entry in _REPOSITORY_PYTHONPATH:
        text = str(entry)
        if text not in sys.path:
            sys.path.append(text)


@pytest.fixture(autouse=True)
def repository_pythonpath() -> Iterator[None]:
    """Guarantee the repository roots for each test, then restore ``sys.path``."""
    saved = list(sys.path)
    restore_repository_pythonpath()
    try:
        yield
    finally:
        sys.path[:] = saved
