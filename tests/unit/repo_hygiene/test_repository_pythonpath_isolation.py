"""Repository import roots survive another directory's conftest path surgery."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from tests.unit.repo_hygiene.conftest import restore_repository_pythonpath

pytestmark = pytest.mark.unit

_SHARED_PYTHON = Path(__file__).resolve().parents[3] / "src" / "shared" / "python"


def test_restore_repository_pythonpath_recovers_shared_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shared_python = str(_SHARED_PYTHON)
    monkeypatch.setattr(
        sys,
        "path",
        [entry for entry in sys.path if entry != shared_python],
    )

    restore_repository_pythonpath()

    assert shared_python in sys.path
    assert importlib.util.find_spec("upstream_drift") is not None
