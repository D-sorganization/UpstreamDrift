"""Postconditions for the standalone conftest's canonical Tools path install.

The conftest forces this directory through the pinned Tools tree by deleting
the repository's ``src/shared/python`` root from ``sys.path``. That deletion is
process-wide, so it also strips unrelated shard-mates that resolve top-level
packages from that root -- ``upstream_drift`` failed in unit-test-gate shard 1
(PR #16659). Canonical Tools paths must still precede the repository copy.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[4]
_LOCAL_SHARED = (_REPO_ROOT / "src" / "shared" / "python").resolve()
_TOOLS_ROOT = Path(
    os.environ.get("TOOLS_REPO_PATH", _REPO_ROOT / "vendor" / "ud-tools")
)
_TOOLS_SHARED = (_TOOLS_ROOT / "src" / "shared" / "python").resolve()

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _resolved_entries() -> list[Path]:
    return [Path(entry).resolve() for entry in sys.path if entry]


def test_repo_shared_python_root_stays_resolvable() -> None:
    """Deleting it leaks this directory's Tools policy into every later test."""
    assert _LOCAL_SHARED in _resolved_entries()


def test_canonical_tools_path_still_precedes_the_repo_copy() -> None:
    entries = _resolved_entries()
    assert entries.index(_TOOLS_SHARED) < entries.index(_LOCAL_SHARED)


def test_unrelated_top_level_package_still_resolves() -> None:
    """``upstream_drift`` lives only under the repository's shared/python root."""
    spec = importlib.util.find_spec("upstream_drift")
    assert spec is not None and spec.origin is not None
