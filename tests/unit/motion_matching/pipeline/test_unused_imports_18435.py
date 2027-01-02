"""Regression test for issue #18435: F401 unused imports on main.

The agent Stop hook (``trusted_agent_hook.py claude-stop``) runs ruff with
``--select F401`` and reported five unused imports in
``pipeline/address.py`` and ``pipeline/cli.py``. CI did not block them
because F401 sits in the global ``extend-ignore`` list in ``pyproject.toml``
(reconciled under #16536), so the hook is stricter than the default lint.

Preconditions for the fix:
- ``scaled_offsets`` / ``search_segment_scales`` stay importable from the
  ``pipeline`` package and remain patchable as ``cli.search_segment_scales``
  (relied on by ``test_address_girdle.py``), but must be sourced from their
  canonical home ``segment_scale_search`` rather than re-exported through
  ``address``.
- ``SCALE_GRID``, ``smooth_reference`` and ``NamedTuple`` must not linger as
  unused imports in ``address.py`` / ``cli.py``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]
TARGETS = (
    "src/shared/python/motion_matching/pipeline/address.py",
    "src/shared/python/motion_matching/pipeline/cli.py",
)


def test_pipeline_files_are_f401_clean() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            "--select",
            "F401",
            "--output-format",
            "concise",
            *TARGETS,
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if "No module named ruff" in result.stderr:
        pytest.skip("ruff is not installed in this environment")
    assert result.returncode == 0, result.stdout + result.stderr


def test_scaled_helpers_resolve_to_canonical_home() -> None:
    from src.shared.python.motion_matching import segment_scale_search
    from src.shared.python.motion_matching.pipeline import (
        scaled_offsets,
        search_segment_scales,
    )

    assert scaled_offsets is segment_scale_search.scaled_offsets
    assert search_segment_scales is segment_scale_search.search_segment_scales


def test_cli_keeps_patchable_search_segment_scales() -> None:
    from src.shared.python.motion_matching import segment_scale_search
    from src.shared.python.motion_matching.pipeline import cli

    assert cli.search_segment_scales is segment_scale_search.search_segment_scales
    assert cli.scaled_offsets is segment_scale_search.scaled_offsets
