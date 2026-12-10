"""Pinned Tools child copies are quality-gated in Tools, not UD (#16449).

A UD child copy must stay identical to the pinned Tools source
(``test_chat_child_copy_sync`` / ``test_tools_child_copy_contract``). The UD
code-quality gate must therefore not demand edits, such as docstrings, that
would make the copy drift from Tools.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
QUALITY_RUNNER = REPO_ROOT / "scripts/ci/run_code_quality_check.py"
CI_STANDARD = REPO_ROOT / ".github/workflows/ci-standard.yml"
CHILD = "src/shared/python/chat/_qt/sample.py"
TOOLS_SOURCE = "from shared.python.ui import owned_timer\n\n\ndef public():\n    pass\n"


def _runner() -> Any:
    """Load the code-quality runner script as a module."""
    spec = importlib.util.spec_from_file_location(
        "run_code_quality_check_16449", QUALITY_RUNNER
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _stage(root: Path, ud_text: str, tools_text: str | None = TOOLS_SOURCE) -> None:
    """Write a UD child copy and, optionally, its pinned Tools counterpart."""
    ud_file = root / CHILD
    ud_file.parent.mkdir(parents=True)
    ud_file.write_bytes(ud_text.encode("utf-8"))
    if tools_text is not None:
        tools_file = root / "vendor/ud-tools" / CHILD
        tools_file.parent.mkdir(parents=True)
        tools_file.write_bytes(tools_text.encode("utf-8"))


def test_copy_matching_pinned_tools_modulo_import_prefix_is_dropped(
    tmp_path: Path,
) -> None:
    ud_text = TOOLS_SOURCE.replace("shared.python", "src.shared.python")
    _stage(tmp_path, ud_text.replace("\n", "\r\n"))
    runner = _runner()
    assert runner.is_pinned_tools_copy(CHILD, repo_root=tmp_path)
    assert runner.drop_pinned_tools_copies([CHILD], repo_root=tmp_path) == []


def test_copy_that_drifts_from_pinned_tools_is_still_checked(tmp_path: Path) -> None:
    _stage(tmp_path, TOOLS_SOURCE + '\n\ndef extra():\n    """Doc."""\n')
    runner = _runner()
    assert not runner.is_pinned_tools_copy(CHILD, repo_root=tmp_path)
    assert runner.drop_pinned_tools_copies([CHILD], repo_root=tmp_path) == [CHILD]


def test_file_without_tools_counterpart_is_still_checked(tmp_path: Path) -> None:
    _stage(tmp_path, TOOLS_SOURCE, tools_text=None)
    assert not _runner().is_pinned_tools_copy(CHILD, repo_root=tmp_path)


def test_absolute_path_is_never_treated_as_its_own_counterpart(
    tmp_path: Path,
) -> None:
    sample = tmp_path / "sample.py"
    sample.write_text(TOOLS_SOURCE, encoding="utf-8")
    assert not _runner().is_pinned_tools_copy(str(sample), repo_root=tmp_path)


def test_is_pinned_tools_copy_rejects_non_string_paths() -> None:
    with pytest.raises(TypeError):
        _runner().is_pinned_tools_copy(Path(CHILD))


def test_code_quality_job_initializes_pinned_tools_before_checking() -> None:
    loaded = yaml.safe_load(CI_STANDARD.read_text(encoding="utf-8"))
    names = [step.get("name") for step in loaded["jobs"]["code-quality"]["steps"]]
    init = "Initialize Pinned Tools Tree"
    assert init in names
    assert names.index(init) < names.index("Code Quality Check")
    step = loaded["jobs"]["code-quality"]["steps"][names.index(init)]
    assert "git submodule update --init vendor/ud-tools" in step["run"]
