"""Heavy coverage shards must not read repository files relative to the cwd.

``tests/conftest.py::_prevent_repo_root_io`` moves every test into ``tmp_path``
(#7935), so ``Path("src/api/routes/engines.py")`` can never resolve inside a
test. The weekly heavy workflow is the only lane that runs these trees in full,
which is why the resulting ``FileNotFoundError`` failures went unseen (#17077).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
HEAVY_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "heavy-tests-opt-in.yml"
PATH_READERS = frozenset({"Path", "open", "load_from_path"})


def _shard_test_roots() -> list[str]:
    """Return the test tree of every coverage shard the workflow declares."""
    workflow = yaml.safe_load(HEAVY_WORKFLOW.read_text(encoding="utf-8"))
    matrix = workflow["jobs"]["coverage-shard"]["strategy"]["matrix"]
    return [row["tests"] for row in matrix["include"]]


def _cwd_relative_repo_files(source: str) -> list[tuple[int, str]]:
    """Return ``(line, literal)`` for path calls naming a tracked repo file."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        name = getattr(node.func, "id", getattr(node.func, "attr", None))
        literal = getattr(node.args[0], "value", None)
        if name not in PATH_READERS or not isinstance(literal, str):
            continue
        if "/" in literal and not literal.startswith("/"):
            if (REPO_ROOT / literal).is_file():
                found.append((node.lineno, literal))
    return found


def test_scanner_flags_a_cwd_relative_repo_file() -> None:
    """The scan reports a real repo file and ignores anchored or absent ones."""
    source = (
        'A = Path("src/api/versioning.py")\n'
        'B = REPO_ROOT / "src/api/versioning.py"\n'
        'C = Path("src/api/no_such_file.py")\n'
    )
    assert _cwd_relative_repo_files(source) == [(1, "src/api/versioning.py")]


@pytest.mark.parametrize("root", _shard_test_roots())
def test_shard_tests_anchor_repo_files(root: str) -> None:
    """Every repository file a shard test opens is anchored to the repo root."""
    modules = sorted((REPO_ROOT / root).rglob("test_*.py"))
    assert modules, f"shard test tree {root} holds no test modules"
    offenders = [
        f"{module.relative_to(REPO_ROOT)}:{line}: {literal}"
        for module in modules
        for line, literal in _cwd_relative_repo_files(
            module.read_text(encoding="utf-8")
        )
    ]
    assert not offenders, "cwd-relative repository paths:\n" + "\n".join(offenders)
