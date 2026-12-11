"""AST scanner gate for default-false result contracts (#14934 Slice 4).

Oracle 1 (Default-true removal) is enforced for the remaining shared
contracts by requiring success/converged/ok to default to False.

AST Gate:
Scans src/shared/python to prevent newly added result/contract classes from defaulting
success/converged/ok to True.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.unit
# Existing legacy classes outside shared contracts allowlisted until migrated
LEGACY_ALLOWLIST = {
    ("src/shared/python/motion_matching/full_body_ik.py", "PoseFit", "converged"),
    ("src/shared/python/sg_optimizer/strategy_view.py", "StrategyView", "converged"),
}

FLAG_NAMES = {"success", "converged", "ok"}


def _is_default_true(node: ast.AST | None) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.Constant) and node.value is True:
        return True
    if isinstance(node, ast.Call):
        for kw in node.keywords:
            if (
                kw.arg == "default"
                and isinstance(kw.value, ast.Constant)
                and kw.value.value is True
            ):
                return True
    return False


def _find_default_true_flags(root: Path, base_dir: Path) -> list[tuple[str, str, str]]:
    violations: list[tuple[str, str, str]] = []
    for py_path in root.rglob("*.py"):
        rel = py_path.relative_to(base_dir).as_posix()
        try:
            tree = ast.parse(py_path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(
                    stmt.target, ast.Name
                ):
                    if stmt.target.id in FLAG_NAMES and _is_default_true(stmt.value):
                        entry = (rel, node.name, stmt.target.id)
                        if entry not in LEGACY_ALLOWLIST:
                            violations.append(entry)
                elif isinstance(stmt, ast.Assign):
                    for target in stmt.targets:
                        if (
                            isinstance(target, ast.Name)
                            and target.id in FLAG_NAMES
                            and _is_default_true(stmt.value)
                        ):
                            entry = (rel, node.name, target.id)
                            if entry not in LEGACY_ALLOWLIST:
                                violations.append(entry)
    return violations


class TestASTScannerNoDefaultTrue:
    """AST scanner gate ensuring no default-true success flags exist in shared contracts."""

    def test_no_unallowlisted_default_true_flags_in_shared_python(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent.parent
        shared_root = repo_root / "src" / "shared" / "python"
        violations = _find_default_true_flags(shared_root, repo_root)
        assert violations == [], (
            f"Found unallowlisted classes defaulting success/converged/ok to True: {violations}. "
            f"Result contracts must default to False so errors/partial construction paths never "
            f"silently report success (Oracle 1)."
        )
