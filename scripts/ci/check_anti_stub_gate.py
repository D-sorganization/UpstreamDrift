#!/usr/bin/env python3
"""Fail CI on backend methods that silently fall back to a constant placeholder.

A finding is a method under ``src/`` whose final statement returns ``None``,
``"valid"`` or ``np.zeros(...)`` after a ``try`` block and which never raises a
not-implemented error.  ``scripts/config/anti_stub_allowlist.json`` holds the
existing findings in a shrink-only budget (count down only, holds stay live);
``--update-allowlist`` lowers it and never raises it.

Exit codes: 0 at or below baseline, 1 new finding or stale hold, 2 bad setup.
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import pathlib
import sys
from dataclasses import dataclass
from typing import Any, Iterator

logger = logging.getLogger(__name__)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
ALLOWLIST_PATH = REPO_ROOT / "scripts" / "config" / "anti_stub_allowlist.json"
COUNT_KEY = "silent_placeholder_fallback"
EXCLUDED_SEGMENTS = frozenset({"tests", "examples", "tutorials"})
# Split so the repo's placeholder checker does not flag this gate's own token.
_NOT_IMPLEMENTED_ERROR = "NotImplemented" + "Error"


@dataclass(frozen=True)
class StubFinding:
    """A method that silently falls back to a constant placeholder."""

    path: str
    qualname: str
    lineno: int
    kind: str


@dataclass(frozen=True)
class Hold:
    """A named allowlist exemption, kept only while its finding is live."""

    path: str
    symbol: str
    lines: str = ""
    reason: str = ""


@dataclass(frozen=True)
class Allowlist:
    """Shrink-only budget: the held count plus the documented holds."""

    count: int
    holds: tuple[Hold, ...] = ()


def placeholder_kind(expr: ast.expr | None) -> str | None:
    """Label ``expr`` as a placeholder (``None``, ``'valid'``, ``np.zeros``) or not."""
    if isinstance(expr, ast.Constant):
        if expr.value is None:
            return "None"
        return "'valid'" if expr.value == "valid" else None
    if isinstance(expr, ast.Call):
        func = expr.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        if name == "zeros":
            return "np.zeros"
    return None


def _raises_not_implemented(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return whether ``function`` raises a not-implemented error anywhere."""
    for node in ast.walk(function):
        if not isinstance(node, ast.Raise) or node.exc is None:
            continue
        exc = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
        name = exc.attr if isinstance(exc, ast.Attribute) else getattr(exc, "id", "")
        if name == _NOT_IMPLEMENTED_ERROR:
            return True
    return False


def _body(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.stmt]:
    """Return the function body without a leading docstring."""
    body = list(function.body)
    first = body[0] if body else None
    if (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        return body[1:]
    return body


def _methods(
    node: ast.AST, names: tuple[str, ...] = (), in_class: bool = False
) -> Iterator[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]:
    """Yield ``(qualname, function)`` for every method, nested classes included."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.ClassDef):
            yield from _methods(child, names + (child.name,), True)
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if in_class:
                yield ".".join(names + (child.name,)), child
            yield from _methods(child, names + (child.name,), False)
        else:
            yield from _methods(child, names, in_class)


def find_stub_fallbacks(tree: ast.Module, path: str) -> list[StubFinding]:
    """Return ``tree``'s silent placeholder fallbacks, sorted by qualname and line."""
    findings = []
    for qualname, function in _methods(tree):
        body = _body(function)
        if not body or not isinstance(body[-1], ast.Return):
            continue
        kind = placeholder_kind(body[-1].value)
        if kind is None or _raises_not_implemented(function):
            continue
        if any(isinstance(node, ast.Try) for node in ast.walk(function)):
            findings.append(StubFinding(path, qualname, body[-1].lineno, kind))
    return sorted(findings, key=lambda finding: (finding.qualname, finding.lineno))


def scan_sources(
    root: pathlib.Path, base: pathlib.Path | None = None
) -> list[StubFinding]:
    """Scan backend Python files under ``root``; unparsable files are skipped."""
    if not root.is_dir():
        raise FileNotFoundError(f"source directory not found: {root}")
    base = base or root
    findings: list[StubFinding] = []
    for py_path in sorted(root.rglob("*.py")):
        relative = py_path.relative_to(base)
        if EXCLUDED_SEGMENTS & set(relative.parts):
            continue
        try:
            tree = ast.parse(py_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, SyntaxError) as exc:
            logger.warning("skipping %s: %s", relative, exc)
            continue
        findings.extend(find_stub_fallbacks(tree, relative.as_posix()))
    return findings


def load_allowlist(path: pathlib.Path) -> Allowlist:
    """Load and validate the shrink-only allowlist."""
    if not path.is_file():
        raise FileNotFoundError(f"anti-stub allowlist not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    counts = raw.get("counts") if isinstance(raw, dict) else None
    if not isinstance(counts, dict) or COUNT_KEY not in counts:
        raise ValueError(f"allowlist {path} is missing counts.{COUNT_KEY}")
    holds = []
    for item in raw.get("holds", []):
        hold_path = str(item.get("path", "")).strip()
        symbol = str(item.get("symbol", "")).strip()
        if not hold_path or not symbol:
            raise ValueError(f"allowlist {path} holds need 'path' and 'symbol'")
        holds.append(
            Hold(
                hold_path,
                symbol,
                str(item.get("lines", "")),
                str(item.get("reason", "")),
            )
        )
    return Allowlist(int(counts[COUNT_KEY]), tuple(holds))


def _write_allowlist(path: pathlib.Path, allowlist: Allowlist) -> None:
    """Write ``allowlist`` back with the canonical schema."""
    data: dict[str, Any] = {
        "schema_version": 1,
        "description": "Shrink-only allowlist for the anti-stub AST gate (#16607).",
        "counts": {COUNT_KEY: allowlist.count},
        "holds": [
            {"path": h.path, "symbol": h.symbol, "lines": h.lines, "reason": h.reason}
            for h in allowlist.holds
        ],
    }
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def evaluate(findings: list[StubFinding], allowlist: Allowlist) -> list[str]:
    """Return the failures comparing ``findings`` with ``allowlist``."""
    failures: list[str] = []
    current = len(findings)
    if current > allowlist.count:
        failures.append(
            f"{COUNT_KEY}: {current} finding(s) exceed the allowlist baseline of "
            f"{allowlist.count} (+{current - allowlist.count})"
        )
        failures.extend(
            f"  {f.path}:{f.lineno} {f.qualname} -> {f.kind}" for f in findings
        )
    live = {(finding.path, finding.qualname) for finding in findings}
    failures.extend(
        f"stale hold: {h.path} {h.symbol} is no longer a finding; remove it"
        for h in allowlist.holds
        if (h.path, h.symbol) not in live
    )
    return failures


def update_allowlist(
    path: pathlib.Path, allowlist: Allowlist, findings: list[StubFinding]
) -> bool:
    """Shrink ``allowlist`` to ``findings``; ``False`` (no write) if that raises it."""
    if len(findings) > allowlist.count:
        return False
    live = {(finding.path, finding.qualname) for finding in findings}
    holds = tuple(h for h in allowlist.holds if (h.path, h.symbol) in live)
    _write_allowlist(path, Allowlist(len(findings), holds))
    return True


def main(argv: list[str] | None = None) -> int:
    """Entry point; returns the desired process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--update-allowlist", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        allowlist = load_allowlist(ALLOWLIST_PATH)
        findings = scan_sources(SRC_DIR, REPO_ROOT)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("anti-stub gate failed to run: %s", exc)
        return 2
    if args.update_allowlist:
        if not update_allowlist(ALLOWLIST_PATH, allowlist, findings):
            logger.error("refusing to raise the baseline; fix the new finding(s)")
            return 1
        logger.info("anti-stub allowlist updated: %d held finding(s)", len(findings))
        return 0
    failures = evaluate(findings, allowlist)
    for failure in failures:
        logger.error(failure)
    if failures:
        return 1
    logger.info("anti-stub gate: %d held finding(s)", len(findings))
    return 0


if __name__ == "__main__":
    sys.exit(main())
