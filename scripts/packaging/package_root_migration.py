"""The #16383 package-root migration scanner and pre-flight gate.

The rename waits for the post-v3.0-rc window and the target name is still claimed
(pinned by ``test_package_root_rename_readiness``), so this module never writes: it
measures and gates the pass that will. :mod:`.package_root_refs` classifies
module-identity *strings* and :mod:`.package_root_config_refs` ledgers ``pyproject.toml``;
neither rewrites an ``import`` statement and neither walks a tree, which is what this
adds. Quoted names stay with their own pass, because a string may carry judgement this
tool must not fake.

Both guards fail closed. Traversal is an explicit stack, so a symlinked ancestor raises
:class:`PathCycleError` rather than ``RecursionError`` -- which matters because a
recursive scan finds its own cycle only after rewriting part of the tree. And the rename
adds 11 characters to every path on a case-insensitive filesystem, so ``MAX_PATH``
headroom and target-name collisions are measured before anything moves. Nothing here
imports ``src``, so the scanner keeps working mid-move.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Iterator

from scripts.packaging.package_root_refs import CURRENT_ROOT, TARGET_ROOT

#: Never scanned: invariant 3 of #16383 keeps the vendored Tools ``src`` seam whole.
DEFAULT_EXCLUDED_DIRS: Final[frozenset[str]] = frozenset(
    {".git", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".venv", "__pycache__"}
) | frozenset({"build", "dist", "node_modules", "vendor"})
DEFAULT_MAX_DEPTH: Final = 48
#: 260 (``MAX_PATH``) less a checkout prefix, so deep trees are flagged, not fused.
DEFAULT_PATH_CEILING: Final = 220
ROOT_GROWTH: Final = len(TARGET_ROOT) - len(CURRENT_ROOT)
_PY_SUFFIXES: Final = frozenset({".py", ".pyi", ".pyx"})

PRE_MOVE: Final = "pre_move"
POST_MOVE: Final = "post_move"
PARTIAL_MIGRATION: Final = "partial_migration"
GHOST_ROOT: Final = "ghost_root"
ABSENT_ROOTS: Final = "absent_roots"

#: Why each state is unsafe to rewrite, so a refusal is actionable rather than opaque.
_REFUSAL: Final[dict[str, str]] = {
    PARTIAL_MIGRATION: f"both {CURRENT_ROOT}/ and {TARGET_ROOT}/ exist, so neither is "
    "authoritative -- finish or revert the git mv first",
    GHOST_ROOT: f"{CURRENT_ROOT}/ holds only stale bytecode under __pycache__/, which "
    "still imports as a namespace package -- purge it before trusting the move",
    PRE_MOVE: f"only {CURRENT_ROOT}/ exists, so the flat git mv has not run yet",
    ABSENT_ROOTS: f"neither {CURRENT_ROOT}/ nor {TARGET_ROOT}/ exists at the root",
}


class MigrationDriverError(RuntimeError):
    """Base for every refusal raised by the #16383 migration scanner."""


class PathCycleError(MigrationDriverError):
    """A directory was reached twice, or nested past the depth bound."""


class PartialMigrationStateError(MigrationDriverError):
    """The tree is not in the one state where a rewrite would be safe."""


def classify_state(root: Path) -> str:
    """Return the migration state of *root*: one of the five constants above.

    ``GHOST_ROOT`` outranks the others whenever the old root is a bytecode husk, because
    a husk still satisfies ``import src`` and would mask a move that only half landed.
    """
    root = Path(root)
    old, new = root / CURRENT_ROOT, root / TARGET_ROOT
    if not old.is_dir():
        return POST_MOVE if new.is_dir() else ABSENT_ROOTS
    if not _has_package_content(old):
        return GHOST_ROOT
    return PARTIAL_MIGRATION if new.is_dir() else PRE_MOVE


def _has_package_content(old: Path) -> bool:
    """Report whether *old* holds anything a real package would ship."""
    return any(
        entry.name != "__pycache__" and entry.suffix not in {".pyc", ".pyo"}
        for entry in old.iterdir()
    )


def iter_python_files(
    root: Path,
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
    excluded: frozenset[str] = DEFAULT_EXCLUDED_DIRS,
) -> Iterator[Path]:
    """Yield every non-excluded Python file under *root*, refusing re-entry.

    Each enqueued directory is recorded by resolved path, since reaching one twice is
    either a cycle or an alias that would scan the same file twice -- both refusals, not
    quiet work. ``resolve`` follows junctions even where ``is_symlink`` reports false on
    Windows.

    Raises:
        TypeError: *max_depth* is not an :class:`int` (a ``bool`` is not a depth).
        ValueError: *max_depth* is not positive.
        PathCycleError: A directory was already visited, or nests past the bound.
    """
    if isinstance(max_depth, bool) or not isinstance(max_depth, int):
        raise TypeError(
            f"max_depth must be a positive int, got {type(max_depth).__name__}"
        )
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 1, got {max_depth}")
    base = Path(root).resolve()
    visited: set[Path] = {base}
    stack: list[tuple[Path, int]] = [(base, 0)]
    while stack:
        current, depth = stack.pop()
        for child in sorted(current.iterdir(), key=lambda path: path.name):
            if child.name in excluded:
                continue
            if not child.is_dir():
                if child.suffix in _PY_SUFFIXES:
                    yield child
                continue
            if depth + 1 > max_depth:
                raise PathCycleError(f"{child} nests past the {max_depth}-level bound")
            real = child.resolve()
            if real in visited:
                raise PathCycleError(f"{child} is already visited as {real}")
            visited.add(real)
            stack.append((child, depth + 1))


def rewrite_import_statements(
    source: str, *, current: str = CURRENT_ROOT, target: str = TARGET_ROOT
) -> tuple[str, int]:
    """Rewrite rooted ``import``/``from`` statements in *source*; return text, count.

    Only statements are touched: relative imports, foreign roots that merely begin with
    ``src``, and the same text inside a string, comment or docstring stay byte-identical.
    The rewrite is idempotent, and spans are cut on UTF-8 byte offsets (AST columns *are*
    byte offsets), so a non-ASCII line cannot shift them.

    Raises:
        SyntaxError: *source* does not parse. Callers must not skip such a file -- an
        unread file understates the migration's own scope.
    """
    if source.startswith("\ufeff"):
        text, count = rewrite_import_statements(
            source[1:], current=current, target=target
        )
        return "\ufeff" + text, count
    encoded = source.encode("utf-8")
    # ``ast`` ends a line on CRLF, a bare CR, or LF.
    starts = [0, *[found.end() for found in re.finditer(rb"\r\n?|\n", encoded)]]
    spans: list[tuple[int, int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            spans += [
                span
                for alias in node.names
                if (
                    span := _rooted_span(
                        alias.name,
                        starts[alias.lineno - 1] + alias.col_offset,
                        encoded,
                        current,
                        target,
                    )
                )
            ]
        elif span := _module_span(node, encoded, starts, current, target):
            spans.append(span)
    for begin, end, replaced in sorted(spans, key=lambda span: span[0], reverse=True):
        encoded = encoded[:begin] + replaced.encode("utf-8") + encoded[end:]
    return encoded.decode("utf-8"), len(spans)


def _rooted_span(
    dotted: str, begin: int, encoded: bytes, current: str, target: str
) -> tuple[int, int, str] | None:
    """Return ``(start, end, replacement)`` for a rooted *dotted* name at *begin*.

    Refuses unless *dotted* names the root and really sits at *begin*, so a layout this
    tool cannot confirm stays visible to the readiness gate instead of being corrupted.
    """
    if not (dotted == current or dotted.startswith(f"{current}.")):
        return None
    raw = dotted.encode("utf-8")
    if encoded[begin : begin + len(raw)] != raw:
        return None
    tail = dotted[len(current) + 1 :]
    return begin, begin + len(raw), f"{target}.{tail}" if tail else target


def _module_span(
    node: ast.AST, encoded: bytes, starts: list[int], current: str, target: str
) -> tuple[int, int, str] | None:
    """Locate a ``from`` import's module, or refuse to guess it.

    ``ast`` records no position for ``ImportFrom.module``, so the offset is derived by
    skipping the ``from`` keyword, any whitespace and backslash continuations.
    """
    if not isinstance(node, ast.ImportFrom) or node.level:
        return None
    begin = starts[node.lineno - 1] + node.col_offset
    if encoded[begin : begin + 4] != b"from":
        return None
    cursor = begin + 4
    while encoded[cursor : cursor + 1] in {b" ", b"\t", b"\f", b"\\", b"\r", b"\n"}:
        cursor += 1
    return _rooted_span(node.module or "", cursor, encoded, current, target)


@dataclass(frozen=True)
class FilePlan:
    """What one file contributes to the migration, before anything is written."""

    relpath: str
    statement_edits: int


def scan_migration(
    root: Path,
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
    excluded: frozenset[str] = DEFAULT_EXCLUDED_DIRS,
) -> list[FilePlan]:
    """Return the sorted per-file plan for *root*, writing nothing.

    Every Python file is listed, including ones the pass will not touch, so the plan
    measures the tree rather than only its own hits.

    Raises:
        MigrationDriverError: A candidate is not valid UTF-8, which a text rewrite could
            not round-trip.
    """
    root = Path(root).resolve()
    plan: list[FilePlan] = []
    for path in iter_python_files(root, max_depth=max_depth, excluded=excluded):
        raw = path.read_bytes()
        rel = path.relative_to(root).as_posix()
        try:
            source = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise MigrationDriverError(
                f"{rel} is not valid UTF-8, so a text rewrite cannot preserve it"
            ) from exc
        plan.append(FilePlan(rel, rewrite_import_statements(source)[1]))
    return sorted(plan, key=lambda entry: entry.relpath)


def preflight(
    root: Path,
    *,
    path_ceiling: int = DEFAULT_PATH_CEILING,
    allow: frozenset[str] = frozenset({POST_MOVE}),
) -> str:
    """Return *root*'s migration state, refusing every state outside *allow*.

    Checks run most-diagnostic-first, so a tree that is pre-move *and* shadowed by a
    case collision reports the collision -- the hazard to clear before ``git mv`` rather
    than the one to notice after it.

    Raises:
        MigrationDriverError: The target name collides case-insensitively, or a rewritten
            path would not fit under *path_ceiling*.
        PartialMigrationStateError: The state falls outside *allow*.
    """
    root = Path(root).resolve()
    claimed = sorted(
        entry.name
        for entry in root.iterdir()
        if entry.name.casefold() == TARGET_ROOT.casefold() and entry.name != TARGET_ROOT
    )
    if claimed:
        raise MigrationDriverError(
            f"the root already holds {claimed}, differing from {TARGET_ROOT} only in "
            "case: a case-insensitive checkout cannot tell them apart, so the rename "
            "target is not free"
        )
    state = classify_state(root)
    if state not in allow:
        raise PartialMigrationStateError(_REFUSAL[state])
    offenders = sorted(
        rel
        for path in iter_python_files(root)
        if _moved_length(rel := path.relative_to(root).as_posix()) > path_ceiling
    )
    if offenders:
        raise MigrationDriverError(
            f"{len(offenders)} path(s) exceed {path_ceiling} characters once {CURRENT_ROOT}/ "
            f"grows by {ROOT_GROWTH}, crossing the Windows MAX_PATH limit unless "
            f"LongPathsEnabled is set: {offenders[:5]}"
        )
    return state


def _moved_length(rel: str) -> int:
    """Return the length *rel* will have after the move; only ``src/`` paths grow."""
    return len(rel) + (ROOT_GROWTH if rel.startswith(f"{CURRENT_ROOT}/") else 0)
