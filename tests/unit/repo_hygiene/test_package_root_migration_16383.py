"""Pre-move scanner and pre-flight guards for #16383 (``src`` -> ``upstream_drift``).

The rename waits for the post-v3.0-rc window and the target name is still claimed
(pinned by ``test_package_root_rename_readiness``), so nothing here renames anything.
These tests pin the assets that window needs exercised beforehand: the statement-level
rewriter :mod:`.package_root_refs` cannot see, and the traversal and path guards that
must refuse *before* a ``git mv`` is attempted. A recursive scanner finds a symlinked
cycle only after rewriting part of the tree; both roots on disk (an aborted move) has
no safe authority, and a leftover ``src/`` holding only ``__pycache__`` still imports as
a PEP 420 namespace package; and the rename lengthens every path and collides
case-insensitively, which Linux CI cannot observe but a Windows checkout suffers.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from scripts.packaging.package_root_migration import (
    ABSENT_ROOTS,
    DEFAULT_EXCLUDED_DIRS,
    GHOST_ROOT,
    PARTIAL_MIGRATION,
    POST_MOVE,
    PRE_MOVE,
    MigrationDriverError,
    PartialMigrationStateError,
    PathCycleError,
    classify_state,
    iter_python_files,
    preflight,
    rewrite_import_statements,
    scan_migration,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_REPO_ROOT = Path(__file__).resolve().parents[3]

#: (source, expected, edits). The last block must stay byte-identical.
CASES = [
    ("import src\n", "import upstream_drift\n", 1),
    ("import src.api\n", "import upstream_drift.api\n", 1),
    ("import src.api as a\n", "import upstream_drift.api as a\n", 1),
    ("import os, src.api\n", "import os, upstream_drift.api\n", 1),
    ("import src.a, src.b\n", "import upstream_drift.a, upstream_drift.b\n", 2),
    ("from src import x\n", "from upstream_drift import x\n", 1),
    ("from src.api import Key\n", "from upstream_drift.api import Key\n", 1),
    (
        "from src.api import Key as K, Token\n",
        "from upstream_drift.api import Key as K, Token\n",
        1,
    ),
    ("from  src.api  import  Key\n", "from  upstream_drift.api  import  Key\n", 1),
    ("from src.a import *\n", "from upstream_drift.a import *\n", 1),
    ("def f():\n    import src.a\n", "def f():\n    import upstream_drift.a\n", 1),
    (
        "from src.a import (\n    K,\n)\n",
        "from upstream_drift.a import (\n    K,\n)\n",
        1,
    ),
    ("from .src import x\n", "from .src import x\n", 0),
    ("from . import src\n", "from . import src\n", 0),
    ("from mysrc.api import x\n", "from mysrc.api import x\n", 0),
    ("from src2.api import x\n", "from src2.api import x\n", 0),
    ('N = "from src.api import x"\n', 'N = "from src.api import x"\n', 0),
    ("import upstream_drift.api\n", "import upstream_drift.api\n", 0),
]


def _write(root: Path, rel: str, text: str | bytes) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8") if isinstance(text, str) else text)
    return path


def _make_dir_link(target: Path, link: Path) -> bool:
    """Create a directory link, falling back to a junction on unprivileged Windows."""
    try:
        os.symlink(target, link, target_is_directory=True)
        return True
    except OSError:
        pass
    try:
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
        return True
    except (ImportError, OSError):
        return False


def _needs_links() -> None:
    if not hasattr(os, "symlink"):
        pytest.skip("host cannot create links")


@pytest.fixture
def moved(tmp_path: Path) -> Path:
    """A synthetic tree *after* the flat move: ``upstream_drift/`` only."""
    _write(tmp_path, "upstream_drift/__init__.py", "")
    _write(tmp_path, "upstream_drift/api/server.py", "from src.auth import Key\n")
    _write(
        tmp_path,
        "upstream_drift/engines/loader.py",
        "import src.shared.python.fk as fk\nimport os, src.core\n",
    )
    return tmp_path


# --- migration state -------------------------------------------------------


def test_pre_move_tree_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, "src/pkg/mod.py", "from src.other import x\n")
    assert classify_state(tmp_path) == PRE_MOVE
    with pytest.raises(PartialMigrationStateError):
        preflight(tmp_path)


def test_partial_migration_is_refused_as_the_ambiguous_state(tmp_path: Path) -> None:
    """An aborted ``git mv`` leaves both roots; neither may be guessed authoritative."""
    _write(tmp_path, "src/pkg/mod.py", "import src\n")
    _write(tmp_path, "upstream_drift/pkg/mod.py", "import src\n")
    assert classify_state(tmp_path) == PARTIAL_MIGRATION
    with pytest.raises(PartialMigrationStateError, match="git mv"):
        preflight(tmp_path)


def test_ghost_root_of_bytecode_only_fails_closed(tmp_path: Path) -> None:
    """``src/__pycache__`` alone still imports, so it is not evidence of a move."""
    _write(tmp_path, "upstream_drift/pkg/mod.py", "import src\n")
    _write(tmp_path, "src/__pycache__/ghost.pyc", "x")
    assert classify_state(tmp_path) == GHOST_ROOT
    with pytest.raises(PartialMigrationStateError, match="pycache"):
        preflight(tmp_path)


def test_absent_roots_are_refused(tmp_path: Path) -> None:
    _write(tmp_path, "README.md", "nothing here\n")
    assert classify_state(tmp_path) == ABSENT_ROOTS
    with pytest.raises(PartialMigrationStateError):
        preflight(tmp_path)


def test_a_clean_post_move_tree_is_allowed(tmp_path: Path) -> None:
    _write(tmp_path, "upstream_drift/pkg/mod.py", "import src\n")
    assert preflight(tmp_path) == POST_MOVE


# --- traversal hardening --------------------------------------------------


def test_walker_refuses_a_directory_cycle_instead_of_recurring(tmp_path: Path) -> None:
    """The spec's cycle guard: a typed refusal, never ``RecursionError`` mid-rewrite."""
    _needs_links()
    _write(tmp_path, "upstream_drift/pkg/mod.py", "import src\n")
    if not _make_dir_link(
        tmp_path / "upstream_drift", tmp_path / "upstream_drift" / "loop"
    ):
        pytest.skip("host cannot create a directory link or junction")
    with pytest.raises(PathCycleError):
        list(iter_python_files(tmp_path / "upstream_drift"))


def test_walker_refuses_a_reused_directory(tmp_path: Path) -> None:
    """Two links to one directory would scan, then rewrite, the same file twice."""
    _needs_links()
    _write(tmp_path, "upstream_drift/pkg/mod.py", "import src\n")
    target = tmp_path / "upstream_drift" / "pkg"
    if not _make_dir_link(target, tmp_path / "l1"):
        pytest.skip("host cannot create a directory link or junction")
    _make_dir_link(target, tmp_path / "l2")
    with pytest.raises(PathCycleError):
        list(iter_python_files(tmp_path))


def test_walker_bounds_recursion_depth(tmp_path: Path) -> None:
    _write(tmp_path, "upstream_drift/a/b/c/d/mod.py", "import src\n")
    deep = tmp_path / "upstream_drift"
    assert list(iter_python_files(deep, max_depth=8)) == [deep / "a/b/c/d/mod.py"]
    with pytest.raises(PathCycleError):
        list(iter_python_files(deep, max_depth=3))


def test_walker_skips_the_vendored_and_bytecode_trees(tmp_path: Path) -> None:
    """Invariant 3: the pinned Tools tree owns its own ``src`` and must stay whole."""
    _write(tmp_path, "upstream_drift/pkg/mod.py", "import src\n")
    _write(tmp_path, "vendor/ud-tools/src/pkg/keepme.py", "import src\n")
    _write(tmp_path, "upstream_drift/__pycache__/stale.py", "import src\n")
    assert [p.name for p in iter_python_files(tmp_path)] == ["mod.py"]
    assert "vendor" in DEFAULT_EXCLUDED_DIRS


@pytest.mark.parametrize("bad", [0, -1, True, 2.5, None])
def test_walker_rejects_an_invalid_depth_bound(tmp_path: Path, bad: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        list(iter_python_files(tmp_path, max_depth=bad))  # type: ignore[arg-type]


# --- statement rewriting --------------------------------------------------


@pytest.mark.parametrize(("source", "expected", "edits"), CASES)
def test_statement_rewriter_edits_only_rooted_imports(
    source: str, expected: str, edits: int
) -> None:
    assert rewrite_import_statements(source) == (expected, edits)


def test_statement_rewriter_is_idempotent_and_byte_safe() -> None:
    """AST columns are UTF-8 byte offsets, so a wide-character line must not shift them."""
    source = "note = 'café 你好'\nfrom src.api import Key\nimport src.core\n"
    once, first = rewrite_import_statements(source)
    assert once == (
        "note = 'café 你好'\nfrom upstream_drift.api import Key\n"
        "import upstream_drift.core\n"
    )
    assert (first, rewrite_import_statements(once)) == (2, (once, 0))


def test_statement_rewriter_keeps_comments_and_line_endings() -> None:
    source = "from src.api import Key  # the src root stays here\n"
    assert rewrite_import_statements(source)[0] == (
        "from upstream_drift.api import Key  # the src root stays here\n"
    )
    crlf = source.replace("\n", "\r\n")
    assert rewrite_import_statements(crlf)[0].endswith("stays here\r\n")


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("x = 1\rimport src.a\r", "x = 1\rimport upstream_drift.a\r"),
        ("\ufeffimport src.a\n", "\ufeffimport upstream_drift.a\n"),
        ("from\\\n src.a import b\n", "from\\\n upstream_drift.a import b\n"),
    ],
)
def test_statement_rewriter_handles_unusual_layouts(source: str, expected: str) -> None:
    assert rewrite_import_statements(source) == (expected, 1)


def test_statement_rewriter_reports_unparsable_source() -> None:
    with pytest.raises(SyntaxError):
        rewrite_import_statements("def broken(\n")


# --- pre-flight on the Windows path surface --------------------------------


def test_preflight_refuses_a_case_insensitive_target_collision(tmp_path: Path) -> None:
    """``Upstream_Drift/`` beside ``src/`` silently shadows the rename target."""
    _write(tmp_path, "src/pkg/mod.py", "import src\n")
    (tmp_path / "Upstream_Drift").mkdir()
    with pytest.raises(MigrationDriverError, match="case-insensitive"):
        preflight(tmp_path)


def test_preflight_reports_insufficient_path_headroom(tmp_path: Path) -> None:
    deep = "/".join(f"level{i:02d}" for i in range(30))
    _write(tmp_path, f"upstream_drift/{deep}/mod.py", "import src\n")
    with pytest.raises(MigrationDriverError, match="MAX_PATH"):
        preflight(tmp_path, path_ceiling=40)
    assert preflight(tmp_path, path_ceiling=400) == POST_MOVE


# --- scan, measure, and the freeze on the live tree -----------------------


def test_scan_lists_the_whole_scope_without_writing(moved: Path) -> None:
    plan = scan_migration(moved)
    assert [entry.relpath for entry in plan] == [
        "upstream_drift/__init__.py",
        "upstream_drift/api/server.py",
        "upstream_drift/engines/loader.py",
    ]
    # A file the pass will not touch is still listed, so the plan measures the tree
    # rather than only its own hits.
    assert [entry.statement_edits for entry in plan] == [0, 1, 2]
    untouched = (moved / "upstream_drift/api/server.py").read_bytes()
    assert untouched == b"from src.auth import Key\n"


def test_the_plan_sums_to_the_blast_radius(moved: Path) -> None:
    plan = scan_migration(moved)
    assert (len(plan), sum(1 for entry in plan if entry.statement_edits)) == (3, 2)
    assert sum(entry.statement_edits for entry in plan) == 3


def test_scan_refuses_a_file_it_cannot_round_trip(tmp_path: Path) -> None:
    _write(tmp_path, "upstream_drift/bad.py", b"import src  # \xff\xfe\n")
    with pytest.raises(MigrationDriverError, match="UTF-8"):
        scan_migration(tmp_path)


def test_the_live_tree_is_still_pre_move_and_the_gate_refuses_it() -> None:
    assert classify_state(_REPO_ROOT) == PRE_MOVE
    assert not (_REPO_ROOT / "upstream_drift").exists()
    with pytest.raises(PartialMigrationStateError):
        preflight(_REPO_ROOT)


def test_entry_points_accept_a_relative_root(
    moved: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(moved)
    assert len(scan_migration(Path("."))) == 3
    assert preflight(Path(".")) == POST_MOVE


def test_entry_points_accept_a_linked_root(tmp_path: Path) -> None:
    _needs_links()
    _write(tmp_path, "tree/upstream_drift/mod.py", "import src\n")
    if not _make_dir_link(tmp_path / "tree", tmp_path / "link"):
        pytest.skip("host cannot create a directory link or junction")
    assert [e.relpath for e in scan_migration(tmp_path / "link")] == [
        "upstream_drift/mod.py"
    ]
    assert preflight(tmp_path / "link") == POST_MOVE


def test_path_headroom_grows_only_paths_still_under_the_old_root(
    tmp_path: Path,
) -> None:
    rel = "tests/a_module_name.py"
    _write(tmp_path, rel, "")
    _write(tmp_path, "upstream_drift/m.py", "")
    assert preflight(tmp_path, path_ceiling=len(rel)) == POST_MOVE
    old = "src/a_module_name.py"
    (tmp_path / "upstream_drift/m.py").unlink()
    (tmp_path / "upstream_drift").rmdir()
    _write(tmp_path, old, "")
    with pytest.raises(MigrationDriverError, match="MAX_PATH"):
        preflight(tmp_path, path_ceiling=len(rel), allow=frozenset({PRE_MOVE}))
